"""Run identical questions against isolated model pools or individual channels.

Defaults to local Ollama. Network inference requires --scope company/online or
--all. No remote embeddings are used. Run as a standalone process, never in
the viewer's worker: the in-process app uses a restricted router per target.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.router import MultiModelRouter
from scripts import eval_accuracy as ev


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, action="append", help="JSON question array, repeatable")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--scope", choices=("local", "company", "online"), action="append")
    scope.add_argument("--all", action="store_true", help="Include network providers, which may charge")
    parser.add_argument("--model", action="append", help="Exact model ID from --list, repeatable")
    parser.add_argument("--per-channel", action="store_true", help="Isolate each physical channel")
    parser.add_argument("--per-type", type=int, help="First N questions of each type in bank order")
    parser.add_argument("--list", action="store_true", help="List targets without invoking any model")
    parser.add_argument("--output", type=Path, default=ev.ROOT / "data" / "model_matrix.json")
    args = parser.parse_args(argv)
    if args.per_type is not None and args.per_type < 1:
        parser.error("--per-type must be positive")
    args.scope = args.scope or (["local", "company", "online"] if args.all else ["local"])
    return args


def questions_for(args):
    counts = Counter()
    questions = []
    for q in ev.load_banks(args.bank, args.output):
        counts[q["type"]] += 1
        if args.per_type is None or counts[q["type"]] <= args.per_type:
            questions.append(q)
    return questions


def targets_for(router, args):
    targets = []
    for model_id, nodes in router._models().items():
        first = nodes[0]
        if first.scope not in args.scope or (args.model and model_id not in args.model):
            continue
        channels = [{"group_id": n.group_id, "model": n.model} for n in nodes]
        for selected in ([[c] for c in channels] if args.per_channel else [channels]):
            targets.append({"scope": first.scope, "model_id": model_id,
                            "model_name": first.model_label, "channels": selected})
    found = {target["model_id"] for target in targets}
    if not found or set(args.model or []) - found:
        raise SystemExit("No matching target for the requested scope/model. Check --all --list.")
    return targets


class TargetRouter(MultiModelRouter):
    """Eliminate other models before inference, including all cross-scope fallbacks."""

    def __init__(self, path, target):
        super().__init__(path)
        self.target = target
        allowed = {(c["group_id"], c["model"]) for c in target["channels"]}
        self.group_nodes = {
            gid: [n for n in nodes if (gid, n.model) in allowed and n.model_id == target["model_id"]]
            for gid, nodes in self.group_nodes.items()
        }
        self.groups_order = [g for g in self.groups_order if self.group_nodes[g]]
        self.group_meta = {g: self.group_meta[g] for g in self.groups_order}
        self.allowed = allowed
        if sum(map(len, self.group_nodes.values())) != len(allowed):
            raise ValueError("The target configuration changed before inference.")

    async def stream_chat(self, *args, **kwargs):
        first = None
        async for event in super().stream_chat(*args, **kwargs):
            if event["type"] in {"model", "done"}:
                channel = (event.get("group_id"), event.get("model"))
                level = event.get("fallback_level")
                if event["type"] == "model":
                    first = (channel, level)
                # Per-channel targets have only one allowed route, hence level 0.
                # A pool may retry its own replicas before the first visible token.
                if (channel not in self.allowed or (channel, level) != first
                        or event.get("model_id") != self.target["model_id"]
                        or event.get("scope") != self.target["scope"]
                        or type(level) is not int or not 0 <= level < len(self.allowed)):
                    # Keep the actual route for diagnostics, but never score its answer.
                    if event["type"] == "model":
                        yield event
                    yield {"type": "error", "message": "Unexpected channel, model or fallback"}
                    return
            yield event


async def benchmark_target(server, target, questions, pages):
    offline = target["scope"] == "local"
    group = target["channels"][0]["group_id"] if offline else None
    router = TargetRouter(server.CONFIG_PATH, target)
    original = server.router_engine
    retriever = server.retriever_engine
    embedding_cfg = retriever.embedding_api_cfg
    server.router_engine = router
    retriever.embedding_api_cfg = None
    results = []
    warmup_ms = warmup_ok = None
    try:
        if offline:
            started = perf_counter()
            warmup_ok = await router.warmup()
            warmup_ms = round(1000 * (perf_counter() - started), 2)
        for q in questions:
            row = await ev.evaluate(q, group, pages, app=server.app, offline=offline)
            results.append(row)
            ev.print_row(row)
    finally:
        server.router_engine = original
        retriever.embedding_api_cfg = embedding_cfg
        await router.close()
    summary = ev.summarize(results)
    summary["same_model_retries"] = sum(r["fallback_level"] for r in results if not r["error"])
    return {**target, "summary": summary, "results": results,
            "warmup_ms": warmup_ms, "warmup_ok": warmup_ok}


async def run(args):
    from app import main

    targets = targets_for(main.router_engine, args)
    if args.list:
        print(json.dumps(targets, ensure_ascii=False, indent=2))
        return 0
    questions = questions_for(args)
    pages = ev.slide_catalog()
    if not pages:
        raise SystemExit("Build the local course index before comparing models.")
    report = {"per_channel": args.per_channel, "remote_embeddings": False,
              "question_ids": [q["id"] for q in questions], "targets": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for target in targets:
        print(json.dumps(target, ensure_ascii=False), flush=True)
        result = await benchmark_target(main, target, questions, pages)
        ev.print_summary(result["summary"])
        report["targets"].append(result)
        # Checkpoint complete targets; a later offline timeout need not lose earlier scores.
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.output)
    return int(any(t["summary"]["errors"] for t in report["targets"]))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
