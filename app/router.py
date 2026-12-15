"""Stream OpenAI-compatible and loopback Ollama answers with pre-output failover."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from app.config import configured_groups
from app.prompts import QuestionKind

logger = logging.getLogger(__name__)


class ThinkTagStripper:
    """Streaming state-machine filter that removes `<think>...</think>` blocks on the fly."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []

        while self._buf:
            if self._in_think:
                end_idx = self._buf.find("</think>")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len("</think>") :].lstrip("\n")
                    self._in_think = False
                else:
                    # Keep tail in case `</think>` spans across chunk boundary
                    if len(self._buf) > 12:
                        self._buf = self._buf[-12:]
                    break
            else:
                start_idx = self._buf.find("<think>")
                if start_idx != -1:
                    if start_idx > 0:
                        out.append(self._buf[:start_idx])
                    self._buf = self._buf[start_idx + len("<think>") :]
                    self._in_think = True
                else:
                    # Hold back potential partial `<think>` prefix at end of buffer
                    hold = 0
                    for k in range(min(7, len(self._buf)), 0, -1):
                        if "<think>".startswith(self._buf[-k:]):
                            hold = k
                            break
                    emit_len = len(self._buf) - hold
                    if emit_len > 0:
                        out.append(self._buf[:emit_len])
                        self._buf = self._buf[emit_len:]
                    break
        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


@dataclass
class ModelNode:
    group_id: str
    group_name: str
    base_url: str
    api_key: str
    model: str
    ttft_timeout_sec: float = 3.5
    total_timeout_sec: float = 30.0
    extra_body: dict[str, Any] = field(default_factory=dict)
    provider: str = "openai"
    scope: str = "online"
    pooled: bool = False
    sample: dict[str, Any] | None = None

    # Runtime health & telemetry
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    ewma_latency_ms: float = 600.0
    total_calls: int = 0
    total_failures: int = 0

    @property
    def local(self) -> bool:
        return self.provider == "ollama"

    @property
    def model_id(self) -> str:
        if self.local:
            return f"local:{self.model}"
        name = self.model.casefold()
        if self.pooled:
            name = re.sub(r"(?<=-local)-[0-9]+$", "", name)
        return f"{self.scope}:{name}"

    @property
    def model_label(self) -> str:
        if self.local:
            match = re.fullmatch(r"qwen([\d.]+):([\d.]+)b", self.model, re.I)
            return f"Qwen{match[1]} {match[2]}B" if match else self.model
        name = self.model_id.split(":", 1)[1]
        if self.scope == "company" and name.startswith("deepseek-") and name.endswith("-local"):
            version = name[len("deepseek"):-len("-local")].replace("-", " ").title()
            return f"DeepSeek-Local{version}"
        if self.pooled:
            name = name.removesuffix("-local")
        return (name.replace("deepseek-v", "DeepSeek-V").replace("qwen", "Qwen")
                .replace("-flash", "-Flash").replace("-max", "-Max"))

    def is_healthy(self, now: float | None = None) -> bool:
        t = now if now is not None else time.time()
        return t >= self.cooldown_until

    def record_success(self, latency_ms: float) -> None:
        first_success = self.total_calls == self.total_failures
        self.total_calls += 1
        self.consecutive_failures = 0
        self.cooldown_until = 0.0
        self.ewma_latency_ms = latency_ms if first_success else 0.65 * self.ewma_latency_ms + 0.35 * latency_ms

    def record_failure(self, cooldown_sec: float = 120.0) -> None:
        self.total_calls += 1
        self.total_failures += 1
        self.consecutive_failures += 1
        # Exponential backoff capped at 300s
        penalty = min(300.0, cooldown_sec * (1.5 ** max(0, self.consecutive_failures - 1)))
        self.cooldown_until = time.time() + penalty


class MultiModelRouter:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.groups_order: list[str] = []
        self.group_meta: dict[str, dict[str, Any]] = {}
        self.group_nodes: dict[str, list[ModelNode]] = {}
        self._rr_cursors: dict[str, int] = {}
        self._client: httpx.AsyncClient | None = None
        self._probing: set[str] = set()
        self.reload_config()

    def reload_config(self) -> None:
        self.groups_order = []
        self.group_meta = {}
        self.group_nodes = {}

        for g in configured_groups(self.config_path):
            gid = g["group_id"]
            provider = g.get("provider", "openai")
            if provider == "openai" and g.get("api_key", "").startswith("YOUR_"):
                continue
            # Older installations have no scope field. Never pool the company's
            # replicas with paid routes, even if their API model names match.
            scope = g.get("scope", "company" if gid == "company_pool" else "online")
            if provider == "ollama":
                scope = "local"
                # Never send an offline request to a commercial endpoint, proxy or DNS alias.
                url = httpx.URL(g["base_url"])
                if (url.scheme != "http" or url.host not in ("127.0.0.1", "::1")
                        or url.userinfo or url.raw_path != b"/"):
                    raise ValueError("Local Ollama requires an HTTP loopback origin")
            elif scope not in ("online", "company"):
                raise ValueError(f"Invalid model scope for {gid}")
            self.groups_order.append(gid)
            self.group_meta[gid] = {
                "group_id": gid,
                "provider": provider,
                "scope": scope,
                "display_name": g.get("display_name", gid),
                "strategy": g.get("strategy", "ordered_failover"),
            }
            nodes: list[ModelNode] = []
            for m in g.get("models", []):
                nodes.append(
                    ModelNode(
                        group_id=gid,
                        group_name=g.get("display_name", gid),
                        base_url=g["base_url"].rstrip("/"),
                        api_key=g.get("api_key", ""),
                        provider=provider,
                        scope=scope,
                        pooled=g.get("strategy") == "latency_round_robin",
                        model=m,
                        ttft_timeout_sec=float(g.get("ttft_timeout_sec", 3.5)),
                        total_timeout_sec=float(g.get("total_timeout_sec", 30.0)),
                        extra_body=dict(g.get("extra_body", {})),
                    )
                )
            self.group_nodes[gid] = nodes

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                verify=True,
                trust_env=False,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def local_only(self, preferred_group: str | None) -> bool:
        if preferred_group:
            # A stale local selection must not silently revert to the cloud.
            return (preferred_group.startswith("local_ollama")
                    or self.group_meta.get(preferred_group, {}).get("provider") == "ollama")
        return all(group["provider"] == "ollama" for group in self.group_meta.values())

    def company_group(self, group: str | None) -> bool:
        return bool(group and self.group_meta.get(group, {}).get("scope") == "company")

    def _models(self, preferred_group: str | None = None) -> dict[str, list[ModelNode]]:
        # Preserve priority of the first occurrence while coalescing matching providers.
        groups = sorted(self.groups_order, key=lambda gid: gid != preferred_group)
        models: dict[str, list[ModelNode]] = {}
        for gid in groups:
            for node in self.group_nodes[gid]:
                models.setdefault(node.model_id, []).append(node)
        return models

    def get_model_status(self) -> list[dict[str, Any]]:
        items = []
        for model_id, nodes in self._models().items():
            latest = max((n.sample for n in nodes if n.sample), key=lambda s: s["measured_at"], default=None)
            items.append({
                "id": model_id, "name": nodes[0].model_label, "local": nodes[0].local, "scope": nodes[0].scope,
                "count": len(nodes), "available": sum(n.is_healthy() for n in nodes),
                "sample": latest,
            })
        return items

    def build_candidate_chain(
        self, preferred_group: str | None = None, *, offline: bool = False, preferred_model: str | None = None,
    ) -> list[ModelNode]:
        models = self._models(preferred_group)
        if preferred_model and preferred_model not in models:
            return []
        local = [n for nodes in models.values() for n in nodes if n.local]
        if offline or self.local_only(preferred_group) or (preferred_model and preferred_model.startswith("local:")):
            return [n for n in local if (not preferred_group or n.group_id == preferred_group)
                    and (not preferred_model or n.model_id == preferred_model)]

        # An explicit choice never spills over to a different paid model.
        healthy, cooling = [], []
        now = time.time()
        for key, nodes in models.items():
            if nodes[0].local or (preferred_model and key != preferred_model):
                continue
            if self.company_group(preferred_group) and nodes[0].group_id != preferred_group:
                continue
            if len(nodes) > 1 and all(n.pooled for n in nodes):
                cursor = self._rr_cursors.get(key, 0) % len(nodes)
                self._rr_cursors[key] = (cursor + 1) % len(nodes)
                nodes = nodes[cursor:] + nodes[:cursor]
                nodes.sort(key=lambda n: round(n.ewma_latency_ms / 250))
            for node in nodes:
                (healthy if node.is_healthy(now) else cooling).append(node)

        # If connectivity recovered while everything is cooling, retain a last
        # retry after local inference, just as in the group-based API.
        retry = [] if healthy else sorted(cooling, key=lambda n: n.cooldown_until)[:2]
        return healthy + local + retry

    def get_status_snapshot(self) -> list[dict[str, Any]]:
        now = time.time()
        items: list[dict[str, Any]] = []
        for gid in self.groups_order:
            for idx, n in enumerate(self.group_nodes.get(gid, [])):
                items.append(
                    {
                        "code": f"{gid[:2].upper()}{idx + 1}",
                        "group_id": n.group_id,
                        "group_name": n.group_name,
                        "model": n.model,
                        "healthy": n.is_healthy(now),
                        "cooldown_remaining_sec": max(0, round(n.cooldown_until - now)),
                        "avg_latency_ms": round(n.ewma_latency_ms) if n.total_calls > n.total_failures else None,
                        "model_id": n.model_id,
                        "scope": n.scope,
                        "sample": n.sample,
                        "calls": n.total_calls,
                        "failures": n.total_failures,
                    }
                )
        return items

    async def _check_local_model(self, node: ModelNode) -> None:
        # Even a loopback Ollama can forward requests for cloud-backed models.
        client = await self._get_client()
        response = await client.get(f"{node.base_url}/api/tags", timeout=5)
        response.raise_for_status()
        for entry in response.json()["models"]:
            if (entry.get("name") == node.model and entry.get("size", 0) > 0
                    and not entry.get("remote_host") and not entry.get("remote_model")
                    and not node.model.endswith((":cloud", "-cloud"))):
                return
        raise ValueError("Ollama local weights unavailable")

    @staticmethod
    def _local_payload(node: ModelNode, messages: list[dict[str, str]]) -> dict[str, Any]:
        # A different shift setting makes Ollama reload the runner after warmup.
        return {
            **node.extra_body, "model": node.model, "messages": messages,
            "stream": bool(messages), "truncate": False, "shift": False,
        }

    async def warmup(self) -> bool:
        """Preload the configured fallback without blocking the slide viewer."""
        nodes = self.build_candidate_chain(offline=True)
        if not nodes:
            return False
        node = nodes[0]
        try:
            await self._check_local_model(node)
            client = await self._get_client()
            response = await client.post(
                f"{node.base_url}/api/chat",
                json=self._local_payload(node, []),
                timeout=node.ttft_timeout_sec,
            )
            response.raise_for_status()
            result = response.json()
            return result.get("done") is True and result.get("model") == node.model
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.warning("Ollama warmup failed for %s (%s)", node.model, type(exc).__name__)
            return False

    async def _visible_text(
        self, node: ModelNode, messages: list[dict[str, str]], max_tokens: int,
        temperature: float, metrics: dict[str, Any], *, timeout: float,
    ) -> AsyncIterator[str]:
        client = await self._get_client()
        headers = {}
        if node.local:
            await self._check_local_model(node)
            url = f"{node.base_url}/api/chat"
            payload = self._local_payload(node, messages)
            payload["options"] = {
                **payload.get("options", {}), "num_predict": max_tokens, "temperature": temperature,
            }
        else:
            url = f"{node.base_url}/chat/completions"
            headers["Authorization"] = f"Bearer {node.api_key}"
            payload = {
                **node.extra_body, "model": node.model, "messages": messages, "stream": True,
                "max_tokens": max_tokens, "temperature": temperature,
            }

        stripper = ThinkTagStripper()
        finished = False
        async with client.stream(
            "POST", url, headers=headers, json=payload, timeout=timeout,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                if not node.local:
                    if not line.startswith("data:"):
                        continue
                    line = line[5:].strip()
                    if line == "[DONE]":
                        finished = True
                        break
                chunk = json.loads(line)
                if not isinstance(chunk, dict) or chunk.get("error"):
                    raise ValueError("Provider stream error")
                if node.local:
                    if chunk.get("model") != node.model or chunk.get("remote_host"):
                        raise ValueError("Unexpected Ollama model")
                    message = chunk.get("message") or {}
                    if chunk.get("done"):
                        for key in ("done_reason", "prompt_eval_count", "eval_count", "eval_duration",
                                    "load_duration", "prompt_eval_duration"):
                            metrics[key] = chunk.get(key)
                        finished = True
                else:
                    choices = chunk.get("choices")
                    if not choices:
                        continue
                    if not isinstance(choices, list) or not isinstance(choices[0], dict):
                        raise ValueError("Invalid streaming choices")
                    message = choices[0].get("delta") or {}
                    if choices[0].get("finish_reason"):
                        metrics["done_reason"] = choices[0]["finish_reason"]
                        finished = True

                if not isinstance(message, dict):
                    raise ValueError("Invalid streaming message")
                visible = stripper.feed(message.get("content") or "")
                if visible:
                    yield visible
                if finished:
                    break

        reason = metrics.get("done_reason")
        if not finished or (reason != "stop" and (node.local or reason is not None)):
            raise ValueError("Incomplete response")
        if tail := stripper.flush():
            yield tail

    async def _attempt(
        self, node: ModelNode, messages: list[dict[str, str]], max_tokens: int,
        temperature: float, *, probe: bool = False, model_started: float | None = None,
        question_type: QuestionKind | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Time one node. Only complete responses earn a speed measurement."""
        # Resolve limits per attempt, including retries, without changing the shared node.
        timeout = node.total_timeout_sec
        if question_type == "essay" and node.model_id == "online:qwen4-max":
            max_tokens = 4096
            timeout = max(timeout, 50.0)
        metrics: dict[str, Any] = {}
        started = time.perf_counter()
        # A model can span several channels. Include time spent on earlier
        # attempts in the displayed speed, but keep each channel's own timeout.
        if model_started is None:
            model_started = started
        first_ms = None
        chars = 0
        error = None
        try:
            stream = self._visible_text(node, messages, max_tokens, temperature, metrics, timeout=timeout)
            async with aclosing(stream) as pieces:
                while True:
                    budget = timeout
                    if first_ms is None:
                        budget = min(budget, node.ttft_timeout_sec)
                    remaining = started + budget - time.perf_counter()
                    piece = await asyncio.wait_for(anext(pieces, None), timeout=remaining)
                    if piece is None:
                        break
                    if first_ms is None:
                        if not piece.strip():
                            continue
                        first_ms = round((time.perf_counter() - model_started) * 1000)
                        yield {"type": "model", "ttft_ms": first_ms}
                    chars += sum(map(len, piece.split()))
                    yield {"type": "delta", "text": piece}
            if first_ms is None:
                error = "无可见输出"
        except (TimeoutError, httpx.TimeoutException):
            error = "首字超时" if first_ms is None else "生成超时"
        except httpx.HTTPStatusError as exc:
            error = f"HTTP {exc.response.status_code}"
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            error = "连接或响应异常" if first_ms is None else "输出不完整"

        finished = time.perf_counter()
        elapsed = finished - model_started
        total_ms = round(elapsed * 1000)
        count, duration = metrics.get("eval_count"), metrics.get("eval_duration")
        token_rate = None
        if not error and isinstance(count, int) and count > 0 and isinstance(duration, int) and duration > 0:
            token_rate = round(count * 1e9 / duration, 2)
        node.sample = {
            "ok": error is None, "error": error, "source": "probe" if probe else "query",
            "measured_at": time.time(), "ttft_ms": first_ms, "total_ms": total_ms,
            "chars_per_sec": round(chars / elapsed, 2) if not error and elapsed > 0 else None,
            "tokens_per_sec": token_rate,
        }
        if not probe:
            if error:
                node.record_failure()
            else:
                node.record_success((finished - started) * 1000)
        if error and first_ms is None:
            yield {"type": "error", "message": error, "sample": node.sample}
        else:
            if error:
                metrics["partial"] = True
            yield {"type": "done", "total_ms": total_ms, "sample": node.sample, **metrics}

    async def probe(
        self, group_id: str, model: str, *, offline: bool = False, model_started: float | None = None,
    ) -> dict[str, Any]:
        node = next((n for n in self.group_nodes.get(group_id, []) if n.model == model), None)
        if not node or (offline and not node.local):
            raise ValueError("当前模式下无法测试该模型")
        prompt = [{"role": "user", "content": "请按顺序写出一月至十二月的中文名称，每月一行，不要编号或解释。"}]
        async for event in self._attempt(node, prompt, 96, 0, probe=True, model_started=model_started):
            if "sample" in event:
                return event["sample"]
        raise RuntimeError("Missing measurement")

    async def probe_model(self, model_id: str, *, offline: bool = False) -> dict[str, Any]:
        nodes = self._models().get(model_id)
        if not nodes or (offline and not nodes[0].local):
            raise ValueError("当前模式下无法测试该模型")
        if model_id in self._probing:
            raise ValueError("该模型正在测速")
        self._probing.add(model_id)
        try:
            # No fallback outside this model, no cooldown or rotation changes.
            started = time.perf_counter()
            for node in sorted(nodes, key=lambda n: not n.is_healthy()):
                sample = await self.probe(node.group_id, node.model, offline=offline, model_started=started)
                if sample["ok"]:
                    break
            return sample
        finally:
            self._probing.discard(model_id)

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        preferred_group: str | None = None,
        max_tokens: int = 1800,
        temperature: float = 0.1,
        *,
        offline: bool = False,
        preferred_model: str | None = None,
        question_type: QuestionKind | None = None,
        local_messages: Callable[[], list[dict[str, str]]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        candidates = self.build_candidate_chain(preferred_group, offline=offline, preferred_model=preferred_model)
        if not candidates:
            yield {"type": "error", "message": "未配置可用模型通道，当前仅展示本地检索原文。"}
            return

        errors = {}
        model_started = None
        for attempt, node in enumerate(candidates):
            prompt = local_messages() if node.local and local_messages else messages
            if attempt == 0 or candidates[attempt - 1].model_id != node.model_id:
                model_started = time.perf_counter()
            route = {
                "model": node.model, "group_id": node.group_id, "fallback_level": attempt,
                "model_id": node.model_id, "model_name": node.model_label, "local": node.local, "scope": node.scope,
            }
            stream = self._attempt(
                node, prompt, max_tokens, temperature, model_started=model_started, question_type=question_type,
            )
            async with aclosing(stream) as events:
                async for event in events:
                    if event["type"] == "error":
                        errors[node.model_id] = f"{node.model_label} {event['message']}"
                        break
                    if event["type"] == "model":
                        yield {**event, **route, "group_name": node.group_name}
                    elif event["type"] == "done":
                        yield {**event, **route}
                        return
                    else:
                        yield event
        yield {
            "type": "error",
            "message": "所选模型暂不可用，已展示本地课件检索原文（" + "；".join(list(errors.values())[:3]) + "）",
        }
