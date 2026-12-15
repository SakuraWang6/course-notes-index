"""Build a self-contained, anonymized comparison from per-channel result files."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "data"
SCOPES = {"online": "付费模型", "company": "公司内网", "local": "本机离线"}
TYPES = {"mcq": "选择", "tf": "判断", "short": "简答", "essay": "论述"}
IDENTITY = ("id", "type", "query", "expected_option", "expected_tf", "required_keywords",
            "expected_slides", "reference_answer")
CITE = re.compile(r"\[\s*(?:第\s*(\d+)\s*章|课程复习(?:纲要)?)\s*P\.?\s*(\d+)\s*\]", re.I)


def safe(value):
    text = re.sub(r"https?://\S+|(?:sk-|ghp_|Bearer\s+)[\w.-]{8,}|/Users/\S+|《[^》]+》课程", "…", str(value), flags=re.I)
    return escape(text)


def load_targets(paths):
    targets, seen, baseline = [], set(), None
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        ids = doc["question_ids"]
        if not doc["per_channel"] or doc["remote_embeddings"] or not ids or len(set(ids)) != len(ids):
            raise ValueError("仅支持关闭远程向量检索、题号唯一且明确指定渠道的评测。")
        for t in doc["targets"]:
            if t["scope"] not in SCOPES or len(t["channels"]) != 1:
                raise ValueError("每个评测目标必须对应一个独立渠道。")
            channel = t["channels"][0]
            identity = (channel["group_id"], channel["model"])
            if identity in seen:
                raise ValueError("发现重复渠道，请勿重复选取同一组评测。")
            seen.add(identity)
            rows = t["results"]
            signature = [tuple(r.get(k) for k in IDENTITY) for r in rows]
            if [r["id"] for r in rows] != ids or (baseline is not None and signature != baseline):
                raise ValueError("题目、顺序或参考答案不一致，已停止比较。")
            baseline = signature
            for r in rows:
                actual = (r.get("routed_group"), r.get("routed_model"))
                if r.get("augmented") or r["type"] not in TYPES:
                    raise ValueError("检索方式或题型不受支持。")
                # A pre-output timeout has no route event and earns no score.
                if r.get("error") and actual == (None, None) and r.get("fallback_level") is None:
                    continue
                if (actual != identity or r.get("fallback_level") != 0
                        or r.get("local") != (t["scope"] == "local")):
                    raise ValueError("实际模型、渠道或回退层级与预期不符，已停止比较。")
            targets.append(t)
    if not targets:
        raise ValueError("没有可比较的结果。")
    counts = Counter(t["model_id"] for t in targets)
    seq = Counter()
    for t in targets:
        key = t["model_id"]
        label = t["model_name"]
        if counts[key] > 1:
            suffix = re.search(r"-(\d+)$", t["channels"][0]["model"]) if t["scope"] == "company" else None
            label += " · " + (suffix[1] if suffix else chr(65 + seq[key]))
            seq[key] += 1
        t["label"] = label
    return sorted(targets, key=lambda t: (list(SCOPES).index(t["scope"]), t["label"] if t["scope"] == "company" else ""))


def failure(row):
    error = str(row.get("error") or "")
    if row.get("done_reason") == "length":
        return "达到输出长度上限"
    for key in ("首字超时", "生成超时", "连接或响应异常", "无可见输出"):
        if key in error:
            return key
    if "Incomplete" in error or "不完整" in error:
        return "回答未完整返回"
    status = re.search(r"HTTP (\d{3})", error)
    return status[0] if status else ("服务或响应异常" if error else "")


def seconds(ms):
    return "—" if ms is None else f"{ms / 1000:.2f} s"


def metric(rows, kind):
    samples = [r for r in rows if r["type"] == kind]
    if not samples:
        return "—"
    field = "answer_correct" if kind in ("mcq", "tf") else "keyword_recall"
    return f'{mean(r[field] for r in samples):.1%}<small>n = {len(samples)}</small>'


def overview(target):
    rows = target["results"]
    good = [r for r in rows if not failure(r)]
    errors = Counter(failure(r) for r in rows if failure(r))
    note = "、".join(f"{reason} × {count}" for reason, count in errors.items())
    failed = len(rows) - len(good)
    cells = [f'<strong>{safe(target["label"])}</strong><small>{SCOPES[target["scope"]]}</small>',
             f'{len(good)} / {len(rows)}', f'{failed / len(rows):.1%}']
    cells.extend(metric(good, kind) for kind in TYPES)
    for field in ("ttft_ms", "total_ms"):
        values = [r[field] for r in good if r.get(field) is not None]
        cells.append(seconds(mean(values)) if values else "—")
    cells.append(safe(note) or "—")
    return "<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>"


def page(chapter, number):
    title = "课程复习" if int(chapter or 99) == 99 else f"第{int(chapter)}章"
    return f"{title} P.{int(number)}"


def answer(target, i):
    row = target["results"][i]
    error = failure(row)
    missing = [k for k in row.get("required_keywords", []) if k not in row.get("matched_keywords", [])]
    if error:
        status = f"{error} · 未计分"
    elif "required_keywords" in row:
        status = f'覆盖 {row["keyword_recall"]:.1%}'
    else:
        status = "正确" if row["answer_correct"] else "未答对"
    refs = dict.fromkeys(page(c, p) for c, p in CITE.findall(row["answer"]))
    detail = f'回答引用（未核验）　{"、".join(refs) or "无"}'
    if not error and "required_keywords" in row:
        detail += f'　｜　未命中关键词　{"、".join(missing) or "无"}'
    timing = f'首字 {seconds(row["ttft_ms"])}　总计 {seconds(row["total_ms"])}'
    return (f'<details class="answer"><summary><b>{safe(target["label"])}</b>'
            f'<em class="{"bad" if error else ""}">{safe(status)}</em><span>{timing}</span></summary>'
            f'<p>{safe(detail)}</p><pre>{safe(row["answer"] or "无可见回答")}</pre></details>')


def question(targets, i):
    row = targets[0]["results"][i]
    pages = "、".join(page(s["chapter_order"], s["slide_no"]) for s in row["expected_slides"])
    verdict = row.get("expected_option") or row.get("expected_tf")
    reference = "　".join(filter(None, (verdict, row.get("reference_answer")))) or "、".join(row["required_keywords"])
    return (f'<details class="question"><summary><strong>{safe(row["id"])}</strong>'
            f'<b>{TYPES[row["type"]]}题　{safe(row.get("topic", ""))}</b></summary>'
            f'<pre>{safe(row["query"])}</pre><p>参考答案　{safe(reference)}</p><p>标注页　{safe(pages)}</p>'
            + "".join(answer(t, i) for t in targets) + "</details>")


CSS = """
*{box-sizing:border-box}body{margin:0;color:#172e34;background:#f4f6f5;font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1340px;margin:auto;padding:4vw 3vw}header{border-top:4px solid #146a5a;padding-top:18px}
h1{font-size:clamp(24px,4vw,36px);margin:4px 0}h2{font-size:20px;margin-top:32px}p,span,small{color:#53686d}p{margin:5px 0}
strong,em{color:#146a5a;font-style:normal}.bad{color:#a44115}
.sheet,.question{background:white;border:1px solid #dce4e2;border-radius:9px;overflow:auto;margin:12px 0}
table{border-collapse:collapse;white-space:nowrap;width:100%;text-align:right;font-size:14px}
th,td{padding:11px;border-bottom:1px solid #e5ebe8}th{color:#466462;font-weight:500;background:#edf3ef}
tr:last-child td{border:none}td:first-child,th:first-child,td:last-child,th:last-child{text-align:left}
td:last-child{white-space:normal;min-width:126px;color:#944215;font-size:13px}small{display:block;font-size:11px}
summary{cursor:pointer;padding:14px 18px}summary>*{margin-right:20px}summary:hover,tr:hover{background:#f2f8f6}
.question p,.question pre{margin:12px 20px}.answer{border-top:1px solid #e4ebe8}.answer span{font-size:13px}
.answer[open]>summary{background:#edf6f3}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}
@media(max-width:740px){.answer span{display:block;padding-left:18px}td:first-child,th:first-child{position:sticky;left:0;white-space:normal;min-width:145px;background:white}}
"""


def render(targets):
    rows = targets[0]["results"]
    n = len(rows) * len(targets)
    success = sum(not failure(r) for t in targets for r in t["results"])
    counts = Counter(r["type"] for r in rows)
    mix = "　".join(f"{name} {counts[key]} 题" for key, name in TYPES.items())
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>模型渠道同题对照</title><style>{CSS}</style><main>
<header><strong>{len(targets)} 个渠道　/　{len(rows)} 道相同题目　/　完成 {success} 次，共 {n} 次</strong>
<h1>模型渠道同题对照</h1><p>{mix}</p></header>
<div class="sheet"><table><thead><tr><th>模型与渠道</th><th>完成 / 总数</th><th>失败率</th><th>选择准确率</th>
<th>判断准确率</th><th>简答覆盖率</th><th>论述覆盖率</th><th>平均首字</th><th>平均总用时</th><th>失败原因</th>
</tr></thead><tbody>{''.join(overview(t) for t in targets)}</tbody></table></div>
<p>每题固定一个渠道，停用远程向量检索。只对完整回答计算成绩和平均用时，含检索时间，不含预热。n 为各题型计分数，无完整样本显示「—」。</p>
<p>主观题按每题关键词覆盖率取平均，不能据此判断整段论证是否正确。各渠道完成的题目可能不同，少量样本仅供本轮对照。</p>
<h2>逐题核对</h2><p>展开题目查看参考答案，再点模型名称查看原始回答、引用页和遗漏项。</p>
{''.join(question(targets, i) for i in range(len(rows)))}</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", default=[DATA / f"compare_{s}.json" for s in SCOPES])
    parser.add_argument("--output", type=Path, default=DATA / "模型渠道对照.html")
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in args.inputs}:
        parser.error("输出文件不能覆盖原始评测。")
    targets = load_targets(args.inputs)
    html = render(targets)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"{len(targets)} 个渠道，每个 {len(targets[0]['results'])} 题，已生成 {args.output.name}")


if __name__ == "__main__":
    main()
