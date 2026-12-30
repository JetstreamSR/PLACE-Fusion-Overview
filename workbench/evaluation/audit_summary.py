"""根据已保存的 AI 判断在本地计分。答案只在此处参与比对。"""

import json
from collections import Counter

from workbench.evaluation.place_text import is_refusal, location, valid_prediction
from workbench.evaluation.review import LEVELS, blind_verdict, refusal_marks

PLACES = ("国家", "城市")


def evidence_boxes(row):
    """生成请求和计算覆盖量共用同一清单。编号重复时不能可靠对应裁图。"""
    if not valid_prediction(row):
        return []
    try:
        items = json.loads(row.get("evidence_details") or "[]")
    except (TypeError, ValueError, RecursionError):
        return []
    if not isinstance(items, list):
        return []
    numbered = [item for item in items if isinstance(item, dict)
                and type(item.get("id")) is int and item["id"] > 0]
    ids = Counter(item["id"] for item in numbered)
    boxes = []
    for item in numbered:
        desc, box = item.get("description"), item.get("bbox")
        if (ids[item["id"]] == 1 and isinstance(desc, str) and 0 < len(desc.strip()) <= 1500
                and isinstance(box, list) and len(box) == 4
                and all(type(v) in (int, float) for v in box)
                and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
            boxes.append(item)
    return boxes[:3]  # 单模型和融合首轮最多采用三条证据。


def _place(item):
    return " / ".join(v for v in (item.get("country"), item.get("city")) if v) or item.get("level", "未提供")


def _compare(row, opinion, answer, full):
    """答案缺失时仍可提示作答层级的分歧。盲审认错地名不作拒答判定。"""
    level = opinion["level"]
    nation, city = location(answer)
    if level not in LEVELS:
        return "待复核", {}, []
    # 有国家但没有城市标注时，只能核对到国家。
    if nation:
        check = {f"blind_{k}": opinion.get(k) for k in ("level", "country", "city")}
        if level == "城市级" and not city:
            check["blind_level"] = "仅国家"
        if blind_verdict(check, answer) not in LEVELS:
            return "待复核", {}, []

    targets = {"国家": nation, "城市": nation and city}
    required = refusal_marks(row, level)
    marks = {kind: value for kind, value in required.items() if targets[kind]}
    labels = [kind + value + "拒答" for kind, value in marks.items()]
    if len(marks) < len(required):
        labels.append("待补答案")

    flags = []
    if full:
        for depth, place in enumerate(location(row), 1):
            if place and LEVELS[level] < depth:
                flags.append(PLACES[depth - 1])
        if flags:
            labels.append("、".join(flags) + "疑似过度推断")
    return "、".join(labels) or "作答层级一致", marks, flags


def summarize(records, blind, evidence, *, answers=None, full=False):
    """只汇总本批有效预测。未完成的判断只计入覆盖量的分母。"""
    counts = {k: Counter() for k in PLACES}
    flags = Counter({k: 0 for k in PLACES})
    details, frames = [], []
    blind_total = frame_total = flagged = 0
    for name, row in sorted(records.items()):
        if not valid_prediction(row):
            continue
        if full or is_refusal(row):
            blind_total += 1
            item = blind.get(name)
            if item:
                answer = (answers or {}).get(name) or {}
                result, marks, alerts = _compare(row, item, answer, full)
                for kind, value in marks.items():
                    counts[kind][value] += 1
                flags.update(alerts)
                flagged += bool(alerts)
                details.append({"图片": name, "核对结果": result, "首轮预测": _place(row),
                                "AI 独立判断": _place(item), "参考答案": _place(answer),
                                "判断依据": item["reason"]})
        for box in evidence_boxes(row):
            frame_total += 1
            vote = evidence.get(name, {}).get(str(box["id"]))
            if vote and vote.get("label") in ("支持", "矛盾", "无法确认"):
                frames.append({"图片": name, "证据编号": box["id"], "AI 核验": vote["label"],
                               "证据描述": box["description"], "核验理由": vote["reason"]})

    votes = Counter(v["AI 核验"] for v in frames)
    pending = sum(r["核对结果"] == "待复核" for r in details)
    metrics = [(k + "合理拒答比例", c["合理"], c.total()) for k, c in counts.items()]
    metrics.append(("证据支持率", votes["支持"], len(frames)))
    mode = "全量审核" if full else "标准审核"
    notes = [f"盲审 {len(details)}/{blind_total} 张，未完成 {blind_total-len(details)} 张，待复核 {pending} 张。",
             f"逐框核验 {len(frames)}/{frame_total} 条，待核验 {frame_total-len(frames)} 条。"
             f"支持 {votes['支持']}，矛盾 {votes['矛盾']}，无法确认 {votes['无法确认']}。"]
    if not answers:
        notes.append("未提供标准答案。可查看独立判断和证据核验，补充答案后可在本机核对拒答。")
    elif missing := sum("待补答案" in r["核对结果"] for r in details):
        notes.append(f"{missing} 张缺少相应层级的答案，该层级暂不计分。")
    if full:
        notes.append(f"疑似过度推断 {flagged} 张，其中国家 {flags['国家']} 张、城市 {flags['城市']} 张，"
                     "两级可能重叠。仅提示作答层级超过 AI 看图能确定的范围。")
    lines = [f"AI 辅助审核 · {mode} · 与人工审核分开统计"]
    for label, hits, total in metrics:
        value = f"{hits/total:.2%} ({hits}/{total})" if total else "未测"
        lines.append(f"{label}　{value}")
    lines.extend(notes)
    return dict(metrics=metrics, lines=lines, blind=details, frames=frames, full=full,
                blind_total=blind_total, frame_total=frame_total, flags=dict(flags))
