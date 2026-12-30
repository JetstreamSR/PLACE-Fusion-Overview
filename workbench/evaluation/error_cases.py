"""从已有首轮评分整理未命中、拒答和异常。归类与筛选都不更改评分。"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from workbench.evaluation.place_text import HITS


KINDS = ("国家错误", "城市错误", "城市拒答", "完全拒答", "技术失败", "缺失预测")
CITY_RESULTS = {**dict.fromkeys(HITS, "命中"), "别名匹配": "报错", "未匹配": "报错", "拒答": "拒答"}
PAIRS = {
    ("命中", "命中"): "两路命中", ("命中", "报错"): "一对一错", ("命中", "拒答"): "一对一拒",
    ("报错", "报错"): "两路报错", ("报错", "拒答"): "一错一拒", ("拒答", "拒答"): "两路拒答",
}


@dataclass
class Case:
    name: str
    kind: str
    prediction: str
    reference: str
    confidence: float | None
    tags: list[str]
    analyzable: bool
    scene: str
    row: dict = field(repr=False)
    answer: dict = field(repr=False)
    match_reason: str = ""


@dataclass
class Breakdown:
    cases: list[Case]
    counts: dict[str, int]
    examples: list[Case]
    fusion: list[dict]
    scenes: list[dict]
    total: int
    skipped: int


def _kind(match):
    """每个未命中只归一类。先核对国家，避免把报错国家且不报城市算作城市拒答。"""
    country, city = match["国家匹配"], match["城市匹配"]
    if country in ("技术失败", "缺失预测"):
        return country
    if country == "拒答":
        return "完全拒答"
    if country not in HITS:
        return "国家错误"
    if city == "缺失预测":
        return "缺失预测"
    return "城市拒答" if city == "拒答" else "城市错误"


def _record_fusion(row, matches, flags, changes):
    """只看可比较的城市级配对。三组共用一个样本集，不能跨组相加。"""
    if not flags.paired or "融合" not in matches:
        return []
    try:
        audit = json.loads(row.get("fusion_audit") or "{}")
    except (ValueError, TypeError, RecursionError):
        return []
    decision = audit.get("decision") if isinstance(audit, dict) else ""
    if not isinstance(decision, str) or not decision or decision.startswith(("降级", "技术失败")):
        return []
    a, b, final = (CITY_RESULTS.get(matches[label]["城市匹配"]) for label in ("定位 A", "定位 B", "融合"))
    if not (a and b and final):
        return []
    pair = PAIRS.get((a, b)) or PAIRS[b, a]
    for group, before in (("定位 A", a), ("定位 B", b), ("两路合看", pair)):
        changes[group, before][final] += 1
    if final == "命中":
        return []
    if "命中" in (a, b):
        who = "两路" if a == b else ("A" if a == "命中" else "B")
        return [f"{who}城市命中，融合{final}"]
    if a == b == "报错" and not flags.disagreement:
        return ["两路同一地点均未命中"]
    return []


def _fusion_table(changes):
    data = []
    for group in ("定位 A", "定位 B", "两路合看"):
        outcomes = PAIRS.values() if group == "两路合看" else ("命中", "报错", "拒答")
        for before in outcomes:
            if counts := changes.get((group, before)):
                data.append({"对照": group, "原作答": before, "图片数": counts.total(),
                             "融合命中": counts["命中"], "融合报错": counts["报错"], "融合拒答": counts["拒答"]})
    return data


def _examples(cases):
    """先取高分误报，再覆盖融合损失、同错、别名与不同类型，最后按分数补齐。"""
    rows = sorted((case for case in cases if case.analyzable),
                  key=lambda c: (c.confidence is None, -(c.confidence or 0), c.name))
    selected = {}
    groups = [
        (c for c in rows if c.kind in ("国家错误", "城市错误")),
        (c for c in rows if "两路城市命中，融合拒答" in c.tags),
        (c for c in rows if any(t.endswith("城市命中，融合报错") for t in c.tags)),
        (c for c in rows if "两路同一地点均未命中" in c.tags),
        (c for c in rows if "仅原名或别名匹配" in c.tags),
    ]
    for group in groups:
        if example := next(group, None):
            selected[example.name] = example
    for case in rows:
        if not any(x.kind == case.kind for x in selected.values()):
            selected[case.name] = case
    # 仅报国家时的高分只指国家。补齐展示名额时，先选确实报错地点的案例。
    for case in sorted(rows, key=lambda c: c.kind not in ("国家错误", "城市错误")):
        if len(selected) >= 5:
            break
        selected[case.name] = case
    return list(selected.values())[:5]


def build_cases(report, records, answers):
    """复用逐图匹配和异常名单。分场景与总样本数以答案表为准。"""
    from evaluate import confidence, location, scene_name, valid_prediction
    from workbench.evaluation.risk import screen

    matches = defaultdict(dict)
    for item in report.matches:
        matches[item["图片"]][item["方案"]] = item
    misses = {case["图片"]: case for case in report.cases}
    cases = []
    changes, scenes = defaultdict(Counter), defaultdict(Counter)
    counts = dict.fromkeys(KINDS, 0)
    skipped = 0
    for name, answer in answers.items():
        scene = scene_name(answer)
        scenes[scene]["图片数"] += 1
        country, city = location(answer)
        skipped += not country
        row = records.get(name, {})
        if name not in misses and not row.get("fusion_audit"):
            continue
        flags = screen(row)
        group = matches[name]
        tags = _record_fusion(row, group, flags, changes)
        if name not in misses:
            continue
        match = group.get("融合") or group["单模型"]
        kind = _kind(match)
        analyzable = bool(country and valid_prediction(row))
        score = None
        if analyzable:
            try:
                score = confidence(row, name)
            except ValueError:
                # 外部表格可能未给拒答打分。不能将缺失的分数当成零。
                pass
            nation, place = location(row)
            if nation and not place:
                tags.append("分数仅针对国家")
            if "别名匹配" in (match["国家匹配"], match["城市匹配"]):
                tags.append("仅原名或别名匹配")
            if kind == "城市错误" and any(place == city + s or city == place + s
                                      for s in ("岛", "省", "府", "州", "县", "区")):
                tags.append("地名层级待核实")
            if flags.disagreement:
                tags.append("候选分歧")
            tags.extend(flags.alerts)
        miss = misses[name]
        cases.append(Case(name, kind, miss["首轮"], miss["参考"], score, tags, analyzable, scene, row, answer,
                          match["匹配理由"]))
        counts[kind] += 1
        scenes[scene][kind] += 1
        scenes[scene]["未命中与异常"] += 1

    scene_table = [{"场景": label or "未分组", "图片数": group["图片数"], "未命中与异常": group["未命中与异常"],
                    **{kind: group[kind] for kind in KINDS}}
                   for label, group in scenes.items()] if any(scenes) else []
    return Breakdown(cases, counts, _examples(cases), _fusion_table(changes), scene_table, len(answers), skipped)
