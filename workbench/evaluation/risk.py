"""只读首轮结构化裁决。候选分歧、证据质量与疑似过度推断分开处理。"""

import json
from dataclasses import dataclass, replace

from workbench.evaluation.place_text import location, valid_prediction


TITLES = {
    "mobile": "依赖可移动线索",
    "overlay": "依赖叠加信息",
    "country": "国家依据不足",
    "city": "城市依据不足",
    "conflict": "证据冲突未消解",
}


@dataclass(frozen=True)
class Screening:
    paired: bool
    disagreement: bool
    assessable: bool
    title: str = ""
    reason: str = ""
    check: str = ""
    over_refusal_reason: str = ""
    large_box: bool = False
    refusal_checked: bool = False
    box_checked: bool = False

    @property
    def over_refusal(self):
        return bool(self.over_refusal_reason)

    @property
    def alerts(self):
        labels = [label for label in (self.title, self.check) if label]
        if self.over_refusal:
            labels.append("疑似过度拒答")
        if self.large_box:
            labels.append("证据框过大")
        return labels

    def columns(self):
        return dict(risk_title=self.title or ("未标记" if self.assessable else None),
                    risk_reason=self.reason or None,
                    risk_over_refusal=self.over_refusal if self.refusal_checked else None,
                    risk_large_box=self.large_box if self.box_checked else None)


def _read(row, key, default):
    if not row.get(key):
        return default
    try:
        value = json.loads(row[key])
    except (TypeError, ValueError, RecursionError):
        return default
    return value if isinstance(value, type(default)) else default


def _valid(row):
    return (all(isinstance(row.get(k, ""), str) for k in ("country", "city", "reasoning"))
            and valid_prediction(row))


def _original(row):
    values = {k: row.get(k + "_original") for k in ("country", "city")}
    return location({k: v for k, v in values.items() if isinstance(v, str)})


def _same_place(a, b, *, country_only=False):
    """只比国家时忽略城市差异。中文译名不同时，仅用已知原名核对。"""
    end = 1 if country_only else 2
    first, second = location(a)[:end], location(b)[:end]
    if first == second:
        return True
    if tuple(map(bool, first)) != tuple(map(bool, second)):
        return False
    left, right = _original(a), _original(b)
    return all(not x or x == y or (s and s == t) for x, y, s, t in zip(first, second, left, right))


def _area(item):
    box = item.get("bbox") if isinstance(item, dict) else None
    if (not isinstance(box, list) or len(box) != 4
            or not all(type(v) in (int, float) and 0 <= v <= 1000 for v in box)):
        return 0
    left, top, right, bottom = box
    return max(0, right - left) * max(0, bottom - top)


def _verified_country_clue(audit, a, b):
    """单路线索必须能追溯到盲读观察、评审意见和原候选的有效框。"""
    ref = audit.get("country_clue")
    if not isinstance(ref, str) or not ref.startswith("E") or not ref[1:].isdigit():
        return False
    visual = audit.get("observations")
    items = visual.get("observations") if isinstance(visual, dict) else None
    if not isinstance(items, list) or not any(isinstance(item, dict) and item.get("ref") == ref
                                              and item.get("observation") for item in items):
        return False
    reviews = audit.get("reviews")
    if not isinstance(reviews, list):
        return False
    for review in reviews:
        if not isinstance(review, dict) or review.get("ref") != ref:
            continue
        source = review.get("source")
        number = review.get("id")
        if (source not in ("A", "B") or type(number) is not int
                or review.get("verdict") not in ("支持", "已纠正")):
            return False
        candidate = a if source == "A" else b
        return bool(location(candidate)[0]) and any(
            _area(item) and item.get("id") == number for item in _read(candidate, "evidence_details", []))
    return False


def _refusal_reason(audit, a, b, country_only):
    country, city = location(a)
    same_country = bool(country) and _same_place(a, b, country_only=True)
    same_city = same_country and bool(city) and _same_place(a, b)
    if country_only:
        return "两路候选给出同一国家和城市，融合只保留国家。请核查城市依据。" if same_city else ""
    if same_country:
        subject = "同一国家和城市" if same_city else "同一国家"
        return f"两路候选给出{subject}，融合后未能定位。请核查共同线索。"
    if _verified_country_clue(audit, a, b):
        return "有候选提供了经核验的国家线索，融合后未能定位。请核查该线索是否指向现场。"
    return ""


def screen(row):
    """单模型、降级、旧裁决及完全拒答均不计入具名定位的风险筛查分母。"""
    a, b = (_read(row, key, {}) for key in ("fusion_a", "fusion_b"))
    paired = _valid(a) and _valid(b)
    disagreement = paired and not _same_place(a, b)
    valid = _valid(row)
    country, city = location(row) if valid else ("", "")
    areas = [_area(item) for item in _read(row, "evidence_details", [])] if valid else []
    missing = country and "evidence_details" in row and (not areas or not all(areas))
    audit = _read(row, "fusion_audit", {})
    code, reason = audit.get("risk_code"), audit.get("risk_reason")
    refused = (valid and paired and not country and not city and audit.get("decision") == "拒答"
               and audit.get("level", "不可定位") == "不可定位" and audit.get("candidate", "无") == "无")
    partial = (valid and paired and bool(country) and not city and audit.get("decision") == "仅国家"
               and audit.get("level", "仅国家") == "仅国家")
    checked = refused or partial
    result = Screening(paired, disagreement, False, check="证据或框缺失" if missing else "",
                       refusal_checked=checked,
                       over_refusal_reason=_refusal_reason(audit, a, b, partial) if checked else "",
                       box_checked=any(areas), large_box=any(area > 900_000 for area in areas))
    if (not paired or not country or str(audit.get("decision")).startswith(("降级", "技术失败", "拒答"))
            or not isinstance(reason, str) or not reason.strip()):
        return result
    if code == "none":
        return replace(result, assessable=True)
    if not isinstance(code, str) or code not in TITLES or reason.strip() == "无" or (code == "city" and not city):
        return result
    return replace(result, assessable=True, title=TITLES[code], reason=reason.strip())
