"""人工和 AI 使用同一套拒答规则。离线 AI 记录只适用于对应的首轮预测和答案。"""

import csv
import hashlib
import json
from collections import Counter

from workbench.common.sample_images import DATASET
from workbench.evaluation.place_text import is_refusal, location

LEVELS = {"不可定位": 0, "仅国家": 1, "城市级": 2}
ARCHIVE = DATASET / "audit.json"


def blind_verdict(row, answer):
    """只核对审核员声称能认出的地名。答错或待定不能证明照片不可定位。"""
    level = row.get("blind_level")
    if not level:
        return "未提交"
    if level == "不可定位":
        return level
    country, city = location(row, "blind_")
    truth_country, truth_city = location(answer)
    if country and country == truth_country:
        if level == "仅国家" or (level == "城市级" and city and city == truth_city):
            return level
    return "待复核"


def refusal_marks(row, level):
    """两级都没有作答时各计一次。两级的分母有重叠。"""
    return {label: "合理" if LEVELS[level] < depth else "过度"
            for depth, (label, place) in enumerate(zip(("国家", "城市"), location(row)), 1)
            if not place}


def review_digest(rows, *, answers=False):
    # 核验绑定图片、首轮判断和框内描述。允许调整行序、增加人工意见和导出复核表。
    keys = ("country", "city") if answers else (
        "image_sha256", "model", "prompt_version", "timestamp", "country", "city",
        "geo_district", "geo_locality", "reasoning", "evidence_details")
    content = [[name, *(str(row.get(k) or "") for k in keys)] for name, row in sorted(rows.items())]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def archive_votes(records, answers=None, *, report=False):
    """读取已完成的审核。缺失、损坏、记录不完整或答案不匹配时不展示，不影响正常评分。"""
    if not records or not ARCHIVE.is_file() or not all(r.get("image_sha256") for r in records.values()):
        return None
    try:
        data = json.loads(ARCHIVE.read_text(encoding="utf-8"))
        if len(records) != data["size"] or review_digest(records) not in data["predictions"]:
            return None
        if answers is not None and (review_digest(answers, answers=True) != data["answers"]
                or any(a.get("SHA-256") and a["SHA-256"] != records[n]["image_sha256"]
                       for n, a in answers.items())):
            return None
        if answers is not None and any(location(answers[n]) != location(item["reference"])
                                       for n, item in data["blind"].items()):
            return None
        if set(data["blind"]) != {n for n, r in records.items() if is_refusal(r)}:
            return None
        if any(not isinstance(item.get("reason"), str) or item.get("level") not in (*LEVELS, "待定")
               for item in data["blind"].values()):
            return None
        summary = _summarize(records, data)
        return summary if report else (data if summary else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None


def saved_ai_review(records, answers=None):
    return archive_votes(records, answers, report=True)


def archive_answers(archive):
    """只为已验证的 V9 扩展审核补齐原先没有拒答的图片答案。"""
    try:
        with (DATASET / "answers.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = {row["image_name"]: row for row in csv.DictReader(f)}
        if review_digest(rows, answers=True) == archive["answers"]:
            return rows
    except (KeyError, OSError, UnicodeError, csv.Error):
        pass
    return {n: v["reference"] for n, v in archive["blind"].items()}


def _summarize(records, data):
    counts = {"国家": Counter(), "城市": Counter()}
    blind, frames = [], []
    for name, item in sorted(data["blind"].items()):
        row = records[name]
        # 只用被冻结的匿名判读，不读取也不写入工作簿的人工意见。
        opinion = {"blind_" + key: item[key] for key in ("level", "country", "city")}
        verdict = blind_verdict(opinion, item["reference"])
        marks = refusal_marks(row, verdict) if verdict in LEVELS else {}
        for kind, choice in marks.items():
            counts[kind][choice] += 1
        conclusion = "待复核" if not marks else "、".join(k + v + "拒答" for k, v in marks.items())
        blind.append({"图片": name, "核对结果": conclusion, "AI 独立判断": " / ".join(
            p for p in (item["country"], item["city"]) if p) or item["level"],
            "参考答案": item["reference"]["country"] + " / " + item["reference"]["city"],
            "判断依据": item["reason"]})
    for name, row in sorted(records.items()):
        for box in json.loads(row.get("evidence_details") or "[]"):
            vote = data["evidence"][name][str(box["id"])]
            if vote["label"] not in ("支持", "矛盾", "无法确认"):
                return None
            frames.append({"图片": name, "证据编号": box["id"], "AI 核验": vote["label"],
                           "核验理由": vote["reason"]})
    votes = Counter(v["AI 核验"] for v in frames)
    pending = sum(i["核对结果"] == "待复核" for i in blind)
    metrics = [(k + "合理拒答比例", c["合理"], c.total()) for k, c in counts.items()]
    metrics.append(("证据支持率", votes["支持"], len(frames)))
    lines = ['AI 辅助审核 · 已保存的独立判读，未计入人工结果',
             f'拒答 {len(blind)} 张，有效 {len(blind)-pending} 张，待复核 {pending} 张']
    for label, hits, total in metrics:
        value = f"{hits/total:.2%} ({hits}/{total})" if total else "未测"
        lines.append(f"{label}　{value}")
    lines.append(f'逐框核验 {len(frames)} 条，支持 {votes["支持"]}，矛盾 {votes["矛盾"]}，无法确认 {votes["无法确认"]}。只核对画面与描述。')
    return dict(metrics=metrics, lines=lines, blind=blind, frames=frames)
