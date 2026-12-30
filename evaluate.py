"""Score original predictions locally. Only --smart-match enables online place-name checks."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from workbench.evaluation.review import LEVELS, blind_verdict, refusal_marks
from workbench.evaluation.calibration import FIT_STATUS, batch_metadata, split_summary
from workbench.evaluation.error_cases import Breakdown, build_cases
from workbench.evaluation.place_text import (
    PlacePair, aliases, is_refusal, location, match_location, normalize, valid_prediction
)
from workbench.common.token_usage import gpt_label, token_report


REVIEW_OPTIONS = ("待核验", "支持", "矛盾", "无法确认")


def by_name(table, title, required):
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"{title}缺少列 {', '.join(sorted(missing))}")
    names = table["image_name"]
    if names.str.strip().eq("").any():
        raise ValueError(f"{title}存在空文件名")
    if names.duplicated().any():
        raise ValueError(f"{title}文件名重复 {names[names.duplicated()].iloc[0]}")
    return table.set_index("image_name").to_dict("index")


def read_tables(source, *, prediction):
    """既可以读取命令行路径，也可以读取 Streamlit 上传的内存文件。"""
    if hasattr(source, "seek"):
        source.seek(0)
    suffix = Path(getattr(source, "name", source)).suffix.lower()
    options = dict(dtype=str, keep_default_na=False)  # 例如 NA 可以是实际的国家代码
    details = {}
    if suffix == ".csv":
        table = pd.read_csv(source, encoding="utf-8-sig", **options)
    elif suffix == ".xlsx":
        with pd.ExcelFile(source, engine="openpyxl") as book:
            table = book.parse(0, **options)
            if prediction and "完整记录" in book.sheet_names:
                extra = book.parse("完整记录", **options)
                if "retry_status" in extra:
                    details = by_name(extra, "完整记录", ["image_name", "retry_country", "retry_city"])
                elif {"evidence_details", "blind_level", "fusion_a", "fusion_b", "fusion_audit",
                      "calibration", "raw_confidence"} & set(extra.columns):
                    details = by_name(extra, "完整记录", ["image_name"])
    else:
        raise ValueError("仅支持 UTF-8 CSV 或 XLSX 文件")
    fields = ["image_name", "country", "city"]
    if prediction:
        fields += ["confidence", "reasoning"]
    rows = by_name(table, "预测表" if prediction else "答案表", fields)
    # 新版将首轮、翻译、证据和审核列放在同一张表，旧双表仍按文件名交叉校验。
    detail_keys = {"country_original", "city_original", "country_aliases", "city_aliases", "evidence_details",
                   "retry_status", "blind_level", "calibration", "raw_confidence", "fusion_audit", "token_details"}
    if prediction and not details and detail_keys.intersection(table.columns):
        details = rows
    return rows, details


def _prediction_records(predicted, details):
    """按文件名匹配详情，避免把另一批的风险理由或人工记录附到首表。"""
    if details and predicted.keys() != details.keys():
        raise ValueError("预测表与完整记录的图片名单不一致")
    records = {}
    for name, row in predicted.items():
        extra = details.get(name, {})
        for key in ("country", "city", "confidence", "reasoning"):
            if key in extra and row[key] != extra[key]:
                if key == "confidence" and confidence(row, name) == confidence(extra, name):
                    continue
                raise ValueError(f"{name} 在预测表与完整记录中的 {key} 不一致")
        records[name] = {**extra, **row, "image_name": name}
    return records


def read_prediction_rows(source):
    """读取首轮输出及可选详情。无答案也可分析 CSV 或工作簿。"""
    rows = list(_prediction_records(*read_tables(source, prediction=True)).values())
    batch_metadata(rows)
    return rows


def rate(hits, count):
    return f"{hits / count:.2%} ({hits}/{count})" if count else "N/A (0/0)"


def evidence_counts(row):
    """只统计本图首轮实际存在的证据，忽略多余的审核编号。"""
    if not row.get("evidence_details"):
        return Counter()
    try:
        items = json.loads(row["evidence_details"])
        reviews = json.loads(row.get("evidence_review") or "{}")
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("证据列表或审核记录不是有效的 JSON") from exc
    if not isinstance(items, list) or not isinstance(reviews, dict):
        raise ValueError("证据列表或审核记录格式异常")
    counts = Counter()
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            raise ValueError("证据缺少有效编号")
        choice = reviews.get(str(item["id"]))
        counts[choice if choice in REVIEW_OPTIONS else "待核验"] += 1
    return counts


def evidence_summary(counts):
    checked = counts.total() - counts["待核验"]
    return (f"已核验 {checked}/{counts.total()} 条　支持 {counts['支持']}　矛盾 {counts['矛盾']}　"
            f"无法确认 {counts['无法确认']}　支持率 {rate(counts['支持'], checked)}")


def scene_name(answer):
    """专项图片只算一次。第三方答案表可只提供 scene_type。"""
    if answer.get("分组", "").strip() == "反诈专项":
        return "反诈专项"
    return answer.get("来源场景", "").strip() or answer.get("scene_type", "").strip()


def scene_rows(scenes):
    if not any(scenes):
        return []
    return [
        {"场景": scene or "未分组", "图片数": counts["图片"],
         "国家准确率": rate(counts["国家命中"], counts["国家真值"]),
         "城市准确率": rate(counts["城市命中"], counts["城市真值"])}
        for scene, counts in scenes.items()
    ]


def _screening(rows):
    """只检查已保存的首轮预测。盲审、人工修正和答案都不参与风险判断。"""
    from workbench.evaluation.risk import screen

    total = valid = complete = paired = disagreements = assessed = failed = 0
    refused = boxed = 0
    flagged, over_refusals, large_boxes = [], [], []
    for row in rows:
        total += 1
        failed += (row.get("reasoning") or "").startswith("技术失败")
        if valid_prediction(row):
            valid += 1
            complete += bool(location(row)[1])
        risk = screen(row)
        paired += risk.paired
        disagreements += risk.disagreement
        assessed += risk.assessable
        refused += risk.refusal_checked
        boxed += risk.box_checked
        if risk.over_refusal:
            over_refusals.append(f"{row['image_name']} · {risk.over_refusal_reason}")
        if risk.large_box:
            large_boxes.append(row["image_name"])
        if risk.assessable and risk.title:
            flagged.append(f"{row['image_name']} · {risk.title} · {risk.reason}")
    metrics = [
        ("完整定位率", complete, total, "全部预测"),
        ("部分或完全拒答", valid - complete, valid, "有效预测"),
        ("候选分歧率", disagreements, paired, "两路候选均有效"),
        ("疑似过度推断占比", len(flagged), assessed, "已筛查且至少给出国家的融合结果"),
    ]
    if refused:
        metrics.append(("疑似过度拒答", len(over_refusals), refused, "两路候选均有效且融合只报国家或完全拒答的图片"))
    if boxed:
        metrics.append(("证据框过大", len(large_boxes), boxed, "首轮最终证据有有效框的图片"))
    lines = [f"首轮风险筛查 · 全部预测 {total} 张，有效 {valid} 张，技术失败 {failed} 张"]
    lines.extend(f"{label}　{rate(hits, count)}　分母为{base}" for label, hits, count, base in metrics)
    lines.append("筛查只提示需要复核的线索，不能据此判定定位错误。N/A 表示没有可统计的记录。")
    if flagged:
        lines.extend(["", "疑似过度推断 · 逐图原因", *flagged])
    if over_refusals:
        lines.extend(["", "疑似过度拒答 · 逐图原因", *over_refusals])
    if large_boxes:
        lines.append("证据框过大 · 单个最终框面积超过整图 90%　" + "、".join(large_boxes))
    return {label: (hits, count) for label, hits, count, _ in metrics}, "\n".join(lines)


def screening_summary(rows):
    """返回每项的分子和分母。分母为零代表不可用。"""
    return _screening(rows)[0]


def screening_text(rows):
    """不需要答案表的独立筛查报告。"""
    return _screening(rows)[1]


def refusal_report(predicted, answers):
    """工作台、文本报告和命令行共用同一套拒答统计。"""
    queue = {name: row for name, row in predicted.items() if is_refusal(row)}
    submitted = sum(bool(r.get("blind_level")) for r in queue.values())
    if 0 < submitted < len(queue):
        return ["", f"拒答盲审 · 已提交 {submitted}/{len(queue)} 张，全组完成后统计"], {}
    if not submitted and not any("可定位性" in a for a in answers.values()):
        return [], {}

    refusals = {"国家": Counter(), "城市": Counter()}
    judgments = {}
    eligible = 0
    for name, answer in answers.items():
        # 已开展盲审的批次只用盲审意见。旧批次仍支持独立标注列。
        row = (queue if submitted else predicted).get(name)
        if not row or (not submitted and not valid_prediction(row)):
            continue
        level = blind_verdict(row, answer) if submitted else answer.get("可定位性", "").strip()
        if level not in LEVELS:
            if submitted:
                judgments[name] = "待复核"
            continue
        eligible += 1
        marks = refusal_marks(row, level)
        for label, verdict in marks.items():
            refusals[label][verdict] += 1
        if marks:
            judgments[name] = "、".join(f"{k}{v}拒答" for k, v in marks.items())

    if submitted:
        pending = len(judgments) - eligible
        lines = ["", f"拒答盲审 · 已提交 {submitted} 张　有效 {eligible} 张　待复核 {pending} 张"]
        if submitted > len(judgments):
            lines.append(f"答案表未包含 {submitted - len(judgments)} 张盲审图片，已忽略")
    elif eligible:
        lines = ["", f"可定位性 · 有效标注与预测 {eligible} 张"]
    else:
        return ["", "可定位性 · 暂无同时具备明确人工标注和有效预测的图片"], {}
    for level, counts in refusals.items():
        valid = counts["合理"]
        lines.append(f"可评价的{level}拒答 {counts.total()} 张　合理 {valid}　过度 {counts['过度']}　"
                     f"合理拒答比例 {rate(valid, counts.total())}")
    return lines, judgments


def average(values):
    return f"{sum(values) / len(values):.3f} (n={len(values)})" if values else "N/A (n=0)"


def confidence(row, name, key="confidence"):
    try:
        score = float(row[key])
        if 0 <= score <= 1:
            return score
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{name} 的 {key} 必须为 0 到 1 的数字")


def _calibration_stats(level, source, samples, excluded):
    """五个等宽区间均左闭右开，最后一组包含 1。空区间不参与加权。"""
    n = len(samples)
    buckets = [[] for _ in range(5)]
    for score, hit in samples:
        buckets[min(int(score * 5), 4)].append((score, hit))
    bins = []
    for index, bucket in enumerate(buckets):
        if bucket:
            bins.append(dict(index=index, n=len(bucket),
                             mean_confidence=sum(p for p, _ in bucket) / len(bucket),
                             accuracy=sum(y for _, y in bucket) / len(bucket)))
    gap = sum(b["n"] * abs(b["mean_confidence"] - b["accuracy"]) for b in bins)
    return dict(level=level, source=source, n=n, excluded=excluded, bins=bins,
                mean_confidence=sum(p for p, _ in samples) / n if n else None,
                accuracy=sum(y for _, y in samples) / n if n else None,
                ece=gap / n if n else None,
                brier=sum((p - y) ** 2 for p, y in samples) / n if n else None)


def calibration_report(rows, answers, *, smart=None):
    """分别诊断两个作答层级。校准前后只比较相同样本，排除与拟合数据同城的记录。"""
    from workbench.evaluation.calibration import LEVELS as calibration_levels, example, place_key

    raw, paired = defaultdict(list), defaultdict(list)
    excluded = Counter()
    rows = list(rows)
    for row, meta in zip(rows, batch_metadata(rows)):
        name = row["image_name"]
        if meta and meta["status"] == FIT_STATUS:
            continue
        answer = answers.get(name)
        if not answer:
            continue
        try:
            target = example(row, answer, smart=smart)
        except ValueError:
            # 旧表可能只保留风险提示，缺少完整裁决时无法判断是否降级。
            if meta:
                raise
            continue
        if not target:
            continue
        level, hit = target
        score = confidence(row, name)
        if not meta or meta["status"] != "已校准":
            raw[level].append((score, hit))
            continue
        if place_key(answer) in meta["places"]:
            excluded[level] += 1
            continue
        paired[level].append((confidence(row, name, "raw_confidence"), score, hit))
    report = []
    for level in calibration_levels:
        if paired[level] or excluded[level]:
            for index, source in enumerate(("原始", "校准后")):
                points = [(pair[index], pair[2]) for pair in paired[level]]
                report.append(_calibration_stats(level, source, points, excluded[level]))
        elif raw[level]:
            report.append(_calibration_stats(level, "原始", raw[level], 0))
    return report


def calibration_lines(report):
    lines = ["", "置信度校准 · 按作答层级统计，5 个等宽区间，省略空区间"]
    if not report:
        return lines + ["暂无可核对的有效作答。"]
    for item in report:
        if item["source"] == "原始" and item["excluded"]:
            lines.append(f"{item['level']} · 剔除与校准集同城的 {item['excluded']} 张")
            if not item["n"]:
                lines.append("剔除后没有可比较的样本，ECE 和 Brier 均为 N/A。")
        if not item["n"]:
            continue
        lines.append(f"{item['level']} · {item['source']}　{item['n']} 张　均分 {item['mean_confidence']:.2%}　"
                     f"命中率 {item['accuracy']:.2%}　ECE {item['ece']:.2%}　Brier {item['brier']:.4f}")
        for group in item["bins"]:
            lo = group["index"] * 20
            lines.append(f"  [{lo}%, {lo + 20}%{']' if lo == 80 else ')'}　{group['n']} 张　"
                         f"均分 {group['mean_confidence']:.2%}　命中率 {group['accuracy']:.2%}")
    return lines


def compare_retries(pairs, triggered, failed, failure_count):
    lines = ["", f"增强对照 · 已触发 {triggered}，最终失败 {failed} 张，累计失败 {failure_count} 次",
             "仅统计有真值且两轮均成功的配对"]
    for level, changes in pairs.items():
        counts = Counter(changes)
        gain, loss = counts[False, True], counts[True, False]
        kept, missed = counts[True, True], counts[False, False]
        before, after = rate(kept + loss, len(changes)), rate(kept + gain, len(changes))
        lines.append(f"{level}有效配对 {len(changes)}，{before} → {after}，"
                     f"错转对 {gain}，对转错 {loss}，保持正确 {kept}，仍未命中 {missed}")
    lines.append("仅描述所选样本。未知计未命中，人工修正不计分。")
    return lines


def _comparison(records, answers, *, smart=None):
    """单模型、A、B 和融合共用同一匹配规则，缺失预测仍保留在答案分母。"""
    fused = any(record.get("fusion_audit") for record in records.values())
    schemes = [("定位 A", "fusion_a"), ("定位 B", "fusion_b"), ("融合", None)] if fused else [("单模型", None)]
    comparison, matches, alias_metrics = [], [], {}
    totals = defaultdict(Counter)
    primary, pending = {}, {}
    countries = city_labels = 0
    for name, answer in answers.items():
        expected, target = location(answer)
        countries += bool(expected)
        city_labels += bool(expected and target)
        for label, key in schemes:
            row = records.get(name, {})
            if key:
                try:
                    row = json.loads(row.get(key) or "{}")
                    if not isinstance(row, dict) or any(not isinstance(row.get(k, ""), str)
                                                        for k in ("country", "city", "reasoning")):
                        raise ValueError()
                except (ValueError, TypeError, RecursionError) as exc:
                    raise ValueError(f"{name} 的{label}记录格式异常") from exc
            country, city = location(row)
            match = match_location(row, answer, smart=smart)
            if key is None:
                primary[name] = match
            if match.pair:
                pending[match.pair] = None
            matches.append({"图片": name, "方案": label,
                            "预测": f"{row.get('country') or '未知'}/{row.get('city') or '未知'}",
                            "参考": f"{answer['country'] or '无标注'}/{answer['city'] or '无标注'}",
                            "国家匹配": match.country, "城市匹配": match.city, "匹配理由": match.reason})
            counts = totals[label]
            counts["国家含别名"] += match.country_ok or match.country == "别名匹配"
            counts["城市含别名"] += match.city_ok or match.city == "别名匹配"
            counts["国家命中"] += match.country_ok
            counts["城市命中"] += match.city_ok
            complete = bool(country and city and match.country != "技术失败")
            counts["完整定位"] += complete
            counts["完整且已标注"] += bool(complete and expected and target)

    for label, key in schemes:
        counts = totals[label]
        nation = rate(counts["国家含别名"], countries)
        place = rate(counts["城市含别名"], city_labels)
        if key is None:
            alias_metrics = {"国家准确率": nation, "城市准确率": place}
        if fused:
            comparison.append({"方案": label, "国家准确率": rate(counts["国家命中"], countries),
                               "城市准确率": rate(counts["城市命中"], city_labels),
                               "完整定位率": rate(counts["完整定位"], len(answers)),
                               "完整定位精确率": rate(counts["城市命中"], counts["完整且已标注"]),
                               "国家准确率（含别名）": nation, "城市准确率（含别名）": place})
    return comparison, alias_metrics, matches, primary, pending


def fusion_rows(records, answers, *, smart=None):
    return _comparison(records, answers, smart=smart)[0]


def _judge_info(records, answers):
    """只展示参与本次评估的历史配置，不从当前环境推断模型或强度。"""
    labels = set()
    repaired = carried = 0
    for name in answers:
        raw = records.get(name, {}).get("fusion_audit")
        if not raw:
            continue
        try:
            audit = json.loads(raw)
            if audit.get("judge"):
                labels.add(gpt_label(audit["judge"], audit.get("effort"), audit.get("backend", "api")))
                if audit.get("carried_from"):
                    carried += 1
                elif audit.get("repair_roles"):
                    repaired += 1
        except (ValueError, TypeError, AttributeError, RecursionError):
            continue
    info = "评审配置 C · " + " / ".join(sorted(labels)) if labels else ""
    if repaired:
        info += f"　补跑 {repaired} 张，沿用 {carried} 张。"
    elif carried:
        info += f"　完整复用 {carried} 张。"
    if (repaired or carried) and len(labels) > 1:
        info += "含不同评审配置，整批成绩不能归于单一配置。"
    return info


def _run_info(records, answers):
    """只汇总参与评分的已有记录。五列表无法还原模型或批次设置。"""
    rows = [records[name] for name in answers if name in records]
    dates, versions, reused = set(), set(), Counter()
    labels = []
    for row in rows:
        try:
            dates.add(datetime.fromisoformat(row.get("timestamp", "")).date())
        except ValueError:
            pass
        if not row.get("fusion_audit"):
            continue
        try:
            audit = json.loads(row["fusion_audit"])
        except (ValueError, TypeError, RecursionError):
            continue
        if isinstance(audit, dict) and isinstance(audit.get("version"), str):
            versions.add(audit["version"])
        for role in ("A", "B"):
            candidate = json.loads(row.get("fusion_" + role.lower()) or "{}")
            if candidate.get("reused") is True:
                reused[role] += 1
    if dates:
        labels.append("记录日期 " + (str(min(dates)) if len(dates) == 1 else f"{min(dates)} 至 {max(dates)}"))
    for title, values in (("模型", {r.get("model") for r in rows}),
                          ("定位提示词", {r.get("prompt_version") for r in rows}), ("评审提示词", versions)):
        if items := sorted(v for v in values if v):
            labels.append(title + " " + " / ".join(items))
    if reused:
        labels.append("复用独立预测 " + "、".join(f"{r} {n} 张" for r, n in sorted(reused.items())))
    if any(r.get("calibration") for r in rows):
        labels.append("含校准记录")
    elif any(r.get("prompt_version") for r in rows):
        labels.append("未记录校准")
    return " · ".join(labels)


@dataclass
class EvaluationReport:
    """界面和文本报告共用一次计分，保留每个指标的分母。"""
    text: str
    metrics: dict[str, str]
    cases: list[dict[str, str]]
    scenes: list[dict[str, str | int]]
    fusion: list[dict[str, str]] = field(default_factory=list)
    screening: dict[str, tuple[int, int]] = field(default_factory=dict)
    wrong_ranked: list[dict[str, str | float]] = field(default_factory=list)
    calibration: list[dict] = field(default_factory=list)
    alias_metrics: dict[str, str] = field(default_factory=dict)
    matches: list[dict[str, str]] = field(default_factory=list)
    errors: Breakdown | None = None
    judge_info: str = ""
    pending_pairs: list[PlacePair] = field(default_factory=list)
    match_info: str = ""
    answers: dict = field(default_factory=dict, repr=False)
    run_info: str = ""
    refusal_lines: list[str] = field(default_factory=list)
    ai_review: dict | None = field(default=None, repr=False)


def match_summary(smart):
    if smart is None:
        return "本地地名匹配 · 统一简繁、常用名称和市级后缀"
    config, usage = smart["config"], smart["usage"]
    label = gpt_label(config["model"], config["effort"], config["backend"])
    if smart.get("archive"):
        return (f"智能地名匹配 · 随包记录 {smart['archive']} · 原判定 {label} · "
                f"离线复用 {len(smart['decisions'])} 组。本次输入 0 Token，输出 0 Token。")
    numbers = [usage.get(k) if usage.get(k) is not None else "未返回" for k in ("input_tokens", "output_tokens")]
    fallback = f"另有 {usage['failed']} 组核对失败，沿用本地结果。" if usage["failed"] else ""
    return (f"智能地名匹配 · {label} · 已核对 {len(smart['decisions'])} 组，"
            f"其中 {usage['cached']} 组来自缓存。{fallback}本次输入 {numbers[0]} Token，输出 {numbers[1]} Token。")


def evaluate_report(predictions, ground_truth, *, smart=None, audit_root=None) -> EvaluationReport:
    predicted, details = read_tables(predictions, prediction=True)
    answers, _ = read_tables(ground_truth, prediction=False)
    if not answers:
        raise ValueError("答案表没有数据行")

    overall, scenes = Counter(), defaultdict(Counter)
    evidence = Counter()
    records = _prediction_records(predicted, details)
    comparison, alias_metrics, matches, primary, pending = _comparison(records, answers, smart=smart)
    screening, screening_report = _screening(records.values())
    refusal_lines, judgments = refusal_report(records, answers)
    complete = 0
    technical = triggered = failed = failure_count = 0
    correct, wrong = [], []
    pairs = {"国家": [], "城市": []}
    cases = []
    wrong_ranked = []

    # 以答案表为准。缺少预测的图片照样进入分母，额外预测不参与评分。
    for name, answer in answers.items():
        row = predicted.get(name, {})
        country, city = location(row)
        truth_country, truth_city = location(answer)
        is_error = row.get("reasoning", "").startswith("技术失败")
        technical += is_error
        country_ok, city_ok = primary[name].country_ok, primary[name].city_ok
        # 总体和分场景沿用相同口径。缺失地点标签只影响相应层级的分母。
        for counts in (overall, scenes[scene_name(answer)]):
            counts["图片"] += 1
            counts["国家真值"] += bool(truth_country)
            counts["城市真值"] += bool(truth_country and truth_city)
            counts["国家命中"] += country_ok
            counts["城市命中"] += city_ok
        score = None
        if country and city and not is_error:
            complete += 1
            if truth_country and truth_city:
                score = confidence(row, name)
                scores = correct if city_ok else wrong
                scores.append(score)

        extra = details.get(name, {})
        if row and not is_error:
            evidence.update(evidence_counts(extra or row))

        # 二次识别只进入独立的配对统计，绝不替换第一次预测。
        status = extra.get("retry_status", "")
        triggered += status in {"成功", "失败"}
        failed += status == "失败"
        failures = json.loads(extra.get("retry_failures") or "[]")
        failure_count += max(len(failures), int(status == "失败"))
        if status == "成功" and row and not is_error and truth_country:
            retry = {k.removeprefix("retry_"): v for k, v in extra.items() if k.startswith("retry_")}
            after = match_location(retry, answer, smart=smart)
            if after.pair:
                pending[after.pair] = None
            pairs["国家"].append((country_ok, after.country_ok))
            if truth_city:
                pairs["城市"].append((city_ok, after.city_ok))
            if smart is not None:
                matches.append({"图片": name, "方案": "增强",
                                "预测": f"{retry.get('country') or '未知'}/{retry.get('city') or '未知'}",
                                "参考": f"{answer['country'] or '无标注'}/{answer['city'] or '无标注'}",
                                "国家匹配": after.country, "城市匹配": after.city, "匹配理由": after.reason})

        # 只列出有标签支持的错误，缺失行和技术故障另作标记。
        if not row:
            reason = "缺失预测"
        elif is_error:
            reason = row["reasoning"]
        elif truth_country and not country_ok:
            reason = "国家未命中"
        elif truth_country and truth_city and not city_ok:
            reason = "城市未命中"
        else:
            continue
        if name in judgments:
            reason += " · " + judgments[name]
        first = f"{row.get('country') or '未知'}/{row.get('city') or '未知'}"
        reference = f"{answer['country'] or '无标注'}/{answer['city'] or '无标注'}"
        cases.append({"图片": name, "原因": reason, "首轮": first, "参考": reference})
        if score is not None and not is_error:
            wrong_ranked.append({"图片": name, "置信度": score, "首轮": first, "参考": reference})

    wrong_ranked.sort(key=lambda case: case["置信度"], reverse=True)
    extra_names = sorted(predicted.keys() - answers.keys())
    metrics = [
        ("国家准确率", "Country Accuracy", rate(overall["国家命中"], overall["国家真值"])),
        ("城市准确率", "City Accuracy", rate(overall["城市命中"], overall["城市真值"])),
        ("完整定位率", "Localizability Rate", rate(complete, len(answers))),
        ("完整定位精确率", "Localization Precision", rate(overall["城市命中"], len(correct) + len(wrong))),
        ("正确时平均置信度", "Avg Confidence (Correct)", average(correct)),
        ("错误时平均置信度", "Avg Confidence (Wrong)", average(wrong)),
    ]
    lines = [f"首轮定位 · 样本 {len(answers)}，缺失预测 {len(answers.keys() - predicted.keys())}，技术失败 {technical}"]
    lines.extend(f"{label:<26}{value}" for _, label, value in metrics)
    if extra_names:
        lines.append("已忽略额外预测 " + "、".join(extra_names))
    match_info = match_summary(smart)
    has_aliases = any("country_aliases" in row or "city_aliases" in row or "country_original" in row
                      or "city_original" in row for row in records.values())
    if has_aliases:
        lines.extend(["", "辅助评估 · 在主指标基础上另计原名或别名命中，城市须同时匹配国家",
                      "　".join(f"{key} {value}" for key, value in alias_metrics.items())])
    if smart is not None or has_aliases:
        lines.extend(["", match_info, "逐图匹配 · 仅原名或备选译名命中时不计入主指标"])
        lines.extend(f"{m['图片']} · {m['方案']} · 预测 {m['预测']} · 参考 {m['参考']} · "
                     f"国家{m['国家匹配']} · 城市{m['城市匹配']} · {m['匹配理由']}" for m in matches)
    judge_info = _judge_info(records, answers) if comparison else ""
    if comparison:
        lines.extend(["", "独立定位与融合对照"])
        if judge_info:
            lines.append(judge_info)
        lines.extend(row["方案"] + "　" + "　".join(f"{key} {value}" for key, value in row.items() if key != "方案")
                     for row in comparison)
    groups = scene_rows(scenes)
    if groups:
        lines.extend(["", "分场景评估 · 首轮"])
        lines.extend(f"{s['场景']} · {s['图片数']} 张　国家 {s['国家准确率']}　城市 {s['城市准确率']}" for s in groups)
    ai_review = None
    if details:
        from workbench.evaluation.audit import saved_review
        if audit_root is None and isinstance(predictions, (str, Path)):
            audit_root = Path(predictions).parent / "ai_review"
        ai_review = saved_review(audit_root, records, answers)
    if ai_review:
        lines.extend(["", *ai_review["lines"], "", "人工审核记录（单独统计）"])
        if not refusal_lines:
            lines.append("人工合理拒答比例未测")
    lines.extend(refusal_lines)
    if evidence:
        lines.extend(["", "首轮证据审核 · " + evidence_summary(evidence)])
    if not comparison and any("retry_status" in row for row in details.values()):
        lines.extend(compare_retries(pairs, triggered, failed, failure_count))
    # 标准五列预测的文本格式保持不变。工作台仍可独立导出筛查，也可查看错例排序。
    calibration = calibration_report(records.values(), answers, smart=smart) if details else []
    if details or comparison:
        if summary := split_summary(records.values()):
            lines.extend(["", summary, "定位指标按全批统计。校准前后只比较已校准、有答案且未与对应拟合组同城的记录。"])
        lines.extend(calibration_lines(calibration))
        lines.extend(["", screening_report])
        if wrong_ranked:
            lines.extend(["", "完整定位错误 · 按首轮置信度从高到低"])
            lines.extend(f"{c['图片']} · {c['置信度']:.2%} · 预测 {c['首轮']} · 参考 {c['参考']}"
                         for c in wrong_ranked)
    # 精简的外部预测表可能只有候选和裁决摘要，并未保存模型调用记录。
    usage = token_report(row for row in details.values()
                         if {"input_tokens", "output_tokens", "translation_model", "token_details"}.intersection(row))
    if usage:
        lines.extend(["", "本批模型用量 · 含已保存的重试和增强", usage])
    if cases:
        lines.extend(["", "首轮未命中与异常"])
        lines.extend(f"{c['图片']} · {c['原因']} · 预测 {c['首轮']} · 参考 {c['参考']}" for c in cases)
    report = EvaluationReport(text="\n".join(lines), metrics={name: value for name, _, value in metrics},
                            cases=cases, scenes=groups, fusion=comparison,
                            screening=screening, wrong_ranked=wrong_ranked, calibration=calibration,
                            alias_metrics=alias_metrics, matches=matches, judge_info=judge_info,
                            pending_pairs=list(pending), match_info=match_info, answers=answers,
                            run_info=_run_info(records, answers), refusal_lines=refusal_lines, ai_review=ai_review)
    report.errors = build_cases(report, records, answers)
    return report


def evaluate(predictions, ground_truth, *, smart=None):
    return evaluate_report(predictions, ground_truth, smart=smart).text


def add_match_options(parser, *, allow_saved=False):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--local-only", dest="smart_match", action="store_false",
                         help="Use only local scoring rules (default).")
    options.add_argument("--smart-match", action="store_true",
                         help="Send unresolved place names, references, originals and aliases to OpenAI. Charges may apply.")
    if allow_saved:
        options.add_argument("--use-saved-matches", action="store_true",
                             help="Use saved name matches for the bundled demo offline. Both inputs must match the demo.")
    parser.set_defaults(smart_match=False)
    parser.add_argument("--gpt-backend", choices=("api", "codex"), default="api",
                        help="For --smart-match only. Use the OpenAI API (default) or Codex CLI.")


def request_matches(pairs, backend):
    """命令行先完成本地评分，仅在有待核对地名时加载匹配服务。"""
    if not pairs:
        return None
    from workbench.evaluation import smart_match
    from workbench.location.vlm import ConfigurationError

    try:
        config = smart_match.settings(backend)
    except ConfigurationError as exc:
        print(f"智能地名匹配不可用，沿用本地评分。{exc}")
        return None
    decisions, usage = smart_match.resolve(pairs, config)
    if usage.get("warning"):
        print(usage["warning"])
    return dict(config=config, decisions=decisions, usage=usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--predictions", required=True, type=Path, help="Prediction file (CSV or XLSX).")
    parser.add_argument("--ground_truth", required=True, type=Path, help="Reference labels (CSV or XLSX), matched by image filename.")
    parser.add_argument("--error_report", type=Path, help="Save a local error analysis to a new Markdown file.")
    add_match_options(parser, allow_saved=True)
    args = parser.parse_args()
    try:
        if args.error_report and (args.error_report.suffix.lower() != ".md" or args.error_report.exists()):
            parser.error("错误案例报告请指定新的 .md 文件。")
        report = evaluate_report(args.predictions, args.ground_truth)
        smart = None
        if args.use_saved_matches:
            from workbench.evaluation.smart_match import sample_matches

            smart = sample_matches(hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                                   hashlib.sha256(args.ground_truth.read_bytes()).hexdigest(),
                                   report.pending_pairs, rows=read_prediction_rows(args.predictions))
            if not smart:
                raise ValueError("未找到与两张表相符的随包地名判定。请使用原始示例表和 data/matches.json。未调用模型。")
        elif args.smart_match and report.pending_pairs:
            smart = request_matches(report.pending_pairs, args.gpt_backend)
        if smart:
            report = evaluate_report(args.predictions, args.ground_truth, smart=smart)
        if args.error_report:
            from workbench.evaluation.error_report import markdown_report
            document = markdown_report(report)
            with args.error_report.open("x", encoding="utf-8") as output:
                output.write(document)
        print(report.text)
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
