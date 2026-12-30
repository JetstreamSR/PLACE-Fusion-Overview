"""从已完成的评估生成 Markdown。只使用首轮记录，离线导出不加载模型。"""

import json
import re
from collections import Counter
from html import escape
from math import isfinite

from evaluate import aliases, location, normalize


CHECKS = {
    "国家错误": "核对固定地标。核实制服、车辆或品牌是否也可能出现在其他国家。",
    "城市错误": "先核对地名原文、译名与行政层级，再查画面能否排除同国的其他城市。",
    "城市拒答": "检查是否有遗漏的城市级固定标识。只报国家时，分数仅针对国家。",
    "完全拒答": "回看原图，确认是否有足以区分地点的线索。必要时请未看过答案的审核员独立判断。",
    "技术失败": "检查解码、请求和输出校验记录，补跑时保留首轮失败记录。",
    "缺失预测": "核对输入清单和文件名，检查是否遗漏图片或缺少有效输出。",
}
FUSION_NOTE = ("沿用首轮地名规则，只计有完整答案、两路及融合均有效且未降级的图片。"
               "未给出城市记为拒答。A、B 和两路合看使用同一组图片，不能相加。")
SCOPE_NOTE = ("沿用首轮地名规则，先看国家，再看城市。每张只归一类。异译和地名层级差异也可能造成未命中。"
              "拒答计入相应层级的未命中，是否应当作答还需看图。")
HYPOTHESIS_NOTE = ("分析模型已看到标准答案，给出的原因是待验证的推测，不能作为独立复核结论。"
                   "原因统计只覆盖已分析的图片。")


def _changes(rows):
    """对每路分别核对改对、补对、改错与转为拒答的数量。"""
    for role in ("定位 A", "定位 B"):
        group = {r["原作答"]: r for r in rows if r["对照"] == role}
        if group:
            hits = group.get("命中", {})
            yield (role, hits.get("图片数", 0), sum(r["融合命中"] for r in group.values()),
                   group.get("报错", {}).get("融合命中", 0), group.get("拒答", {}).get("融合命中", 0),
                   hits.get("融合报错", 0), hits.get("融合拒答", 0))


def fusion_summary(rows):
    """按同一组可比图片，逐路说明增加和失去的城市命中。"""
    summaries = []
    for role, before, after, fixed, added, wrong, lost in _changes(rows):
        changes = [(fixed, "张由错答改对"), (added, "张由拒答改为答对"),
                   (wrong, "张由答对改错"), (lost, "张由答对改为拒答")]
        detail = "，".join(f"{n} {label}" for n, label in changes if n) or "命中的图片相同"
        summaries.append(f"{role} 命中 {before} 张，融合命中 {after} 张。{detail}。")
    return summaries


def _read(value, default):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return default
    return value if isinstance(value, type(default)) else default


def _text_fields(row, keys):
    return {k: row[k].strip()[:1600] for k in keys if isinstance(row.get(k), str) and row[k].strip()}


def _prediction(row):
    data = _text_fields(row, ("country", "city", "country_original", "city_original", "reasoning"))
    for field in ("country", "city"):
        if field in data and (names := aliases(row, field)):
            data[field + "_aliases"] = [name[:120] for name in names]
    try:
        score = float(row.get("confidence"))
        if isfinite(score) and 0 <= score <= 1:
            data["confidence"] = score
    except (TypeError, ValueError, OverflowError):
        pass
    evidence = []
    for item in _read(row.get("evidence_details"), [])[:3]:
        if not isinstance(item, dict):
            continue
        fact = _text_fields(item, ("description",))
        if type(item.get("id")) is int:
            fact["id"] = item["id"]
        box = item.get("bbox")
        if (isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) for v in box)
                and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
            fact["bbox"] = box
        if fact:
            evidence.append(fact)
    data["evidence"] = evidence
    return data


def case_context(case):
    """逐项提取可发给 D 的字段。排除文件信息、人工意见、增强和其他标注列。"""
    if not case.analyzable:
        raise ValueError("该记录没有可分析的预测与答案。")
    answer = {k: v if normalize(v) else "" for k, v in _text_fields(case.answer, ("country", "city")).items()}
    data = dict(answer=answer, final=_prediction(case.row), kind=case.kind, tags=case.tags)
    for role in ("A", "B"):
        if candidate := _read(case.row.get("fusion_" + role.lower()), {}):
            data[role] = _prediction(candidate)
    if audit := _read(case.row.get("fusion_audit"), {}):
        review = _text_fields(audit, ("decision", "candidate", "level", "risk_code", "risk_reason"))
        review["reviews"] = []
        for item in _read(audit.get("reviews"), [])[:6]:
            if isinstance(item, dict):
                fact = _text_fields(item, ("source", "ref", "verdict", "reason"))
                if type(item.get("id")) is int:
                    fact["id"] = item["id"]
                review["reviews"].append(fact)
        visual = _read(audit.get("observations"), {})
        review["observations"] = [_text_fields(item, ("ref", "observation"))
                                  for item in _read(visual.get("observations"), [])[:6] if isinstance(item, dict)]
        data["review"] = review
    return data


def case_row(case):
    return {"图片": case.name, "类型": case.kind, "首轮": case.prediction, "参考": case.reference,
            "置信度": f"{case.confidence:.1%}" if case.confidence is not None else "—",
            "核查提示": "、".join(case.tags) or "—", "匹配理由": case.match_reason}


def _md(value):
    # 转义外部表格及模型文本中的显式 Markdown 链接、图片和 HTML。
    text = escape(" ".join(str(value).split()), quote=False)
    return re.sub(r"([\\|`*_{\}\[\]~])", r"\\\1", text)


def _table(rows):
    if not rows:
        return []
    names = list(rows[0])
    def line(values):
        return "| " + " | ".join(_md(v) for v in values) + " |"
    return [line(names), line(["---"] * len(names)), *(line(row[k] for k in names) for row in rows), ""]


def _details(case, result):
    row = case_row(case)
    lines = [f"### {_md(case.name)} · {case.kind}", "",
             f"首轮 **{_md(case.prediction)}**，置信度 {_score_text(case)}。参考 **{_md(case.reference)}**。", ""]
    context = case_context(case)
    if case.match_reason:
        lines.append(f"- 匹配理由　{_md(case.match_reason)}")
    if case.tags:
        lines.append(f"- 核查提示　{_md(row['核查提示'])}")
    candidates = []
    for role in ("A", "B"):
        if prediction := context.get(role):
            place = "/".join(prediction.get(field, "未知") for field in ("country", "city"))
            candidates.append(f"定位 {role}　{_md(place)}")
    if candidates:
        lines.append("- " + "　·　".join(candidates))
    final = context["final"]
    original = final.get("city_original")
    if original and normalize(original) and original != final.get("city"):
        lines.append(f"- 城市原文　{_md(original)}")
    decision = context.get("review", {}).get("decision")
    if decision:
        lines.append(f"- 评审裁决　{_md(decision)}")
    if reason := final.get("reasoning"):
        lines.append(f"- 首轮依据　{_md(reason)}")
    for item in final["evidence"]:
        if description := item.get("description"):
            box = " · 框 " + _md(item["bbox"]) if item.get("bbox") else ""
            lines.append(f"- 证据记录　{_md(description)}{box}")
    if result:
        lines.extend(["", f"**模型推测 · {_md(result['category'])}**", "",
                      f"- 可能原因　{_md(result['reason'])}", f"- 核查依据　{_md(result['evidence'])}",
                      f"- 不确定性　{_md(result['uncertainty'])}", f"- 建议　{_md(result['suggestion'])}"])
    check = CHECKS[case.kind]
    if "两路城市命中，融合拒答" in case.tags:
        check = "回看两路证据能否独立识别这座城市，再核对评审为何放弃。候选答对也可能是猜中。"
    elif any(tag in case.tags for tag in ("仅原名或别名匹配", "地名层级待核实")):
        check = "核对原名、译名和行政层级，区分同地异译与实际错地。"
    lines.append(f"- 怎样核实　{check}")
    return [*lines, ""]


METRIC_SCOPE = {
    "国家准确率": "有国家标注",
    "城市准确率": "两级标注齐全，国家和城市均命中才计分",
    "完整定位率": "答案表全部图片，统计同时报出国家和城市的比例",
    "完整定位精确率": "两级标注齐全且完整作答",
    "正确时平均置信度": "两级标注齐全且完整作答，两级都对",
    "错误时平均置信度": "两级标注齐全且完整作答，至少一级错",
}

# 主类与 error_cases._kind 一一对应，复测时同时检查误报与拒答。
KINDS = {
    "国家错误": ("国家未匹配，即使未报城市也归此类", "核查国家误报数与国家命中率"),
    "城市错误": ("国家正确，报出的城市未匹配", "同时看城市命中与完整定位精确率"),
    "城市拒答": ("国家正确，有城市标注却未报城市", "统计补对与新增误报的城市数"),
    "完全拒答": ("有国家标注，未报出地点", "独立盲审合理与过度拒答，再核对新增误报"),
    "技术失败": ("图片处理、请求或输出校验失败", "另存补跑结果，核对恢复数与剩余失败数"),
    "缺失预测": ("缺少对应记录或必要预测字段无效", "按文件名核对重复、缺失和多余记录"),
}


def _score_text(case):
    if case.confidence is None:
        return "—"
    country, city = location(case.row)
    level = "城市" if city else ("仅国家" if country else "完全拒答")
    return f"{case.confidence:.1%}（{level}）"


def _metric(value):
    return "无可统计样本" if value.startswith("N/A") else value


def _overview(report):
    data = report.errors
    partial = sum(bool(country and not city) for country, city in map(location, report.answers.values()))
    lines = [f"答案表共 {data.total} 张，首轮未命中与异常 {len(data.cases)} 张。"
             f"缺少国家标注 {data.skipped} 张，只有国家标注 {partial} 张。", ""]
    if data.cases:
        top = max(data.counts, key=data.counts.get)
        lines.extend([f"**优先核查**　{top}共 {data.counts[top]} 张。{CHECKS[top]}", ""])
        country_only = [c for c in data.cases if c.kind == "国家错误" and "分数仅针对国家" in c.tags]
        if country_only:
            names = "、".join(_md(c.name) for c in country_only[:3])
            lines.extend([f"仅报国家的作答中有 {len(country_only)} 张国家错误（{names}"
                          f"{'等' if len(country_only) > 3 else ''}）。这些错误不计入完整作答的平均置信度。", ""])
    elif data.skipped == data.total:
        lines.extend(["缺少可用地点标注，无法判断定位对错。", ""])
    else:
        lines.extend(["在有标注的层级未发现未命中或技术异常。", ""])
    if report.run_info:
        lines.append(f"- **运行记录**　{_md(report.run_info)}")
    if report.judge_info:
        lines.append(f"- **融合评审**　{_md(report.judge_info)}")
    lines.extend([f"- **评分方式**　{_md(report.match_info)}", "",
                  *_table([{"首轮指标": k, "结果": _metric(v), "统计范围": METRIC_SCOPE[k]}
                           for k, v in report.metrics.items()]),
                  "缺失预测、技术失败和拒答计入相应层级的未命中。缺少标注的层级不判对错。"
                  "答案表以外的预测、人工修正和二次识别不参与首轮评分。", ""])
    accepted = [m for m in report.matches if m["方案"] in ("单模型", "融合")
                and "智能匹配" in (m["国家匹配"], m["城市匹配"])]
    if accepted:
        limit = "仅列前 3 张。" if len(accepted) > 3 else ""
        lines.extend([f"首轮有 {len(accepted)} 张通过智能核对确认了同地名称。{limit}", ""])
        lines.extend(f"- {_md(m['图片'])}　{_md(m['匹配理由'])}" for m in accepted[:3])
        lines.append("")
    return lines


def _distribution(report):
    data = report.errors
    total = len(data.cases)
    rows = [{"类型": kind, "张数": n, "占未命中与异常": f"{n/total:.1%}" if total else "无可统计样本",
             "如何判断": KINDS[kind][0]} for kind, n in data.counts.items()]
    lines = [SCOPE_NOTE, "", *_table(rows)]
    if getattr(report, "ai_review", None):
        lines += ["**AI 辅助审核**", ""] + ["- " + _md(t) for t in report.ai_review["lines"][1:]] + [""]
    if report.refusal_lines:
        lines.extend("- " + _md(line.replace("N/A (0/0)", "无可统计样本")) for line in report.refusal_lines if line)
        lines.append("")
    if not any("合理拒答比例" in line and "N/A" not in line for line in report.refusal_lines):
        lines.extend(["**人工合理拒答比例未测。** 暂无可判定的人工审核样本。", ""])
    lines.extend(["技术失败和缺失预测不算拒答。只审拒答图无法判断有多少已作答的图片本该拒答。", ""])
    return lines


def _scenes(report):
    if not report.scenes:
        return ["未提供场景标注。", ""]
    rows = [{"场景": s["场景"], "总张数": s["图片数"], "国家准确率": _metric(s["国家准确率"]),
             "城市准确率": _metric(s["城市准确率"]), "未命中与异常": e["未命中与异常"]}
            for s, e in zip(report.scenes, report.errors.scenes, strict=True)]
    lines = ["分场景统计沿用首轮评分。分母只包括有相应标注的图片，每张图只归入一个场景。", "",
             *_table(rows)]
    special = next((r for r in rows if r["场景"] == "反诈专项"), None)
    if special and special["未命中与异常"]:
        lines.extend([f"反诈专项 {special['总张数']} 张中有 {special['未命中与异常']} 张未命中或异常。"
                      "可对照第 7 节的文件名复查，留意各场景样本量的差异。", ""])
    return lines


def _examples(data, mode, model, results, failures, usage):
    lines = []
    if model:
        lines.extend([f"分析模型 D · {_md(model)}", "",
                      f"{_md(mode)} · 已分析 {len(results)} 张，记录未完成 {len(failures)} 张。", "",
                      HYPOTHESIS_NOTE, ""])
        if usage:
            lines.extend([_md(usage), ""])
        if results:
            lines.extend(_table([{"推测原因": label, "张数": count} for label, count in
                                 Counter(r["category"] for r in results.values()).most_common()]))
        if failures:
            lines.extend(_table([{"图片": name, "未完成原因": why} for name, why in failures.items()]))
    examples = {c.name: c for c in data.examples}
    examples.update({c.name: c for c in data.cases if c.analyzable and c.name in results})
    if not examples:
        return [*lines, "没有可分析的预测与答案配对。" if data.cases else "无错例可展示。", ""]
    lines.extend(["优先展示高分误报和有代表性的分歧。以下依据来自模型记录，需对照原图核验。"
                  "框坐标范围为 0–1000。仅有标准五列时，依据限于首轮文字。", ""])
    for case in examples.values():
        lines.extend(_details(case, results.get(case.name)))
    return lines


def _fusion(data):
    if not data.fusion:
        return ["无可比记录。需要完整答案、有效的两路候选及未降级的融合结果。", ""]
    n = sum(r["图片数"] for r in data.fusion if r["对照"] == "定位 A")
    lines = [f"融合前后对照可比较 {n} 张，另有 {data.total - n} 张未参与。{FUSION_NOTE}", "",
             *_table([{"城市级对照": role + " → 融合", "错答改对": fixed, "拒答后答对": added,
                       "答对后改错": wrong, "答对后拒答": lost, "净增命中": fixed + added - wrong - lost}
                      for role, _, _, fixed, added, wrong, lost in _changes(data.fusion)]),
             *(f"- {s}" for s in fusion_summary(data.fusion)), ""]
    both = next((r for r in data.fusion if r["原作答"] == "两路命中"), None)
    if both:
        lines.extend([f"两路都命中的 {both['图片数']} 张中，融合保留 {both['融合命中']} 张，"
                      f"改错 {both['融合报错']} 张，放弃城市 {both['融合拒答']} 张。", ""])
    return lines


def _suggestions(data):
    if not data.cases:
        return ["本批没有可据以提出改动的错例。建议用未参与开发的图片继续验证。", ""]
    return _table([{"优先问题": f"{kind} · {n} 张", "建议改动": CHECKS[kind], "复测时检查": KINDS[kind][1]}
                   for kind, n in Counter(data.counts).most_common(3) if n])


def _appendix(data):
    if not data.cases:
        return ["没有未命中或异常记录。", ""]
    rows = []
    for c in data.cases:
        reason = c.row.get("reasoning") if c.kind == "技术失败" else c.match_reason
        row = {"文件名": c.name, "类型": c.kind}
        if data.scenes:
            row["场景"] = c.scene or "未分组"
        rows.append({**row, "首轮国家 / 城市": c.prediction, "参考国家 / 城市": c.reference,
                     "置信度及层级": _score_text(c), "匹配理由或异常说明": reason or c.match_reason,
                     "核查提示": "、".join(c.tags) or "—"})
    return [f"共 {len(rows)} 张，每图一行。分数不可用时显示「—」。", "", *_table(rows)]


def markdown_report(report, *, mode="基础分析", model="", results=None, failures=None, usage=""):
    """工作台和命令行共用同一份首轮报告。可选的深度分析只补充案例。"""
    data = report.errors
    sections = [
        ("整体表现概览", _overview(report)),
        ("错误类型及数量分布", _distribution(report)),
        ("不同场景的表现", _scenes(report)),
        ("典型错误案例与原因分析", _examples(data, mode, model, results or {}, failures or {}, usage)),
        ("多模型融合带来的改善与损失", _fusion(data)),
        ("改进建议", _suggestions(data)),
        ("完整错误记录附录", _appendix(data)),
    ]
    lines = ["# 错误案例分析报告", ""]
    for number, (title, body) in enumerate(sections, 1):
        lines.extend([f"## {number}　{title}", "", *body])
    return "\n".join(lines).rstrip() + "\n"
