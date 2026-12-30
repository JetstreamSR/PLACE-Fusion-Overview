"""统一工作台、工作簿与命令行的 Token 口径。每次请求只归入一个模型。"""

import json

TOKEN_KEYS = ("input_tokens", "output_tokens")


def gpt_label(model, effort, backend="api"):
    channel = {"api": "OpenAI API", "codex": "本机 Codex CLI"}.get(backend, "未知调用方式")
    return f"{model} · {str(effort).capitalize() if effort else '未记录强度'} · {channel}"


def token_counts(usage):
    """只接受服务端返回的非负整数，两个方向可以独立缺失。"""
    counts = {}
    for key in TOKEN_KEYS:
        value = usage.get(key)
        counts[key] = value if type(value) is int and value >= 0 else None
    return counts


def complete_totals(calls):
    """写入数值列时只填完整合计。没有发出请求计零，缺失用量留空。"""
    totals = {}
    for key in TOKEN_KEYS:
        numbers = [c.get(key) for c in calls]
        totals[key] = sum(numbers) if all(type(n) is int and n >= 0 for n in numbers) else None
    return totals


def add_translation_tokens(totals, row):
    """合计包括本图翻译，首轮模型及评审的明细保持独立。"""
    if row.get("translation_model"):
        translated = {key: row.get("translation_" + key) for key in TOKEN_KEYS}
        totals.update(complete_totals([totals, translated]))


def _translations(row, prefix=""):
    model = row.get(prefix + "translation_model")
    if not model:
        return
    counts = {}
    for key in TOKEN_KEYS:
        value = row.get(prefix + "translation_" + key)
        counts[key] = int(value) if isinstance(value, str) and value.isdecimal() else value
    if any(n != 0 for n in counts.values()):
        suffix = " [CLI]" if row.get(prefix + "translation_backend") == "codex" else ""
        yield "地名翻译", model + suffix, [token_counts(counts)], False


def _locator_calls(row, prefix=""):
    if not row or row.get("reused"):
        return []
    details = row.get(prefix + "token_details")
    if details:
        return json.loads(details)
    # 早期工作簿只保存了每轮合计。离线评分读取 Excel 时，整数会转成字符串。
    values = {}
    for key in TOKEN_KEYS:
        value = row.get(prefix + key)
        values[key] = int(value) if isinstance(value, str) and value.isdecimal() else value
    return [token_counts(values)]


def fusion_totals(a, b, calls):
    """候选的历史用量保留在原始记录里，不计入本批。"""
    totals = {}
    live = []
    for prefix, group in (("fusion_a_", _locator_calls(a)), ("fusion_b_", _locator_calls(b)),
                          ("judge_", calls)):
        totals.update({prefix + key: n for key, n in complete_totals(group).items()})
        live.extend(group)
    totals.update(complete_totals(live))
    return totals


def _groups(row):
    yield from _translations(row)
    if row.get("fusion_audit"):
        audit = json.loads(row["fusion_audit"])
        for key, role in (("a", "定位 A"), ("b", "定位 B")):
            candidate = json.loads(row.get("fusion_" + key) or "{}")
            name = candidate.get("model") or audit.get("model_" + key)
            if name:
                yield role, name, _locator_calls(candidate), candidate.get("reused", False)
        suffix = " [CLI]" if audit.get("backend") == "codex" else ""
        yield "评审", audit["judge"] + suffix, audit["calls"], bool(audit.get("carried_from"))
    elif row.get("model"):
        yield "单模型", row["model"], _locator_calls(row), False
        failures = json.loads(row.get("retry_failures") or "[]")
        for record in failures:
            yield from _translations(record)
            yield "单模型", record.get("model") or row["model"], _locator_calls(record), False
        # 失败时 retry_* 是最后一次失败的副本，不能与失败列表重复计算。
        status = row.get("retry_status")
        if status == "成功" or (status == "失败" and not failures):
            yield from _translations(row, "retry_")
            yield "单模型", row.get("retry_model") or row["model"], _locator_calls(row, "retry_"), False


def _display(calls, key, reused):
    if not calls:
        return "0（复用）" if reused else "0（未调用）"
    known = [c[key] for c in calls if type(c.get(key)) is int and c[key] >= 0]
    if not known:
        return "未返回"
    return f"{sum(known):,}" + ("（部分）" if len(known) < len(calls) else "")


def analysis_usage(calls, label="本次深度分析"):
    """分析阶段单列，不合入首轮定位，也不重复累计缓存里的历史消耗。"""
    fresh = [call for call in calls if not call.get("cached")]
    numbers = [_display(fresh, key, bool(calls)) for key in TOKEN_KEYS]
    return f"{label}　输入 {numbers[0]} Token　输出 {numbers[1]} Token"


def token_summary(rows):
    """各模型本批已知用量。单模型合并首轮和增强，评审合并两阶段。"""
    groups = {}
    reused = set()
    for row in rows:
        try:
            for role, model, calls, borrowed in _groups(row):
                key = (role, model)
                if not isinstance(model, str) or not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
                    raise ValueError
                groups.setdefault(key, []).extend(calls)
                if borrowed:
                    reused.add(key)
        except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
            raise ValueError("模型 Token 记录格式异常，请检查完整工作簿。") from None
    return [{"用途": role, "模型": model,
             "输入 Token": _display(calls, "input_tokens", (role, model) in reused),
             "输出 Token": _display(calls, "output_tokens", (role, model) in reused)}
            for (role, model), calls in groups.items()]


def token_report(rows):
    return "\n".join(f"{r['用途']} · {r['模型']}　输入 {r['输入 Token']} Token　输出 {r['输出 Token']} Token"
                     for r in token_summary(rows))
