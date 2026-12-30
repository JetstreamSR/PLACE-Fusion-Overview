"""定位和评审完成后，按地名层级规范中文名称。缓存不含图片、文件名或判断依据。"""

import json
import os
import re
import sqlite3
import time
from contextlib import closing, nullcontext
from pathlib import Path

import openai

from workbench import PROJECT_ROOT, PROMPTS
from workbench.location import judge
from workbench.evaluation.place_text import region_name, simplified
from workbench.common.token_usage import token_counts
from workbench.location.vlm import (
    MODEL_TIMEOUT_SECONDS, ConfigurationError, UNKNOWN, V5_VERSION, model_option, prompt_version
)


PROMPT = (PROMPTS / "translate.txt").read_text("utf-8")
V6_PROMPT = (PROMPTS / "translate_v6.txt").read_text("utf-8")
V5_PROMPT = (PROMPTS / "translate_v5.txt").read_text("utf-8")
CACHE = PROJECT_ROOT / "runs" / ".translations.sqlite3"
FIELDS = ("country", "city", "geo_district", "geo_locality")
BATCH_SIZE = 16


class Place(judge.Record):
    id: int
    country: list[str]
    city: list[str]
    geo_district: list[str]
    geo_locality: list[str]


class Translations(judge.Record):
    places: list[Place]


SCHEMA = Translations.model_json_schema()


def _prompt(version, archived=False):
    if version == V5_VERSION:
        return V5_PROMPT
    return V6_PROMPT if archived else PROMPT


def _instructions(prompt):
    return prompt.strip() + "\n示例省略了空字段。实际输出须包含四个地名字段，输入缺失的层级返回空数组。"


def _gpt_config(version, model, backend, effort, *, previous=False, archived=False):
    # 同一模型可能走不同通道和推理强度。缓存、校准和续跑使用相同的版本摘要。
    signature = json.dumps([_instructions(_prompt(version, archived or previous)), SCHEMA, backend, effort or None],
                           ensure_ascii=False, sort_keys=True)
    if not previous:
        signature = "t2s-v1\n" + signature
    return dict(translation_model=model, translation_backend=backend, translation_effort=effort or None,
                translation_version=prompt_version(signature))


def config(version=None, backend=None, *, previous=False, match_version=None):
    """旧版 GPT 翻译跟随 C 的强度。新批次仅 CLI 翻译允许单独设置。"""
    settings = judge.gpt_settings(backend)
    if settings["backend"] == "codex" and not previous:
        settings["effort"] = model_option("CODEX_TRANSLATION_EFFORT") or settings["effort"]
    # 续跑、完整复用或沿用校准参数时，只在本机配置确实匹配的情况下使用旧模板。
    if match_version and not previous:
        archived = _gpt_config(version, **settings, archived=True)
        if archived["translation_version"] == match_version:
            return archived
    return _gpt_config(version, **settings, previous=previous)


def settings(version=None, backend=None):
    current = config(version, backend)
    return current["translation_model"], current["translation_version"]


def legacy_config(version, model):
    """旧批次的百炼请求使用原提示词和缓存键。"""
    return dict(translation_model=model, translation_version=prompt_version(_prompt(version, archived=True)))


def _checked_config(version, saved):
    """按版本摘要确定校验规则，旧批次沿用原有译名和缓存。"""
    if saved is None:
        return config(version), True, _prompt(version)
    model = saved.get("translation_model")
    if model and saved == legacy_config(version, model):
        return saved, False, _prompt(version, archived=True)
    channel, effort = saved.get("translation_backend"), saved.get("translation_effort")
    if channel in ("api", "codex"):
        for previous, archived in ((False, False), (False, True), (True, True)):
            if saved == _gpt_config(version, model, channel, effort, previous=previous, archived=archived):
                return saved, not previous, _prompt(version, archived)
    raise ConfigurationError("翻译通道或版本与批次记录不符，请核对翻译配置。")


def _request(config, entries, *, prompt=None):
    """翻译单独请求，只提交已有地名及层级。任何错误都不能切换服务。"""
    model = config["translation_model"]
    if not model:
        raise ConfigurationError("请在 .env 中填写翻译使用的评审模型 JUDGE_MODEL。")
    data = json.dumps({"places": entries}, ensure_ascii=False)
    if "translation_backend" in config:
        client = judge.ResponsesClient(model, config.get("translation_effort"), "地名翻译",
                                      config["translation_backend"])
        with client.client or nullcontext():
            text, stats = client.structured("translation", SCHEMA, [dict(type="input_text", text=data)],
                                            4096, instructions=_instructions(prompt or PROMPT))
        return text, stats.get("input_tokens"), stats.get("output_tokens")

    # 只有通过旧版摘要校验的历史批次才使用此接口。
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise ValueError("未配置翻译密钥")
    url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    with openai.OpenAI(api_key=key, base_url=url, timeout=MODEL_TIMEOUT_SECONDS, max_retries=0) as client:
        reply = client.chat.completions.create(
            model=model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": prompt or PROMPT},
                      {"role": "user", "content": data}],
        )
    usage = getattr(reply, "usage", None)
    text = reply.choices[0].message.content if reply.choices else ""
    return text, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)


def _chinese(name):
    return (bool(re.search(r"[㐀-鿿]", name))
            and re.fullmatch(r"[㐀-鿿0-9 ·•・-]+", name) is not None)


def _targets(place, legacy=False):
    if not legacy:
        return [field for field, _ in place]
    # V5 批次继续使用原有筛选规则和缓存。
    # 汉字地名也可能是日文、韩文汉字或繁体。遇到这些上下文，一并核对下级译名。
    country = dict(place).get("country", "")
    foreign = bool(country) and (not _chinese(country) or country in {"韓國", "中國", "臺灣", "台灣", "澳門"})
    return [field for field, name in place
            if foreign or not _chinese(name) or (country in {"日本", "韩国"} and field != "country")]


def _names(values, limit, convert):
    """保留有序、独立的单个译名。首选名不合法时不把后面的别名提升为答案。"""
    names = []
    if isinstance(values, list):
        for value in values:
            name = value.strip() if isinstance(value, str) else ""
            if convert and len(name) <= 100:
                name = simplified(name)
            if not 0 < len(name) <= 100 or name in UNKNOWN or not _chinese(name):
                if not names:
                    break
                continue
            if name not in names:
                names.append(name)
                if len(names) == limit:
                    break
    return names


def _city_conflict(original, name, countries):
    """仅拦截明显的层级冲突。府、岛也可能属于城市本名，不统一删字或拒绝。"""
    if any(region_name(value, countries) for value in (original, name)):
        return True
    # 原文已经明示地理类型时，不能靠去掉类型词把它变成城市。
    return original in (name + "岛", name + "府") or bool(
        re.search(r"\s(?:province|prefecture|island|county)$", original, re.I))


def _validated(place, item, legacy, convert):
    """缓存与新回复共用相同校验，忽略所有未请求字段。"""
    item = item if isinstance(item, dict) else {}
    result = {k: _names(item.get(k), 3 if k in FIELDS[:2] else 1, convert) for k in _targets(place, legacy)}
    if legacy:
        return result
    source = {k: simplified(v) for k, v in place} if convert else dict(place)
    country = source.get("country", "")
    # 已有中文国家名若被改写，要求规范名或别名能回指原文。
    if _chinese(country) and country not in result["country"]:
        result["country"] = []
    if result.get("city"):
        countries = {country.casefold(), *result.get("country", [])}
        names = result["city"]
        valid = [name for name in names if not _city_conflict(source["city"], name, countries)]
        # 首选名有疑点时回退原文，不把候补译名提升为定位结论。
        result["city"] = valid if names[0] in valid else []
    return result


def _read_reply(text, count):
    """按编号匹配，漏项、重复编号或顺序变化不影响其他地点。"""
    payload = json.loads(text)
    items = payload.get("places") if isinstance(payload, dict) else None
    by_id = {}
    if isinstance(items, list):
        for item in items:
            key = item.get("id") if isinstance(item, dict) else None
            if type(key) is int and 1 <= key <= count:
                by_id[key] = item if key not in by_id else {}
    return by_id


def _cached(keys, cache_path, legacy, convert):
    """只有有效的完整译名可跨批复用。缓存不可用时仍处理本批。"""
    results = {}
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(cache_path, timeout=1)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS translations (key TEXT PRIMARY KEY, names TEXT)")
            for place, key in keys.items():
                cached = db.execute("SELECT names FROM translations WHERE key=?", (key,)).fetchone()
                if cached:
                    try:
                        names = _validated(place, json.loads(cached[0]), legacy, convert)
                    except (TypeError, ValueError, RecursionError):
                        continue
                    if all(names.values()):
                        results[place] = names
    except (OSError, sqlite3.Error):
        pass

    return results


def _lookup(places, config, cache_path, notify, legacy, convert, prompt):
    # 主动重译只在批内去重，不读写日常预测缓存。
    model, version = config["translation_model"], config["translation_version"]
    keys = {place: json.dumps([model, version, place], ensure_ascii=False) for place in places}
    results = _cached(keys, cache_path, legacy, convert) if cache_path else {}
    pending = [place for place in places if place not in results]
    if pending and notify and cache_path:
        notify("地名翻译")
    complete = []
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]
        if notify and not cache_path:
            notify(f"正在重译第 {start + 1}–{start + len(batch)} 组地名，共 {len(pending)} 组")
        entries = [dict(id=i, **dict(place)) for i, place in enumerate(batch, 1)]
        # 每次请求只记在首个未命中缓存的行，含两路候选的用量。
        owner = places[batch[0]]
        t0 = time.monotonic()
        counts = token_counts({})
        try:
            if prompt == PROMPT:
                text, inp, out = _request(config, entries)
            else:
                text, inp, out = _request(config, entries, prompt=prompt)
            counts = token_counts(dict(input_tokens=inp, output_tokens=out))
            items = _read_reply(text, len(batch))
        except ConfigurationError:
            if not cache_path:
                raise  # 手动重译遇到通道错误时立即停止，避免重复提交。
            items = {}
        except (openai.OpenAIError, OSError, ValueError, TypeError, AttributeError, IndexError, RuntimeError):
            items = {}
        owner["translation_seconds"] = round(owner["translation_seconds"] + time.monotonic() - t0, 3)
        for key, value in counts.items():
            prior = owner["translation_" + key]
            owner["translation_" + key] = None if value is None or prior is None else prior + value
        for i, place in enumerate(batch, 1):
            names = _validated(place, items.get(i), legacy, convert)
            results[place] = names
            if all(names.values()):
                complete.append((keys[place], json.dumps(names, ensure_ascii=False)))
    if cache_path and complete:
        try:
            with closing(sqlite3.connect(cache_path, timeout=1)) as db, db:
                db.executemany("INSERT OR REPLACE INTO translations VALUES (?, ?)", complete)
        except sqlite3.Error:
            pass
    return results


def translate_rows(rows, *, notify=None, cache_path=None, version=None, config=None, fresh=False):
    """原地更新首轮与候选。复用历史候选时始终从原名出发，未知字段永不补全。"""
    legacy = version == V5_VERSION
    config, convert, prompt = _checked_config(version, config)
    places, records = {}, []
    for row in rows:
        if "translation_backend" not in config:
            row.pop("translation_backend", None)
            row.pop("translation_effort", None)
        row.update(config, translation_seconds=0, translation_input_tokens=0,
                   translation_output_tokens=0, translation_warning="")
        for key in (None, "fusion_a", "fusion_b"):
            if key and not row.get(key):
                continue
            try:
                record = json.loads(row[key]) if key else row
            except (TypeError, ValueError, RecursionError):
                record = None
            if not isinstance(record, dict):
                row["translation_warning"] = "候选记录格式异常，已跳过。"
                continue
            context = {}
            for field in FIELDS:
                raw = record.get(field + "_original") or record.get(field)
                name = raw.strip() if isinstance(raw, str) else ""
                record[field + "_original"] = name or "未知"
                check_name = simplified(name) if convert else name
                record[field] = name if check_name.casefold() not in UNKNOWN else "未知"
                if record[field] != "未知":
                    context[field] = name
            place = tuple(context.items())
            if _targets(place, legacy):
                places.setdefault(place, row)
            records.append((row, key, record, place))

    cache = None if fresh else Path(cache_path or CACHE)
    results = _lookup(places, config, cache, notify, legacy, convert, prompt) if places else {}
    for row, key, record, place in records:
        missing, translated = [], []
        for field in _targets(place, legacy):
            names = results.get(place, {}).get(field)
            if names:
                record[field] = names[0]
                translated.append(field)
            else:
                missing.append(field)
        for field in FIELDS[:2]:
            aliases = results.get(place, {}).get(field, [])[1:]
            record[field + "_aliases"] = json.dumps(aliases, ensure_ascii=False)
        if missing:
            record["translation_status"] = "部分失败" if translated else "失败"
            label = {None: "预测", "fusion_a": "候选 A", "fusion_b": "候选 B"}[key]
            detail = "具体地点" if prompt == PROMPT else "乡镇或街道"
            labels = dict(zip(FIELDS, ("国家", "城市", "区县", detail)))
            hint = "未能翻译，已保留原名。" if legacy else "译名或层级未确认，已保留原文，请核对。"
            if prompt == PROMPT and missing == ["geo_locality"] and translated:
                record["translation_status"] = "具体地点保留原名"
                hint = "未确认通行中文名，已保留原文。"
            row["translation_warning"] += f"{label}的{'、'.join(labels[k] for k in missing)}{hint}"
        else:
            record["translation_status"] = "成功" if translated else "无需翻译"
        if key:
            row[key] = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
