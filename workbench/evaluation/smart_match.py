"""评估时核对地名。只发送主名称、参考名称和预测已有的辅助地名。"""

import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import field_validator

from workbench import PROJECT_ROOT, PROMPTS
from workbench.common.sample_images import DATASET
from workbench.location.judge import Record, ResponsesClient, gpt_settings
from workbench.common.token_usage import complete_totals, token_counts
from workbench.location.vlm import ConfigurationError, UNKNOWN, prompt_version


PROMPT = (PROMPTS / "smart_match.txt").read_text("utf-8")
CACHE = PROJECT_ROOT / "runs" / ".smart-match"
SAMPLE = DATASET / "matches.json"
BATCH_SIZE = 16
FIELDS = ("pred_country", "pred_city", "truth_country", "truth_city")
HINTS = ("country_original", "city_original", "country_aliases", "city_aliases")
Verdict = Literal["相同", "不同", "不确定"]


class Decision(Record):
    country: Verdict
    city: Verdict
    reason: str

    @field_validator("reason")
    @classmethod
    def short_reason(cls, value):
        if len(value) > 120 or not value.isprintable() or not re.search(r"[㐀-鿿]", value):
            raise ValueError("缺少简短的中文匹配理由")
        return value


class Item(Decision):
    id: int


class Reply(Record):
    matches: list[Item]


SCHEMA = Reply.model_json_schema()
VERSION = prompt_version(PROMPT + json.dumps(SCHEMA, sort_keys=True, ensure_ascii=False))


def settings(backend=None):
    """始终使用评审 C 的配置，不继承翻译或深度分析的独立设置。"""
    return dict(gpt_settings(backend), version=VERSION)


def _key(config, pair):
    data = json.dumps([config, pair], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _valid_pair(pair):
    if len(pair) not in (4, 8) or not all(isinstance(value, str) for value in pair[:4]):
        return False
    names = pair[:4]
    if len(pair) == 8:
        country, city, countries, cities = pair[4:]
        if not all(isinstance(group, tuple) and len(group) <= 2 for group in (countries, cities)):
            return False
        if (city or cities) and any(s.strip().casefold() in UNKNOWN for s in names[1::2]):
            return False
        names += (country, city) + countries + cities
    return (all(isinstance(v, str) and len(v) <= 100 and v.isprintable() for v in names)
            and not any(s.strip().casefold() in UNKNOWN for s in pair[:4:2]))


def _checked(decision, pair):
    if decision.city == "相同" and decision.country != "相同":
        raise ValueError("国家未确认，城市不能判为相同")
    if any(s.strip().casefold() in UNKNOWN for s in pair[1:4:2]) and decision.city != "不确定":
        raise ValueError("缺少城市名称")
    return decision.model_dump(exclude={"id"})


def _read(path, pair):
    try:
        entry = json.loads(path.read_bytes())
        if isinstance(entry, dict) and entry.get("key") == path.stem:
            return _checked(Decision.model_validate(entry.get("decision")), pair)
    except (OSError, TypeError, ValueError, RecursionError):
        pass
    return None


def _write(path, decision):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        payload = dict(key=path.stem, decision=decision)
        pending.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _parse(text, batch):
    """编号按本次请求独立分配。重复或损坏的项不能挤占其他地点的判定。"""
    try:
        data = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict) or set(data) != {"matches"} or not isinstance(data["matches"], list):
        return {}
    unique = {}
    for raw in data["matches"]:
        key = raw.get("id") if isinstance(raw, dict) else None
        if type(key) is int and 1 <= key <= len(batch):
            unique[key] = raw if key not in unique else None
    results = {}
    for key, raw in unique.items():
        pair = batch[key - 1]
        try:
            results[pair] = _checked(Item.model_validate(raw), pair)
        except (TypeError, ValueError):
            continue
    return results


def saved_result(config, decisions):
    usage = dict(requested=0, cached=len(decisions), failed=0, input_tokens=0, output_tokens=0)
    return dict(config=config, decisions=decisions, usage=usage)


def first_pass_digest(rows):
    """复核会重写 Excel。逐行核对原始数据，仅排除人工意见和自动生成的风险标记。"""
    editable = {"evidence_review", "retry_evidence_review"}
    original = [{k: v for k, v in row.items()
                 if k not in editable and not k.startswith(("review_", "blind_", "risk_"))}
                for row in rows]
    return hashlib.sha256(json.dumps(original, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sample_matches(prediction_hash, answer_hash, pairs, *, rows=None):
    """Use the saved decisions only when answers, original predictions and pairs match."""
    return _read_sample(SAMPLE, prediction_hash, answer_hash, pairs, rows)


def _read_sample(path, prediction_hash, answer_hash, pairs, rows=None):
    try:
        data = json.loads(path.read_bytes())
        if data["answers"] != answer_hash:
            return None
        expected = data.pop("sha256")
        raw = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != expected:
            return None
        if prediction_hash not in data["predictions"]:
            if not rows or not data.get("first_pass") or first_pass_digest(rows) != data["first_pass"]:
                return None
        standard = data["predictions"].get(prediction_hash) == "predictions.xlsx"
        found = {}
        for item in data["matches"]:
            parts = item["pair"]
            pair = tuple(parts[:6]) + tuple(tuple(group) for group in parts[6:])
            if not _valid_pair(pair):
                return None
            decision = _checked(Decision.model_validate(item["decision"]), pair)
            if standard:
                # 五列表没有 A、B 候选、原文和别名。只投影融合判定，避免同名候选覆盖它。
                if not item["fusion"]:
                    continue
                pair = pair[:4]
            if pair in found:
                return None
            found[pair] = decision
        if not found or set(found) != set(pairs):
            return None
        return dict(saved_result(data["config"], found), archive=data["batch"])
    except (OSError, TypeError, KeyError, ValueError, RecursionError):
        return None


def _inspect_cache(pairs, config, cache_dir, *, refresh=False):
    root = Path(cache_dir) if cache_dir is not None else CACHE
    unique = dict.fromkeys(pairs)
    decisions, pending = {}, {}
    for pair in unique:
        if not _valid_pair(pair):
            continue
        path = root / (_key(config, pair) + ".json")
        cached = None if refresh else _read(path, pair)
        if cached:
            decisions[pair] = cached
        else:
            pending[pair] = path
    return decisions, pending, len(unique)


def cached_matches(pairs, config, cache_dir=None):
    """只读本机已核验的匹配结果。缺失或损坏时跳过，不触发模型调用。"""
    return _inspect_cache(pairs, config, cache_dir)[0]


def resolve(pairs, config, *, cache_dir=None, refresh=False):
    """返回成功判定和本次用量。失败项不写入缓存，留给评分端按本地规则处理。"""
    decisions, pending, total = _inspect_cache(pairs, config, cache_dir, refresh=refresh)
    calls, warnings = [], []
    cached_count = len(decisions)
    requested = 0
    if pending:
        try:
            if not config.get("model"):
                raise ConfigurationError("缺少评审模型")
            client = ResponsesClient(config["model"], config["effort"], "智能地名匹配", config["backend"])
            queue = list(pending)
            with client.client or nullcontext():
                for start in range(0, len(queue), BATCH_SIZE):
                    batch = queue[start:start + BATCH_SIZE]
                    entries = [dict(id=i, **dict(zip(FIELDS, pair)),
                                    **{k: v for k, v in zip(HINTS, pair[4:]) if v})
                               for i, pair in enumerate(batch, 1)]
                    content = [dict(type="input_text", text=json.dumps({"pairs": entries}, ensure_ascii=False))]
                    requested += len(batch)
                    calls.append(token_counts({}))
                    text, stats = client.structured("smart_match", SCHEMA, content, 8192, instructions=PROMPT)
                    calls[-1] = token_counts(stats or {})
                    fresh = _parse(text, batch)
                    decisions.update(fresh)
                    if not refresh:
                        _store(fresh, pending, warnings)
        except (ConfigurationError, OSError, TypeError, ValueError):
            access = "本机 Codex 的 ChatGPT 登录" if config["backend"] == "codex" else "OpenAI API 密钥"
            warnings.append(f"智能匹配未完成，请检查{access}、模型权限和网络。未切换通道。")

    usage = complete_totals(calls)
    if None in usage.values():
        warnings.append("部分智能匹配请求未返回完整 Token 用量。")
    failed = total - len(decisions)
    if refresh and not failed:
        _store(decisions, pending, warnings)
    if failed:
        warnings.append(f"{failed} 对地名未能完成核对，沿用本地评分。")
    usage.update(cached=cached_count, requested=requested, failed=failed)
    if warnings:
        usage["warning"] = "".join(dict.fromkeys(warnings))
    return decisions, usage


def _store(decisions, pending, warnings):
    """重新匹配时，整批成功后才更新本机记录。随包示例始终只读。"""
    for pair, decision in decisions.items():
        try:
            _write(pending[pair], decision)
        except OSError:
            warnings.append("部分匹配结果未能写入本地缓存。")
