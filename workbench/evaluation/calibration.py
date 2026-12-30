"""按作答层级离线拟合单参数逻辑校准。应用参数不读答案，也不调用模型。"""

import hashlib
import json
import math
import re

from workbench.common.sample_images import image_identity
from workbench.evaluation.place_text import location, match_location, valid_prediction


MIN_SAMPLES = 10
LEVELS = ("城市级", "仅国家")
FIT_STATUS = "拟合样本（保留原分）"
EPSILON = 1e-6


def _score(value):
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        try:
            score = float(value)
            if 0 <= score <= 1:
                return score
        except (ValueError, OverflowError):
            pass
    raise ValueError("置信度必须是 0 到 1 之间的数字。")


def _logit(p):
    p = min(1 - EPSILON, max(EPSILON, p))
    return math.log(p) - math.log1p(-p)


def _sigmoid(x):
    exp = math.exp(-abs(x))
    return (1 if x >= 0 else exp) / (1 + exp)


def shift(p, offset):
    return _sigmoid(_logit(_score(p)) + offset)


def _reason(n, hits):
    if n < MIN_SAMPLES:
        return f"有效样本不足 {MIN_SAMPLES} 条"
    if hits == 0 or hits == n:
        return "全部答错" if hits == 0 else "全部答对"
    return ""


def _fit_group(samples):
    n = len(samples)
    hits = sum(hit for _, hit in samples)
    reason = _reason(n, hits)
    offset = None
    if not reason:
        # 对数似然的导数为命中数减预测概率之和。只调截距时，概率之和严格递增。
        logits = [_logit(p) for p, _ in samples]
        target = math.log(hits / (n - hits))
        low, high = target - max(logits), target - min(logits)
        for _ in range(60):
            middle = (low + high) / 2
            if math.fsum(_sigmoid(x + middle) for x in logits) < hits:
                low = middle
            else:
                high = middle
        offset = (low + high) / 2
    return dict(n=n, hits=hits, offset=offset, reason=reason)


def _audit(row):
    raw = row.get("fusion_audit")
    if not raw:
        return None
    try:
        audit = json.loads(raw)
        if isinstance(audit, dict) and isinstance(audit.get("decision"), str):
            return audit
    except (TypeError, ValueError, RecursionError):
        pass
    raise ValueError("融合裁决记录不完整，无法校准。")


def level(row):
    """只处理模型首轮实际报出的地点。降级后的单条候选不能代表融合模型。"""
    if not valid_prediction(row):
        return None
    country, city = location(row)
    if not country:
        return None
    audit = _audit(row)
    if audit and audit["decision"].startswith(("降级", "技术失败", "拒答")):
        return None
    return "城市级" if city else "仅国家"


def example(row, answer, *, smart=None):
    group = level(row)
    expected, target = location(answer)
    if not group or not expected or (group == "城市级" and not target):
        return None
    match = match_location(row, answer, smart=smart)
    return group, match.country_ok if group == "仅国家" else match.city_ok


def _digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()[:32]


def place_key(answer):
    country, city = location(answer)
    return _digest([country, city]) if country and city else ""


def profile_id(profile):
    return _digest(profile)


def _valid_signature(value):
    fields = {"model", "prompt_version"}
    if isinstance(value, dict) and "translation_model" in value:
        fields.update(("translation_model", "translation_version"))
    return (isinstance(value, dict) and set(value) in (fields, fields | {"judge_version", "effort"})
            and all(isinstance(v, str) and (k == "effort" or v.strip()) for k, v in value.items()))


def signature_for(model, prompt_version, fusion=None, translation=None):
    result = dict(model=model, prompt_version=prompt_version)
    if translation and (translation.get("translation_model") or translation.get("translation_version")):
        result.update(translation_model=translation.get("translation_model"),
                      translation_version=translation.get("translation_version"))
    if fusion is not None:
        result.update(judge_version=fusion.get("version"), effort=fusion.get("effort"))
    if not _valid_signature(result):
        raise ValueError("缺少模型、提示词版本或融合配置，请使用包含完整记录的工作簿。")
    return result


def _identity(rows):
    if not rows:
        raise ValueError("预测表没有数据行。")
    signature = None
    images = []
    for row in rows:
        current = signature_for(row.get("model"), row.get("prompt_version"), _audit(row), row)
        if signature is not None and current != signature:
            raise ValueError("同一批次的模型、提示词版本或推理强度不一致。")
        signature = current
        images.append(_image_key(row.get("image_sha256")))
    return signature, images


def _batch(rows):
    if any(r.get("calibration") or r.get("raw_confidence") not in (None, "") for r in rows):
        raise ValueError("请使用原始预测，不能重复校准。")
    return _identity(rows)


def _image_key(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{64}", value):
        raise ValueError("缺少有效图片摘要，请使用包含完整记录的原始工作簿。")
    return image_identity(value.lower())


def _unique_batch(rows):
    signature, images = _batch(rows)
    if len(images) != len(set(images)):
        raise ValueError("校准集中有重复图片，请先按图片内容去重。")
    return signature, images


def half_fit_names(rows):
    """按原图摘要稳定对半分，不看答案、置信度和表格顺序。奇数时验证组多一张。"""
    _, digests = _unique_batch(rows)
    if len(rows) < 2:
        raise ValueError("对半划分至少需要两张不同的图片。")
    names = [r["image_name"] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError("图片名重复，无法划分拟合组和验证组。")
    return {name for _, name in sorted(zip(digests, names))[:len(rows) // 2]}


def fit(rows, answers, *, smart=None):
    signature, images = _unique_batch(rows)
    if len(answers) != len(rows) or {r.get("image_name") for r in rows} != answers.keys():
        raise ValueError("标准答案与校准集的文件名或数量不匹配。")
    samples = {k: [] for k in LEVELS}
    places = set()
    for row, digest in zip(rows, images):
        answer = answers[row["image_name"]]
        if answer.get("SHA-256") and _image_key(answer["SHA-256"]) != digest:
            raise ValueError(f"{row['image_name']} 的图片摘要与答案不匹配。")
        if place := place_key(answer):
            places.add(place)
        if sample := example(row, answer, smart=smart):
            group, hit = sample
            samples[group].append((_score(row.get("confidence")), hit))
    groups = {k: _fit_group(values) for k, values in samples.items()}
    return dict(version=1, signature=signature, groups=groups, images=sorted(images), places=sorted(places))


def _valid_id(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value)


def _valid_places(values):
    return isinstance(values, list) and all(map(_valid_id, values)) and len(set(values)) == len(values)


def _valid_offset(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_profile(profile):
    error = ValueError("校准参数格式或样本统计异常，请使用本程序导出的 JSON。")
    if (not isinstance(profile, dict) or set(profile) != {"version", "signature", "groups", "images", "places"}
            or type(profile["version"]) is not int or profile["version"] != 1
            or not _valid_signature(profile["signature"])):
        raise error
    images, places, groups = profile["images"], profile["places"], profile["groups"]
    if (not isinstance(images, list) or not images or not _valid_places(places) or len(places) > len(images)
            or len({_image_key(v) for v in images}) != len(images)
            or not isinstance(groups, dict) or set(groups) != set(LEVELS)):
        raise error
    for group in groups.values():
        if not isinstance(group, dict) or set(group) != {"n", "hits", "offset", "reason"}:
            raise error
        n, hits, offset = group["n"], group["hits"], group["offset"]
        if type(n) is not int or type(hits) is not int or not 0 <= hits <= n:
            raise error
        reason = _reason(n, hits)
        if group["reason"] != reason or (offset is None) != bool(reason):
            raise error
        if not reason:
            # 任何拟合截距都必须落在两端概率对应的可解区间内。
            target = math.log(hits / (n - hits))
            if not _valid_offset(offset) or not target - _logit(1) <= offset <= target - _logit(0):
                raise error
    if sum(g["n"] for g in groups.values()) > len(images):
        raise error
    return profile


def _metadata(profile, *, fold=None, cross_id=None):
    """预生成各层级和跳过情形的完整记录，避免发出模型请求后才发现单元格超长。"""
    validate_profile(profile)
    if fold is None and not any(g["offset"] is not None for g in profile["groups"].values()):
        raise ValueError("各层级均缺少可用校准参数，需补充有对有错的有效作答。")
    common = dict(id=profile_id(profile), places=profile["places"])
    if fold is not None:
        # fold 是本图所在的验证组。参数和城市列表只来自对组，一侧无可用参数仍保留逐图原因。
        common.update(fold=fold, cross_id=cross_id, groups=profile["groups"])
    records = {}
    for key in (*LEVELS, "技术失败或无效预测", "未报地点", "融合降级", FIT_STATUS):
        params = profile["groups"].get(key)
        status = (params["reason"] or "已校准") if params else key
        data = dict(common, status=status, offset=params["offset"] if params else None)
        records[key] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(records[key]) > 32767:
            raise ValueError("校准集地点过多，无法在 Excel 中完整保存验证信息。")
    return records


def check_profile(profile, signature, digests):
    records = _metadata(profile)
    expected = profile["signature"]
    if expected != signature:
        if ("judge_version" in expected) != ("judge_version" in signature):
            mode = "多模型融合" if "judge_version" in expected else "单模型定位"
            raise ValueError(f"定位模式不匹配。这份校准参数只适用于「{mode}」，请切换模式或更换参数。")
        if expected["model"].endswith(" [CLI]") != signature["model"].endswith(" [CLI]"):
            channel = "本机 Codex CLI" if expected["model"].endswith(" [CLI]") else "OpenAI API"
            raise ValueError(f"GPT 调用方式不匹配。这份校准参数用于「{channel}」。"
                             "请使用当前配置拟合的参数，或关闭校准。")
        fields = {"model": "模型或定位推理强度", "prompt_version": "定位提示词",
                  "judge_version": "评审提示词", "effort": "评审推理强度",
                  "translation_model": "翻译模型", "translation_version": "翻译配置"}
        differences = [label for key, label in fields.items() if expected.get(key) != signature.get(key)]
        raise ValueError(f"{'、'.join(differences)}与校准参数不匹配。请使用同配置的参数或关闭校准。")
    overlap = set(map(_image_key, profile["images"])).intersection(map(_image_key, digests))
    if overlap:
        raise ValueError(f"有 {len(overlap)} 张原图与校准集重合。为避免用拟合图片验证自身，"
                         "请换用新图或关闭校准。")
    return records


def mark_fit_rows(rows, profile, names):
    """复用拟合组的历史原分，沿用相同参数编号，供完整工作簿离线区分两组。"""
    record = _metadata(profile)[FIT_STATUS]
    for row in rows:
        if row["image_name"] in names:
            row.update(raw_confidence=row["confidence"], calibration=record)


def split_summary(rows):
    """区分单向验证与两组互换验证，单列实际使用参数的图片数。"""
    items = [read_metadata(row) for row in rows if row.get("calibration")]
    statuses = [item["status"] for item in items]
    if items and "fold" in items[0]:
        first = sum(item["fold"] == 1 for item in items)
        adjusted = statuses.count("已校准")
        return (f"交叉校准 · 第 1 组 {first} 张，第 2 组 {len(items) - first} 张"
                f"　·　已校准 {adjusted} 张，保留原分 {len(items) - adjusted} 张")
    count = statuses.count(FIT_STATUS)
    if not count:
        return ""
    return (f"拟合组 {count} 张保留原分　·　验证组 {len(statuses) - count} 张"
            f"　·　已校准 {statuses.count('已校准')} 张")


def load_profile(data):
    try:
        profile = json.loads(data)
    except (ValueError, TypeError, RecursionError):
        raise ValueError("无法读取校准参数，请选择有效的 JSON 文件。") from None
    _metadata(profile)
    return profile


def apply(rows, profile):
    """只调整有效层级的首轮分数。保留原始记录及每个未调整分数的原因。"""
    signature, images = _batch(rows)
    records = check_profile(profile, signature, images)
    return _adjust(rows, profile, records)


def _record_key(row):
    if group := level(row):
        return group
    if not valid_prediction(row):
        return "技术失败或无效预测"
    return "融合降级" if location(row)[0] else "未报地点"


def _adjust(rows, profile, records):
    output = []
    for row in rows:
        raw = _score(row.get("confidence"))
        group = _record_key(row)
        offset = profile["groups"].get(group, {}).get("offset")
        score = raw if offset is None else shift(raw, offset)
        output.append(dict(row, raw_confidence=raw, confidence=score, calibration=records[group]))
    return output


def cross_fit(rows, answers, *, smart=None):
    """每张图只用另一组原始预测拟合出的参数。两次拟合都完成后才调分。"""
    if len(rows) < 2 * MIN_SAMPLES:
        raise ValueError(f"交叉校准至少需要 {2 * MIN_SAMPLES} 张图片。")
    first = half_fit_names(rows)
    if {r["image_name"] for r in rows} != answers.keys():
        raise ValueError("标准答案与校准集的文件名或数量不匹配。")
    parts = [[r for r in rows if (r["image_name"] in first) == in_first] for in_first in (True, False)]
    profiles = [fit(part, {r["image_name"]: answers[r["image_name"]] for r in part}, smart=smart)
                for part in parts]
    cross_id = _digest([profile_id(p) for p in profiles])
    by_name = {}
    for fold, (part, other) in enumerate(zip(parts, reversed(profiles)), 1):
        records = _metadata(other, fold=fold, cross_id=cross_id)
        for row in _adjust(part, other, records):
            by_name[row["image_name"]] = row
    return [by_name[r["image_name"]] for r in rows]


def read_metadata(row):
    """读取工作簿时，以原分和记录的截距复核导出分数。"""
    raw = row.get("raw_confidence")
    if not row.get("calibration") and raw in (None, ""):
        return None
    try:
        data = json.loads(row["calibration"])
        offset = data["offset"]
        raw = _score(raw)
        if (not _valid_id(data["id"]) or not _valid_places(data["places"])
                or not isinstance(data["status"], str) or not data["status"].strip()
                or (data["status"] == "已校准") != (offset is not None)
                or (offset is not None and (not _valid_offset(offset) or not level(row)))):
            raise ValueError
        score = raw if offset is None else shift(raw, offset)
        if math.isclose(score, _score(row["confidence"]), rel_tol=0, abs_tol=1e-10):
            return data
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    raise ValueError(f"{row.get('image_name', '')} 的校准记录与置信度不一致。")


def batch_metadata(rows):
    """普通批次只认一套参数。交叉批次用原图摘要重建两套参数，核验每行都来自对组。"""
    rows = list(rows)
    items = [read_metadata(r) for r in rows]
    present = [item for item in items if item is not None]
    if not present:
        return items
    if len(present) != len(items):
        raise ValueError("完整记录缺少校准信息。")
    if not any("fold" in m or "cross_id" in m or "groups" in m for m in items):
        if len({m["id"] for m in items}) != 1:
            raise ValueError("同一工作簿混用了不同的校准参数。")
        return items

    error = ValueError("交叉校准分组或参数不一致，请载入完整的交叉校准工作簿。")
    signature, images = _identity(rows)
    if len(images) < 2 * MIN_SAMPLES or len(set(images)) != len(images):
        raise error
    ordered = sorted(images)
    mid = len(ordered) // 2
    parts = [ordered[:mid], ordered[mid:]]
    # 第 2 组记录的是第 1 组的拟合统计，反之亦然。缺行、串组或混入普通参数均会校验失败。
    records = dict(zip(images, items))
    profiles = [dict(version=1, signature=signature, images=part, places=m["places"], groups=m.get("groups"))
                for part, m in zip(parts, (records[ordered[-1]], records[ordered[0]]))]
    for p in profiles:
        validate_profile(p)
    cross_id = _digest([profile_id(p) for p in profiles])
    expected = [{k: json.loads(v) for k, v in _metadata(p, fold=i, cross_id=cross_id).items()}
                for i, p in enumerate(reversed(profiles), 1)]
    for row, image, item in zip(rows, images, items):
        group = 0 if image < ordered[mid] else 1
        if type(item.get("fold")) is not int or item != expected[group][_record_key(row)]:
            raise error
    return items
