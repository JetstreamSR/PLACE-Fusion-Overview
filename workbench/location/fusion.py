"""双模型独立定位和两阶段视觉评审。每个成功阶段均可在本批次内续用。"""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

from workbench.location import judge
from workbench.common.sample_images import image_identity
from workbench.location.images import load_image, prepare_image
from predict import (RUN, check_translation, drop_legacy_fields, finalize_prediction, now, restore,
                     run_once, save_results)
from workbench.location.translate import FIELDS
from workbench.common.token_usage import fusion_totals, token_counts
from workbench.location.vlm import (
    LOCAL_NAME_VERSIONS, V6_VERSION, ConfigurationError, Locator, locator_label, model_option, model_settings,
    parse_result, prompt_version
)

MAX_OUTPUT = 4096  # 每次请求，含推理 token


def fusion_settings(backend=None, *, recorded=None):
    gpt = judge.gpt_settings(backend)
    previous = recorded or {}
    config = dict(a=locator_label(model_option("VLM_MODEL_A"), previous.get("a")),
                  b=locator_label(model_option("VLM_MODEL_B"), previous.get("b")),
                  judge=gpt["model"], effort=gpt["effort"], backend=gpt["backend"], version=judge.VERSION)
    if not config["a"] or not config["b"] or config["a"] == config["b"]:
        raise ConfigurationError("请为 VLM_MODEL_A、VLM_MODEL_B 配置两个不同的百炼视觉模型。")
    if not config["judge"]:
        raise ConfigurationError("请在 .env 中填写评审模型 JUDGE_MODEL。")
    return config


def model_label(config):
    suffix = " [CLI]" if config.get("backend") == "codex" else ""
    return f"{config['a']} + {config['b']} → {config['judge']}{suffix}"


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(_json(data), "utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def failed_candidates(row):
    """只补跑确实发起过、且技术失败的定位模型。合法拒答和评审失败不在此列。"""
    if not row.get("fusion_audit"):
        return {}
    failed = {}
    for role in ("a", "b"):
        candidate = json.loads(row.get("fusion_" + role) or "{}")
        reason = candidate.get("reasoning", "")
        if reason.startswith("技术失败"):
            failed[role] = reason.removeprefix("技术失败").lstrip(" ·") or "未返回结果"
    return failed


def carry_result(row, source, *, image_name=None, retranslated=False):
    """整行沿用旧结论及审核意见，旧批次消耗仍保存在原工作簿。"""
    audit = json.loads(row["fusion_audit"])
    if retranslated:
        audit["retranslated"] = True
    else:
        audit.pop("retranslated", None)
    audit.update(carried_from=source, calls=[])
    if image_name is not None:
        audit["source_image_name"] = row["image_name"]
    result = dict(row, fusion_audit=_json(audit), seconds=0, network_retries=0, format_retries=0,
                  image_name=image_name or row["image_name"],
                  translation_seconds=0, translation_input_tokens=0, translation_output_tokens=0,
                  **fusion_totals(None, None, []))
    for key in ("fusion_a", "fusion_b"):
        if row.get(key):
            result[key] = _json(dict(json.loads(row[key]), reused=True))
    return result


def read_candidates(previous, role, model, version, sources):
    """按原图摘要匹配，可复用大批次中的子集。只取定位模型的原始输出。"""
    path = Path(previous)
    rows = restore(path / "results.xlsx" if path.is_dir() else path)
    indexed = {}
    for row in rows:
        indexed.setdefault(image_identity(row["image_sha256"]), []).append(row)
    snapshot = {}
    for name, source in sources.items():
        data = source if isinstance(source, bytes) else source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        matches = indexed.get(image_identity(digest), [])
        if len(matches) > 1:
            matches = [r for r in matches if r["image_name"] == name]
        if len(matches) != 1:
            raise ValueError(f"候选 {role.upper()} 无法按图片摘要唯一匹配 {name}。")
        snapshot[name] = reuse_candidate(matches[0], role, model, version)
        snapshot[name]["image_sha256"] = digest
    return snapshot


def reuse_candidate(row, role, model, version):
    """复用前已按原图摘要匹配。只带入原始候选，不带人工修订、别名与校准分。"""
    name = row["image_name"]
    digest = row["image_sha256"]
    if row.get("fusion_audit"):
        row = json.loads(row.get("fusion_" + role) or "{}")
    if (not isinstance(row, dict) or row.get("model") != model or row.get("prompt_version") != version
            or str(row.get("reasoning", "")).startswith("技术失败")):
        raise ValueError(f"{name} 的历史候选 {role.upper()} 失败或模型、推理强度、提示词版本不符。")
    values = {k: row.get(k) for k in [*RUN, "format_retries"]}
    # 翻译只服务于展示与评估。复用时恢复定位器的原文，不向评审泄漏译名或别名。
    if version in LOCAL_NAME_VERSIONS:
        for key in FIELDS:
            original = row.get(key + "_original")
            if not isinstance(original, str) or not original.strip():
                raise ValueError(f"{name} 的历史候选 {role.upper()} 缺少地名原文，请重新定位。")
            values[key] = original
    if "raw_confidence" in row:
        values["confidence"] = row["raw_confidence"]
    try:
        verified = parse_result(_json(dict(
            country=values["country"], city=values["city"], confidence=values["confidence"],
            reasoning=values["reasoning"], district=values["geo_district"] or "未知",
            locality=values["geo_locality"] or "未知",
            evidence=json.loads(values["evidence_details"] or "[]"))))
    except (ValueError, TypeError):
        raise ValueError(f"{name} 的历史候选 {role.upper()} 记录不完整。") from None
    verified["warnings"] = "、".join(filter(None, (values["warnings"], verified["warnings"])))
    return dict(values, **verified, reused=True, image_sha256=digest)


def _failure(message):
    return dict(country="未知", city="未知", confidence=0.0, reasoning="技术失败 · " + message,
                evidence_details="[]", warnings="")


def _review(client, image, current, path, notify):
    a, b = current["a"], current["b"]
    for stage, title in (("visual", "视觉盲审"), ("decision", "融合裁决")):
        if stage in current:
            continue
        if stage == "visual":
            content, mapping = judge.visual_request(image, a, b, current.get("mapping"))
            current["mapping"] = mapping
        else:
            mapping = current["mapping"]
            content = judge.decision_request(image, a, b, mapping, current["visual"])
        failed = [c for c in current["calls"] if c["stage"] == stage and c.get("invalid")]
        while len(failed) < 2:
            notify(title + (" · 格式重试" if failed else ""))
            record = dict(stage=stage, input_tokens=None, output_tokens=None, pending=True)
            if failed:
                record["format_retry"] = True
                content = judge.retry_request(content, failed[-1])
            current["calls"].append(record)
            _write(path, current)
            text, usage = client.request(stage, content, MAX_OUTPUT)
            record.pop("pending")
            record.update(token_counts(usage), model=usage.get("model"))
            try:
                if stage == "visual":
                    current[stage] = judge.parse_visual(text, mapping)
                else:
                    current[stage] = judge.parse_decision(
                        text, mapping, a, b, visual=current["visual"],
                        verified_text=current["prompt_version"] == V6_VERSION)
            except ValueError as exc:
                error = exc if isinstance(exc, judge.ReviewError) else judge.ReviewError("invalid")
                record.update(invalid=True, validation_code=error.code, validation_error=str(error))
                if error.field:
                    record["validation_field"] = error.field
                failed.append(record)
            _write(path, current)
            if stage in current:
                break
        if stage not in current:
            message = title + "两次返回均未通过校验"
            if failed[-1].get("validation_code"):
                message += " · " + str(judge.saved_error(failed[-1]))
            return _failure(message), {"decision": "技术失败", "validation_stage": stage}

    result, audit = current["decision"]
    return dict(result), dict(audit)


def _candidates(pool, locators, current, data, output, path, prepared, notices):
    """每个工作线程只运行一个独立定位器，主线程负责保存和抛出异常。"""
    tasks = {pool.submit(run_once, locators[k], data, output=output, prepared=prepared,
                         image_notices=notices): k
             for k in ("a", "b") if k not in current}
    error = None
    for task in as_completed(tasks):
        if task.exception():
            error = task.exception()
        else:
            current[tasks[task]] = task.result()
            _write(path, current)
    if error:
        raise error


def _combine(client, image, current, path, notify):
    valid = [k for k in ("a", "b") if not current[k]["reasoning"].startswith("技术失败")]
    if not valid:
        return _failure("两个定位模型均失败"), {"decision": "技术失败"}
    if len(valid) == 1:
        key = valid[0]
        result = {field: current[key].get(field) for field in (
            "country", "city", "geo_district", "geo_locality", "confidence",
            "reasoning", "evidence_details", "warnings")}
        result["warnings"] = "另一路技术失败，仅保留单模型结果，需人工复核。" + (result.get("warnings") or "")
        return result, {"decision": "降级至 " + key.upper()}
    return _review(client, image, current, path, notify)


def _finish(current, result, audit, config, seconds):
    calls = current["calls"]
    a, b = current.get("a"), current.get("b")
    warnings = [result.get("warnings")]
    # 两份预测及被否决的证据仍在原始记录中。只按最终裁决尚未消解的风险送审。
    for role, candidate in (("A", a), ("B", b)):
        if candidate and candidate.get("warnings") and candidate["warnings"] not in (result.get("warnings") or ""):
            warnings.append(f"候选 {role} · {candidate['warnings']}")
    audit.update(observations=current.get("visual"), calls=calls, version=config["version"],
                 judge=config["judge"], backend=config["backend"], effort=config["effort"],
                 model_a=config["a"], model_b=config["b"])
    row = dict(result, image_name=current["name"], image_sha256=current["sha256"],
               model=model_label(config), prompt_version=current["prompt_version"],
               model_returned=calls[-1].get("model") if calls else None,
               warnings="、".join(filter(None, warnings)), timestamp=current["timestamp"],
               seconds=round(seconds, 3), retry_status="未执行", review_status="待审核",
               fusion_a=_json(a) if a else None, fusion_b=_json(b) if b else None,
               fusion_audit=_json(audit), **fusion_totals(a, b, calls))
    live = [r for r in (a, b) if r and not r.get("reused")]
    row["format_retries"] = sum(r.get("format_retries") or 0 for r in live) + sum(
        bool(c.get("format_retry")) for c in calls)
    row["network_retries"] = sum(r.get("network_retries") or 0 for r in live)
    return row


def fuse_batch(sources, output, *, plan, saved=(), progress=None, notify=None):
    # 旧批次只支持 API。续跑时不读取当前的默认通道。
    expected = {"backend": "api", **plan["fusion"]}
    config = fusion_settings(expected["backend"], recorded=expected)
    version = prompt_version(model_settings()[1])
    if config["version"] != expected.get("version"):
        raise ConfigurationError("融合评审提示词版本已变化，不能跨版本续跑。已保存的结果仍可查看。"
                                 "请切回原评审版本后续跑，或新建批次。")
    if (version != plan["prompt_version"] or model_label(config) != plan["model"]
            or any(v != expected.get(k) for k, v in config.items())):
        raise ConfigurationError("定位模型、评审模型、提示词或推理强度已改变，请恢复配置后续跑。")
    translation = check_translation(plan)
    notify = notify or (lambda *args: None)
    output = Path(output)
    borrowed = {}
    if plan.get("reuse_sha256"):
        snapshot = (output.parent / "candidates.json").read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != plan["reuse_sha256"]:
            raise ValueError("复用候选记录已变更，请核对批次文件。")
        borrowed = json.loads(snapshot)
        for records in borrowed.values():
            for candidate in records.values():
                drop_legacy_fields(candidate)
    repair = plan.get("repair")
    rows = list(saved)
    done = {row["image_name"] for row in rows}
    pending = sources.keys() - done
    # 补跑时，同一批中可能有的图片只缺 A，另一些只缺 B。复用记录缺失时禁止意外重发。
    if repair:
        for name in pending:
            missing = [k for k in ("a", "b") if name not in borrowed.get(k, {})]
            # 评审补跑必须同时复用 A、B，禁止在候选缺失时重新调用定位模型。
            if missing != repair["targets"].get(name) or (not missing) != bool(repair.get("review_only")):
                raise ValueError("补跑范围与已保存的候选不符，请检查批次文件。")
    client = judge.Judge(config["judge"], config["effort"], backend=config["backend"])
    locators = {k: Locator(model=config[k], recorded_model=expected[k])
                for k in ("a", "b") if pending - borrowed.get(k, {}).keys()}
    if any(loc.version != version for loc in locators.values()):
        raise ConfigurationError("定位提示词已经改变，请新建批次。")
    order = {name: i for i, name in enumerate(sources)}
    stages = output.parent / "stages"
    stages.mkdir(exist_ok=True, mode=0o700)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (name, source) in enumerate(sources.items()):
            if name in done:
                continue
            start = time.monotonic()
            notify("读取图片", name)
            data = source if isinstance(source, bytes) else source.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != plan["images"][name]["sha256"]:
                raise ValueError(f"{name} 已改变，停止融合。")
            path = stages / f"{i:05}.json"
            identity = dict(name=name, sha256=digest, prompt_version=version,
                            judge_version=config["version"], model=plan["model"], effort=config["effort"],
                            backend=config["backend"])
            if path.exists():
                current = json.loads(path.read_text("utf-8"), object_hook=drop_legacy_fields)
                current.setdefault("backend", "api")
                if any(current.get(k) != v for k, v in identity.items()):
                    raise ValueError("阶段记录与本批配置不符。")
                if repair and any(name in group and current.get(k) != group[name]
                                  for k, group in borrowed.items()):
                    raise ValueError("补跑断点与原来成功的候选不符，已停止，避免重复请求。")
            else:
                current = dict(identity, timestamp=now(), calls=[])
                for key, records in borrowed.items():
                    if repair and name not in records:
                        continue
                    if records[name]["image_sha256"] != digest:
                        raise ValueError(f"历史预测与 {name} 不匹配。")
                    current[key] = records[name]
            notices = []
            try:
                image = load_image(data, notices)
            except ValueError as exc:
                result, audit = _failure(str(exc)), {"decision": "技术失败"}
            else:
                prepared = prepare_image(image)
                notify("图像预处理完成", prepared)
                if not all(k in current for k in ("a", "b")):
                    missing = "、".join(k.upper() for k in ("a", "b") if k not in current)
                    notify("双模型定位 · 补跑 " + missing if repair else "双模型定位 · 独立分析全图")
                    _candidates(pool, locators, current, data, output, path, prepared, notices)
                else:
                    notify("双模型定位 · 复用已保存的预测")
                result, audit = _combine(client, image, current, path, notify)
            if repair:
                audit.update(repair_from=repair["source"], repair_roles=repair["targets"][name] or ["judge"])
            row = _finish(current, result, audit, config, time.monotonic() - start)
            row = finalize_prediction(row, plan.get("calibration"), notify, translation=translation)
            rows.append(row)
            if repair or plan.get("result_reuse"):
                rows.sort(key=lambda item: order[item["image_name"]])
            notify("正在保存结果", row)
            save_results(rows, output)
            notify("已保存", row)
            if progress and progress(len(rows), name) is False:
                break
    return rows
