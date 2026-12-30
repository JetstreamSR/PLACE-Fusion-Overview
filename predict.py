"""从目录批量定位图片。命令行和审核界面共用同一套预测及存档逻辑。"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Font, PatternFill

from workbench.location import translate
from workbench.evaluation.calibration import apply as apply_calibration, batch_metadata, load_profile
from workbench.location.images import enhance, list_images, load_image, prepare_image
from workbench.evaluation.risk import screen
from workbench.common.token_usage import add_translation_tokens, fusion_totals, gpt_label, token_report
from workbench.location.vlm import (
    BASELINE, KIMI_HIGH, LOCAL_NAME_VERSIONS, ConfigurationError, Locator, model_option, prompt_version,
    single_models
)

STANDARD = ["image_name", "country", "city", "confidence", "reasoning"]
# 两轮采用相同字段。原始输出供自动评估，人工意见永远单独存放。
RUN = STANDARD[1:] + [
    "geo_district", "geo_locality", "evidence_details", "warnings", "model",
    "model_returned", "prompt_version", "timestamp", "seconds", "network_retries",
    "input_tokens", "output_tokens", "token_details",
]
LEGACY_DETAILS = (
    ["image_name"] + RUN + ["image_sha256", "enhancement", "retry_trigger", "retry_status"]
    + ["retry_" + key for key in RUN]
    + ["retry_failures", "evidence_review", "retry_evidence_review", "review_status",
       "review_country", "review_city", "review_comment", "review_time"]
)
RETRY_DETAILS = LEGACY_DETAILS + ["format_retries", "retry_format_retries"]
# 旧版双表的列顺序用于校验历史记录。盲审与人工意见始终分开。
DETAILS = RETRY_DETAILS + ["blind_level", "blind_country", "blind_city", "blind_time"]
LEGACY_FUSION_DETAILS = DETAILS + [
    "fusion_a", "fusion_b", "fusion_audit",
    "fusion_a_input_tokens", "fusion_a_output_tokens", "fusion_b_input_tokens", "fusion_b_output_tokens",
    "judge_input_tokens", "judge_output_tokens",
]
FUSION_DETAILS = LEGACY_FUSION_DETAILS + ["risk_title", "risk_reason"]
CALIBRATION_COLUMNS = ["raw_confidence", "calibration"]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


NAMES = ["country_original", "city_original", "country_aliases", "city_aliases",
         "geo_district", "geo_locality", "geo_district_original", "geo_locality_original"]
TRANSLATION_ROUTE = ["translation_backend", "translation_effort"]
TRANSLATION = ["translation_status", "translation_warning", "translation_model", "translation_version", *TRANSLATION_ROUTE,
               "translation_seconds", "translation_input_tokens", "translation_output_tokens"]
REVIEW_FLAGS = ["risk_over_refusal", "risk_large_box"]


def _columns(fusion, calibrated):
    # 重用旧版的存档字段，前五列按标准格式排序。细粒度名称只出现一次。
    base = FUSION_DETAILS if fusion else DETAILS
    columns = STANDARD + NAMES + ["review_status"] + REVIEW_FLAGS + TRANSLATION + base
    columns += ["retry_" + key for key in NAMES + TRANSLATION]
    if calibrated:
        columns += CALIBRATION_COLUMNS
    return list(dict.fromkeys(columns))


def workbook_bytes(rows, *, standard_only=False):
    """默认一张可恢复的工作表。五列副本只用于提交和计分。"""
    book = Workbook()
    sheet = book.active
    sheet.title = "定位结果"
    fusion = any(row.get("fusion_audit") for row in rows)
    calibrated = any("calibration" in row or "raw_confidence" in row for row in rows)
    columns = STANDARD if standard_only else _columns(fusion, calibrated)
    sheet.append(columns)
    for i, row in enumerate(rows, 2):
        if not standard_only:
            row = {**row, **screen(row).columns()}
        for j, key in enumerate(columns, 1):
            value = row.get(key)
            cell = sheet.cell(i, j)
            if isinstance(value, str):
                if len(value) > 32767:
                    raise ValueError(f"记录 {key} 超出 Excel 单元格上限，无法写入工作簿。")
                # 强制纯文本，照片名称或原文以等号开头也不会成为公式。
                cell.value = ILLEGAL_CHARACTERS_RE.sub("", value)
                cell.data_type = "s"
            else:
                cell.value = value
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="12564F")
        dim = sheet.column_dimensions[cell.column_letter]
        wide = cell.value.endswith(("reasoning", "details", "comment", "risk_reason", "warning"))
        dim.width = 55 if wide else max(18, len(cell.value) + 4)
        if cell.column > 11:
            dim.outlineLevel = 1
            dim.hidden = True
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    data = BytesIO()
    book.save(data)
    return data.getvalue()


def save_results(rows, path):
    """先写临时文件，成功后再替换，避免写到一半损坏已有记录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = workbook_bytes(rows)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def drop_legacy_fields(record):
    """仅在读取旧记录时移除已停用的字段，不触碰历史原件。"""
    for key in ("cost", "retry_cost", "judge_cost_usd", "rates", "budget_usd", "micro_usd", "estimated_only"):
        record.pop(key, None)
    return record


def _upgrade_row(row):
    drop_legacy_fields(row)
    for key in ("fusion_a", "fusion_b", "fusion_audit", "retry_failures"):
        if row.get(key):
            data = json.loads(row[key], object_hook=drop_legacy_fields)
            row[key] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    # 旧版配置提示与定位证据无关，避免它们继续触发人工复核。
    if row.get("warnings"):
        row["warnings"] = "、".join(w for w in row["warnings"].split("、")
                                     if not w.startswith(("未配置匹配的评审单价", "部分评审用量未返回", "部分 GPT 用量未返回")))


def _check_fusion_row(row, legacy):
    """逐模型数值列应与原始预测、评审请求一致。旧版直接从原记录补齐。"""
    try:
        audit = json.loads(row["fusion_audit"])
        if not isinstance(audit["decision"], str):
            raise ValueError
        candidates = {}
        for key in ("fusion_a", "fusion_b"):
            if not row[key] and audit["decision"] == "技术失败":
                continue  # 图片解码失败时没有候选。
            candidate = candidates[key] = json.loads(row[key])
            if (not all(isinstance(candidate[field], str) for field in ("country", "city", "reasoning", "model"))
                    or not 0 <= candidate["confidence"] <= 1):
                raise ValueError
            for item in json.loads(candidate["evidence_details"]):
                if not isinstance(item["id"], int) or not isinstance(item["description"], str):
                    raise ValueError
        for review in audit.get("reviews", []):
            if not all(k in review for k in ("source", "id", "ref", "verdict", "reason")):
                raise ValueError
        for item in (audit.get("observations") or {}).get("observations", []):
            if not isinstance(item["ref"], str) or not isinstance(item["observation"], str):
                raise ValueError
        totals = fusion_totals(candidates.get("fusion_a"), candidates.get("fusion_b"), audit["calls"])
        add_translation_tokens(totals, row)
        if legacy:
            row.update(totals)
        elif any(row[key] != value for key, value in totals.items()):
            raise ValueError
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError):
        raise ValueError(f"{row['image_name']} 的融合记录或 Token 用量异常，请核对原工作簿。") from None


def _read_sheets(book):
    if "定位结果" in book.sheetnames:
        details = list(book["定位结果"].values)
        header = list(details[0]) if details else []
        if header == STANDARD:
            raise ValueError("五列结果可用于评估。恢复审核请选含原名和证据的完整工作簿。")
        columns = _columns("fusion_audit" in header, "calibration" in header)
        # 旧版单表使用百炼翻译，没有 GPT 通道和推理强度两列。
        previous = [key for key in columns if key.removeprefix("retry_") not in TRANSLATION_ROUTE]
        if header not in (columns, previous):
            raise ValueError("「定位结果」表头不匹配，请使用本程序导出的完整工作簿。")
        return details, None, False

    if not {"标准结果", "完整记录"}.issubset(book.sheetnames):
        raise ValueError("请载入完整的「定位结果」工作簿或旧版双表工作簿。")
    standard, details = list(book["标准结果"].values), list(book["完整记录"].values)
    if not standard or list(standard[0]) != STANDARD:
        raise ValueError("「标准结果」表头不匹配，请检查原始五列及顺序。")
    header = list(details[0]) if details else []
    legacy = "cost" in header
    if legacy:
        old_names = {"cost": "token_details", "retry_cost": "retry_token_details"}
        header = [old_names.get(name, name) for name in header]
        if header == DETAILS + ["fusion_a", "fusion_b", "fusion_audit", "judge_input_tokens",
                                "judge_output_tokens", "judge_cost_usd"]:
            header = LEGACY_FUSION_DETAILS
    if header not in (LEGACY_DETAILS, RETRY_DETAILS, DETAILS, LEGACY_FUSION_DETAILS, FUSION_DETAILS,
                      DETAILS + CALIBRATION_COLUMNS, FUSION_DETAILS + CALIBRATION_COLUMNS):
        raise ValueError(f"「完整记录」表头不匹配（读到 {len(header)} 列）。"
                         "若刚更新过程序，请重启工作台后再打开原工作簿。")
    if len(standard) != len(details):
        raise ValueError("工作簿缺行或图片名重复。")
    return details, {line[0]: line for line in standard[1:]}, legacy


def restore(source):
    """新表按行恢复。读旧双表时仍核对两份原始预测。"""
    book = load_workbook(source, read_only=True, data_only=True)
    try:
        details, original, legacy = _read_sheets(book)
        rows = [dict(zip(details[0], values)) for values in details[1:]]
        names = {row["image_name"] for row in rows}
        if not rows or len(names) != len(rows) or not all(names):
            raise ValueError("工作簿缺行或图片名重复。")
        for row in rows:
            if original is not None and original.get(row["image_name"]) != tuple(row[k] for k in STANDARD):
                raise ValueError("两张表的原始预测不一致，请检查文件。")
            if legacy:
                _upgrade_row(row)
            if "fusion_audit" in row:
                _check_fusion_row(row, legacy)
        if "calibration" in rows[0] and not all(batch_metadata(rows)):
            raise ValueError("完整记录缺少校准信息。")
        return rows
    finally:
        book.close()


def _translation_needs_review(row):
    """存档把各路翻译提示合在一列。仅候选或细分地点的译名问题保留展示。"""
    detail_only = False
    for warning in (row.get("translation_warning") or "").split("。"):
        if not warning or warning.startswith(("候选 A的", "候选 B的")):
            continue
        if warning.startswith(("预测的区县", "预测的乡镇或街道", "预测的具体地点")) and not re.search("国家|城市", warning):
            detail_only = True
            continue
        return True
    return not detail_only and row.get("translation_status") in ("失败", "部分失败")


def review_reasons(row):
    """按首轮输出分流，不需要标准答案。"""
    if row["reasoning"].startswith("技术失败"):
        return ["技术失败"]
    reasons = []
    if row["city"] == "未知":
        reasons.append("国家未知" if row["country"] == "未知" else "城市未知")
    elif row["confidence"] < 0.7:
        reasons.append("置信度低于 0.70")
    # 旧工作簿将候选分歧也写作警告。分歧单独展示，只有裁决仍有疑点才按风险送审。
    if any(w and w != "候选地点或层级不一致" for w in (row.get("warnings") or "").split("、")):
        reasons.append("输出或图片警告")
    if _translation_needs_review(row):
        reasons.append("地名翻译不完整")
    risk = screen(row)
    if risk.title:
        reasons.append(risk.title)
    if risk.over_refusal:
        reasons.append("疑似过度拒答")
    if risk.large_box:
        reasons.append("证据框过大")
    items = json.loads(row.get("evidence_details") or "[]")
    if row["country"] != "未知" and row.get("prompt_version") != prompt_version(BASELINE):
        if risk.check or not items:
            reasons.append("证据或框缺失")
    text = " ".join([row["reasoning"]] + [item["description"] for item in items])
    if re.search(r"\d{2}[- ]?[A-Z]\d?[- ]?\d{3}[.]?\d{2}", text, re.I):
        reasons.append("疑似完整车牌")
    return reasons


def route_review(row):
    if not row.get("review_time") and row.get("review_status") in (None, "待审核", "自动完成"):
        row["review_status"] = "待审核" if review_reasons(row) else "自动完成"


def translation_config(version, backend=None, *, match_version=None):
    if version not in LOCAL_NAME_VERSIONS:
        return None
    return translate.config(version, backend, match_version=match_version)


def translation_label(config):
    model = config["translation_model"]
    backend = config.get("translation_backend")
    method = gpt_label(model, config.get("translation_effort"), backend) if backend else f"{model} · 百炼"
    return f"地名翻译 · {method}，仅发送地名文本。"


def recorded_translation(row):
    """从工作簿恢复当时的配置。旧工作簿没有 GPT 通道，不按当前偏好补填。"""
    if not row.get("translation_model") and not row.get("translation_version"):
        return None
    keys = ["translation_model", "translation_version"]
    if row.get("translation_backend") or row.get("translation_effort"):
        keys.extend(TRANSLATION_ROUTE)
    return {key: row.get(key) for key in keys}


def check_translation(plan):
    version, saved = plan["prompt_version"], plan.get("translation")
    if version in LOCAL_NAME_VERSIONS and saved and "translation_backend" not in saved:
        # 仅续跑和增强能使用旧版百炼配置。不能把历史结果中的模型名直接用于请求。
        current = translate.legacy_config(version, model_option("GEO_TRANSLATE_MODEL") or "qwen-plus")
    else:
        backend = (plan.get("fusion") or {}).get("backend") or (saved or {}).get("translation_backend")
        current = translation_config(version, backend, match_version=(saved or {}).get("translation_version"))
        if current and saved and current != saved:
            # 旧版 GPT 翻译与 C 同强度，仍按本机模型及旧版摘要核对，不能篡改历史配置。
            current = translate.config(version, backend, previous=True)
    if current != saved or (current and not current["translation_model"]):
        raise ConfigurationError("翻译通道、模型、推理强度或提示词不匹配，请恢复本批配置，或新建批次。")
    return current


def _translate_prediction(row, notify=None, translation=None):
    version = row["prompt_version"]
    if version in LOCAL_NAME_VERSIONS:
        translate.translate_rows([row], notify=notify, version=version, config=translation)
        add_translation_tokens(row, row)
        row["seconds"] = round(row["seconds"] + row["translation_seconds"], 3)


def finalize_prediction(row, profile=None, notify=None, *, translation=None):
    """候选与评审全部结束后才翻译地名，分流与导出使用同一份结果。"""
    _translate_prediction(row, notify, translation)
    row.update(screen(row).columns())
    if profile is not None:
        row = apply_calibration([row], profile)[0]
    route_review(row)
    return row


def save_diagnostic(output, source, result, phase, attempt, text, error):
    """格式失败保留可见回复。接口异常只存固定分类，绝不写入服务器原文。"""
    folder = Path(output).parent / "diagnostics"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    record = dict(timestamp=now(), image_sha256=digest, phase=phase, attempt=attempt,
                  model=result["model"], prompt_version=result["prompt_version"])
    if text is None:
        # 使用本地配置的模型名和提示词摘要，不采信服务器返回的标识。
        model = result["model"]
        if model != KIMI_HIGH and ("sk-" in model.lower() or not re.fullmatch(
                r"(?:qwen|kimi)[a-z0-9_.-]{0,60}", model, re.ASCII | re.I)):
            record["model"] = "其他模型-" + hashlib.sha256(model.encode(errors="replace")).hexdigest()[:12]
        record.update(status_code=error["status_code"], category=error["category"], error=error["error"])
    else:
        record.update(error=error, raw_response=text)
    prefix = f"{datetime.now():%Y%m%d-%H%M%S}_{digest[:12]}_{phase}_{attempt}_"
    with NamedTemporaryFile(dir=folder, prefix=prefix, suffix=".json", mode="w", encoding="utf-8",
                            errors="backslashreplace", delete=False) as file:
        json.dump(record, file, ensure_ascii=False, indent=2)


def run_once(locator, source, settings=None, notify=None, *, output="results.xlsx",
             prepared=None, image_notices=()):
    """单模型从原图处理。融合时两路共享同一次预处理的无标记全图。"""
    start = time.monotonic()
    result = dict(timestamp=now(), model=locator.model, prompt_version=locator.version,
                  input_tokens=0, output_tokens=0, token_details="[]")
    notices = list(image_notices)

    def on_invalid(attempt, text, error):
        try:
            phase = "增强" if settings else "首轮"
            save_diagnostic(output, source, result, phase, attempt, text, error)
        except OSError:
            notices.append(f"第 {attempt} 次失败响应未能写入本地诊断目录")

    try:
        if prepared is None or settings:
            if notify:
                notify("正在解码与清除元数据")
            image = load_image(source, notices)
            if settings:
                image = enhance(image, settings)
            prepared = prepare_image(image)
        if notify:
            notify("图像预处理完成", prepared)
        result.update(locator.locate(prepared, result, notify=notify, on_invalid=on_invalid))
    except ValueError as exc:
        # 损坏图片、输出异常或临时故障保留一行，避免漏掉难例。
        result.update(country="未知", city="未知", confidence=0.0,
                      reasoning=f"技术失败 · {exc}", evidence_details="[]")
    if notices:
        if result.get("warnings"):
            notices.append(result["warnings"])
        result["warnings"] = "、".join(notices)
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def predict_batch(sources, output, baseline=False, progress=None, notify=None, *, saved=(), plan=None):
    """接着已落盘的行写入。工作台传入本轮清单，命令行仍可独立使用。"""
    rows = list(saved)
    done = {row["image_name"] for row in rows}
    if done == sources.keys():
        return rows
    # 旧任务沿用原来的默认模型一致性检查。新任务显式选型后也要确认它仍在本机配置中。
    selected = plan["model"] if plan and plan.get("selected_model") else None
    if selected is not None and selected not in single_models(selected):
        raise ConfigurationError("所选定位模型已移出配置，请恢复本轮配置后续跑。")
    locator = Locator(baseline, model=selected, recorded_model=plan["model"] if plan else None)
    if plan and (locator.model != plan["model"] or locator.version != plan["prompt_version"]):
        raise ConfigurationError("模型或提示词已改变，请恢复本轮配置后续跑，或新建批次。")
    translation = check_translation(plan) if plan else translation_config(locator.version)
    for name, source in sources.items():
        if name in done:
            continue
        if notify:
            notify("读取图片", name)
        try:
            data = source if isinstance(source, bytes) else source.read_bytes()
        except OSError:
            if plan:
                raise ValueError(f"无法读取原图 {name}，请恢复文件后继续。") from None
            data = b""  # 不可读的文件也要计入技术失败
        digest = hashlib.sha256(data).hexdigest()
        if plan and digest != plan["images"][name]["sha256"]:
            raise ValueError(f"原图内容已改变，请恢复 {name} 后继续。")
        result = run_once(locator, data, notify=notify, output=output)
        row = dict(image_name=name, image_sha256=digest, retry_status="未执行", **result)
        rows.append(finalize_prediction(row, (plan or {}).get("calibration"), notify, translation=translation))
        if notify:
            notify("正在保存结果", rows[-1])
        save_results(rows, output)  # 每张图落盘，后续遇到认证失败或中断仍能查看前面的结果
        if notify:
            notify("已保存", rows[-1])
        if progress and progress(len(rows), name) is False:
            break
    return rows


def retry(row, data, settings, trigger, *, output="results.xlsx"):
    """一次人工增强识别。失败允许再试，成功后禁止覆盖。"""
    if row.get("fusion_audit"):
        raise ValueError("融合结果不支持单模型增强识别。")
    if row["retry_status"] == "成功":
        raise ValueError("已保存增强结果，不能重复覆盖。")
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError("图片内容与首轮不一致。")
    if not trigger.strip() or all(value == 1 for value in settings.values()):
        raise ValueError("请说明原因并调整图像参数。")
    locator = Locator(baseline=row["prompt_version"] == prompt_version(BASELINE),
                      recorded_version=row["prompt_version"],
                      recorded_model=row["model"],
                      model=row["model"] if row["model"] in single_models(row["model"]) else None)
    if locator.model != row["model"] or locator.version != row["prompt_version"]:
        raise ValueError("模型或提示词与首轮不一致，已取消二次请求。")
    translation = None
    if locator.version in LOCAL_NAME_VERSIONS:
        translation = check_translation(dict(prompt_version=locator.version, translation=recorded_translation(row)))
    try:
        result = run_once(locator, data, settings, output=output)
        _translate_prediction(result, translation=translation)
    except ConfigurationError as exc:
        result = dict(reasoning=f"技术失败 · {exc}", timestamp=now(),
                      model=locator.model, prompt_version=locator.version)
    row["enhancement"] = json.dumps(settings)
    row["retry_trigger"] = trigger
    for key in dict.fromkeys(RUN + ["format_retries"] + NAMES + TRANSLATION):
        row["retry_" + key] = result.get(key)
    if result["reasoning"].startswith("技术失败"):
        row["retry_status"] = "失败"
        failures = json.loads(row.get("retry_failures") or "[]")
        failures.append(dict(settings=settings, trigger=trigger, **result))
        row["retry_failures"] = json.dumps(failures, ensure_ascii=False)
    else:
        row["retry_status"] = "成功"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Locate images using cloud models. Pass --fusion to use both candidates and a reviewer.",
        allow_abbrev=False,
        epilog="Example  python predict.py --fusion --input_dir ./photos --output results.xlsx",
    )
    # 在 PyCharm 直接运行时读取 data/images，命令行可指定其他目录。
    samples = Path(__file__).resolve().parent / "data" / "images"
    parser.add_argument("--input_dir", type=Path, default=samples,
                        help="Read images directly inside this directory (default data/images).")
    parser.add_argument("--output", type=Path, default=Path("results.xlsx"),
                        help="Write an XLSX workbook (default results.xlsx).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="Use the short baseline prompt.")
    mode.add_argument("--fusion", action="store_true", help="Run two independent predictions and have GPT review the evidence.")
    parser.add_argument("--gpt-backend", choices=("api", "codex"), default="api",
                        help="Use the OpenAI API (default) or explicitly select Codex CLI. Repeat this option when resuming.")
    parser.add_argument("--reuse_a", type=Path, help="Reuse candidate A from a workbook or run directory.")
    parser.add_argument("--reuse_b", type=Path, help="Reuse candidate B from a workbook or run directory.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume fusion with the same input and output. Omit --reuse_a, --reuse_b and --calibration.")
    parser.add_argument("--calibration", type=Path, help="Use a fitted JSON calibration profile for a new run.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacement of the output file.")
    args = parser.parse_args()
    if not args.fusion and (args.reuse_a or args.reuse_b or args.resume):
        parser.error("--resume and --reuse_a/--reuse_b require --fusion.")
    if args.resume and args.calibration:
        parser.error("Resume uses the saved calibration profile. Omit --calibration.")
    try:
        skipped = []
        files = list_images(args.input_dir, skipped)
        print(f"Found {len(files)+len(skipped)} images, processing {len(files)}, unsupported {len(skipped)}.")
        for name in skipped:
            print(f"Skipped · {name}")
        if not files:
            raise ValueError("No supported files. Set --input_dir to the directory containing the images.")
        if args.output.suffix.lower() != ".xlsx":
            raise ValueError("Only .xlsx is supported. Use --output results.xlsx.")
        if args.output.exists() and not args.overwrite:
            raise ValueError("Output exists. Choose another file or explicitly pass --overwrite.")
        sources = {p.name: p for p in files}
        profile = load_profile(args.calibration.read_bytes()) if args.calibration else None
        if args.fusion:
            from workbench.common.run_history import fusion_cli
            rows = fusion_cli(sources, args.output, args, calibration=profile)
        else:
            from workbench.common.run_history import prediction_plan
            from workbench.location.vlm import model_settings
            model, prompt = model_settings(args.baseline)
            plan = prediction_plan(sources, model, prompt_version(prompt), calibration=profile,
                                   gpt_backend=args.gpt_backend)
            if config := plan.get("translation"):
                print(translation_label(config), flush=True)
            rows = predict_batch(sources, args.output, args.baseline,
                                 lambda i, name: print(f"[{i}/{len(files)}] {name}", flush=True), plan=plan)
        failed = sum(row["reasoning"].startswith("技术失败") for row in rows)
        for row in rows:
            for key in ("warnings", "translation_warning"):
                if row.get(key):
                    print(f"{row['image_name']} · {row[key]}")
        print(f"Saved {args.output}. Succeeded {len(rows)-failed}, failed {failed}.")
        print(token_report(rows))
        if failed == len(rows):
            raise SystemExit("All predictions failed. Check the reasoning column.")
    except (ConfigurationError, ValueError, OSError, BadZipFile, KeyError, IndexError) as exc:
        parser.error(str(exc))
