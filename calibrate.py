"""Fit or apply a calibration profile. Fitting is local unless you pass --smart-match. Applying is always offline."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from workbench.evaluation.calibration import apply, example, fit, load_profile
from evaluate import add_match_options, match_summary, read_tables, request_matches
from workbench.evaluation.place_text import match_location
from predict import recorded_translation, restore, route_review, save_results


def original_rows(rows, source="final"):
    """融合表中两路独立预测可用于相应单模型的校准，始终取自动预测。"""
    if source == "final":
        return rows
    candidates = []
    for row in rows:
        if not row.get("fusion_audit"):
            raise ValueError("只有融合工作簿可以提取独立定位结果。")
        audit = json.loads(row["fusion_audit"])
        candidate = json.loads(row.get("fusion_" + source) or "{}")
        if not candidate:  # 解码失败没有候选，仍保留该图片，避免遗漏或用作独立验证。
            candidate = dict(model=audit["model_" + source], prompt_version=row["prompt_version"],
                             country="未知", city="未知", confidence=0., reasoning="技术失败 · 无候选")
        if candidate.get("reused"):
            candidate.update(input_tokens=0, output_tokens=0, token_details="[]")
        if translation := recorded_translation(row):
            # 提取单路副本时保留译名配置，不把融合整图的共享请求算作该模型的独立开销。
            candidate.update(translation, translation_input_tokens=0, translation_output_tokens=0, translation_seconds=0)
        candidates.append(dict(candidate, image_name=row["image_name"], image_sha256=row["image_sha256"],
                               retry_status="未执行", review_status="待审核"))
    return candidates


def profile_bytes(profile):
    return json.dumps(profile, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def calibrated_copy(rows, profile):
    calibrated = apply(rows, profile)
    for row in calibrated:
        route_review(row)
    return calibrated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    train = commands.add_parser("fit", help="Fit a profile using labeled images.", allow_abbrev=False)
    train.add_argument("--ground_truth", type=Path, required=True, help="Reference labels (CSV or XLSX).")
    add_match_options(train)
    use = commands.add_parser("apply", help="Write a calibrated workbook without reference labels.")
    use.add_argument("--calibration", type=Path, required=True, help="Calibration profile (JSON).")
    for command in (train, use):
        command.add_argument("--source", choices=("final", "a", "b"), default="final", help="Use final results or one of the two independent candidates.")
        command.add_argument("--predictions", type=Path, nargs="+", required=True, help="One or more full workbooks with the same configuration.")
        command.add_argument("--output", type=Path, required=True, help="Path for a new output file.")
    args = parser.parse_args()
    try:
        suffix = ".json" if args.mode == "fit" else ".xlsx"
        if args.output.suffix.lower() != suffix or args.output.exists():
            raise ValueError(f"请使用未占用的 {suffix} 文件名，原文件会保留。")
        rows = [r for path in args.predictions for r in restore(path)]
        if len({r["image_name"] for r in rows}) != len(rows):
            raise ValueError("工作簿间图片名重复，请检查输入批次。")
        rows = original_rows(rows, args.source)
        if args.mode == "fit":
            answers, _ = read_tables(args.ground_truth, prediction=False)
            # 先完成配置、图片摘要和答案检查，再允许提交地名。
            profile = fit(rows, answers)
            if args.smart_match:
                pairs = {}
                for row in rows:
                    answer = answers[row["image_name"]]
                    if example(row, answer) and (pair := match_location(row, answer).pair):
                        pairs[pair] = None
                smart = request_matches(list(pairs), args.gpt_backend)
                if smart:
                    profile = fit(rows, answers, smart=smart)
                print(match_summary(smart))
            for name, group in profile["groups"].items():
                status = group["reason"] if group["offset"] is None else f"截距 {group['offset']:+.4f}"
                print(f"{name} · {group['n']} 条有效预测，命中 {group['hits']} 条 · {status}")
            data = profile_bytes(profile)
            load_profile(data)  # 两组都不可用时不生成误导性的参数文件。
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as file:
                file.write(data)
        else:
            applied = calibrated_copy(rows, load_profile(args.calibration.read_bytes()))
            save_results(applied, args.output)
            count = sum(json.loads(r["calibration"])["status"] == "已校准" for r in applied)
            print(f"共 {len(rows)} 张，已校准 {count} 张，其余保留原分。")
        print(f"已保存 {args.output}")
    except (ValueError, OSError, BadZipFile, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
