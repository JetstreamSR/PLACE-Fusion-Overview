"""校准的输入检查、单模型、融合、续跑及导出。仅使用本地假响应。"""

import hashlib
import json
import os
import runpy
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook
from PIL import Image

from calibrate import original_rows
from workbench.evaluation.calibration import FIT_STATUS, cross_fit, fit, read_metadata
from workbench.location.fusion import fusion_settings, model_label, read_candidates
from predict import STANDARD, restore, translation_config, workbook_bytes
from workbench.common.run_history import (
    continue_run, create_repair_run, create_run, file_hash, preview_result_reuse, read_run
)
from tests import mock_translation
from workbench.location.vlm import model_settings, parse_result, prompt_version


class CalibrationPipelineTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        self.enterContext(patch.dict(os.environ, VLM_MODEL="model-a", VLM_MODEL_A="model-a",
            VLM_MODEL_B="model-b", GPT_BACKEND="api", JUDGE_MODEL="judge", JUDGE_REASONING_EFFORT="medium",
            OPENAI_API_KEY="test-key", DASHSCOPE_API_KEY="test-key", GEO_TRACE="0"))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mock_translation(self, self.root)
        self.image = self.root / "example.png"
        Image.new("RGB", (32, 32), "gray").save(self.image)
        self.sources = {self.image.name: self.image}
        self.response = parse_result(json.dumps(dict(country="法国", city="里昂", confidence=.9,
            reasoning="路牌", evidence=[dict(description="文字", bbox=[1, 1, 888, 888])])))
        self.invoke = self.enterContext(patch("workbench.location.vlm.Locator.locate", return_value=self.response))
        self.judge = self.enterContext(patch("workbench.location.fusion._review", return_value=(self.response, {"decision": "融合"})))

    def profile(self, fusion=False):
        config = fusion_settings()
        model, prompt = model_settings()
        rows = [dict(self.response, image_name=str(i), image_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
                     model=model_label(config) if fusion else model, prompt_version=prompt_version(prompt),
                     fusion_audit=json.dumps(dict(config, decision="融合")) if fusion else None,
                     **translation_config(prompt_version(prompt)))
                for i in range(10)]
        answers = {str(i): dict(country="法国", city="里昂" if i < 6 else "巴黎") for i in range(10)}
        return fit(rows, answers)

    def test_cross_fit_round_trip_for_fusion_and_each_original_candidate(self):
        # 用已有假响应生成一次完整记录，之后的离线校准、导出和恢复不应再发出请求。
        folder = create_run(self.root, self.sources, fusion=True)
        template, = continue_run(folder)
        self.invoke.reset_mock()
        self.judge.reset_mock()
        sources = {f"{i}.png": str(i).encode() for i in range(20)}
        rows = [dict(template, image_name=n, image_sha256=hashlib.sha256(b).hexdigest())
                for n, b in sources.items()]
        ranked = sorted(rows, key=lambda r: r["image_sha256"])
        answers = {r["image_name"]: dict(country="法国", city="巴黎" if i % 10 < 3 else "里昂")
                   for i, r in enumerate(ranked)}
        for source in ("final", "a", "b"):
            result = cross_fit(original_rows(rows, source), answers)
            restored = restore(BytesIO(workbook_bytes(result)))
            self.assertEqual(len(restored), 20)
            for row in restored:
                self.assertAlmostEqual(row["confidence"], .7)
                self.assertAlmostEqual(row["raw_confidence"], .9)
            if source == "final":
                imported = create_run(self.root, sources, rows=restored)
                self.assertEqual(read_run(imported).rows, restored)
                self.assertEqual(restored[0]["fusion_a"], template["fusion_a"])
        self.invoke.assert_not_called()
        self.judge.assert_not_called()

    def test_full_reuse_preserves_calibrated_score_without_rescoring(self):
        profile = self.profile(fusion=True)
        folder = create_run(self.root, self.sources, fusion=True, calibration=profile)
        continue_run(folder)
        run = read_run(folder)
        self.assertEqual(preview_result_reuse(self.sources, run).mismatched, (self.image.name,))
        preview = preview_result_reuse(self.sources, run, calibration=profile)
        copy = create_run(self.root, self.sources, fusion=True, calibration=profile, reuse_results=preview)
        row, = continue_run(copy)
        for key in ("confidence", "raw_confidence", "calibration"):
            self.assertEqual(row[key], run.rows[0][key])
        self.assertEqual((self.invoke.call_count, self.judge.call_count), (2, 1))

    def test_split_keeps_fit_rows_frozen_across_pause_resume_and_repair(self):
        paths = {}
        for i in range(12):
            path = self.root / f"img{i:02}.png"
            Image.new("RGB", (32, 32), (90, i, 12)).save(path)
            paths[path.name] = path
        original = create_run(self.root, dict(list(paths.items())[:10]), fusion=True)
        continue_run(original)
        run = read_run(original)
        answers = {r["image_name"]: dict(country="法国", city="里昂" if i < 6 else "巴黎")
                   for i, r in enumerate(run.rows)}
        profile = fit(run.rows, answers)
        self.assertEqual(len(profile["images"]), 10)
        for bad in (dict(paths, copy=paths["img01.png"]), dict(paths, **{"img01.png": b"changed"})):
            with self.assertRaisesRegex(ValueError, "拟合组"):
                preview_result_reuse(bad, run, calibration=profile)
        with self.assertRaisesRegex(ValueError, "重合"):
            create_run(self.root, paths, fusion=True, calibration=profile)
        preview = preview_result_reuse(paths, run, calibration=profile)
        self.assertEqual((len(preview.fitting), preview.remaining), (10, 2))
        child = create_run(self.root, paths, fusion=True, calibration=profile, reuse_results=preview)
        self.invoke.reset_mock()
        manifest = child / "progress.json"
        raw = manifest.read_bytes()
        changed = json.loads(raw)
        changed["fit_names"].pop()
        manifest.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "拟合组"):
            continue_run(child)
        self.invoke.assert_not_called()
        manifest.write_bytes(raw)

        def pause(stage, value=None):
            if stage == "已保存":
                (child / ".pause").touch()

        self.assertEqual(len(continue_run(child, pause)), 11)
        self.invoke.side_effect = [ValueError("失败"), ValueError("失败")]
        continue_run(child)
        self.invoke.side_effect = None
        repaired = create_repair_run(child, ["img11.png"], gpt_backend="api",
                                     expected_hash=file_hash(child / "results.xlsx"))
        continue_run(repaired)
        rows = read_run(repaired).rows
        self.assertEqual(self.invoke.call_count, 6)
        self.assertEqual([read_metadata(r)["status"] for r in rows], [FIT_STATUS] * 10 + ["已校准"] * 2)
        self.assertEqual([r["confidence"] for r in rows[:10]], [.9] * 10)
        self.assertAlmostEqual(rows[-1]["confidence"], .6)
        self.assertEqual(len(restore(BytesIO(workbook_bytes(rows)))), 12)
        self.assertTrue(all(not r.get("calibration") for r in read_run(original).rows))

    def test_repair_retains_compatible_calibration_only(self):
        other = self.root / "red.png"
        Image.new("RGB", (32, 32), "red").save(other)
        folder = create_run(self.root, {**self.sources, other.name: other}, fusion=True,
                            calibration=self.profile(fusion=True))
        self.invoke.side_effect = [self.response, self.response, ValueError("模拟失败"), ValueError("模拟失败")]
        continue_run(folder)
        self.invoke.side_effect = None
        original = read_run(folder)
        digest = file_hash(original.path)
        with patch("workbench.common.codex_gpt.check_login", return_value="offline"):
            for backend in ("api", "codex"):
                child = create_repair_run(folder, [other.name], gpt_backend=backend, expected_hash=digest)
                continue_run(child)
                rows = read_run(child).rows
                self.assertEqual([bool(read_metadata(r)) for r in rows], [backend == "api"] * 2)
                expected = "confidence" if backend == "api" else "raw_confidence"
                self.assertEqual(rows[0]["confidence"], original.rows[0][expected])
        self.assertEqual(file_hash(original.path), digest)

    def test_overlap_and_wrong_configuration_before_first_request(self):
        profile = self.profile()
        sources = {**self.sources, "renamed.png": b"5"}
        with self.assertRaisesRegex(ValueError, "重合"):
            create_run(self.root, sources, calibration=profile)
        with self.assertRaisesRegex(ValueError, "不匹配"):
            create_run(self.root, self.sources, fusion=True, calibration=profile)
        # 即使模型同名，翻译通道变化也不能沿用原校准参数。
        with patch.dict(os.environ, CODEX_MODEL="judge", CODEX_REASONING_EFFORT="medium"):
            with self.assertRaisesRegex(ValueError, "不匹配"):
                create_run(self.root, self.sources, gpt_backend="codex", calibration=profile)
        self.assertEqual(list(self.root.iterdir()), [self.image])
        self.invoke.assert_not_called()
        self.judge.assert_not_called()

    def test_resume_frozen_profile_and_guard_modified_plan(self):
        sources = {**self.sources, "another.png": self.image.read_bytes()}
        profile = self.profile()
        folder = create_run(self.root, sources, calibration=profile)
        profile["groups"]["城市级"]["offset"] = 0

        def pause(stage, value=None):
            if stage == "已保存":
                (folder / ".pause").touch()

        row, = continue_run(folder, pause)
        self.assertAlmostEqual(row["confidence"], .6)
        self.assertEqual(row["review_status"], "待审核")
        manifest = folder / "progress.json"
        original = manifest.read_bytes()
        changed = json.loads(original)
        changed["calibration"] = profile
        manifest.write_text(json.dumps(changed), "utf-8")
        with self.assertRaisesRegex(ValueError, "校准"):
            continue_run(folder)
        self.assertEqual(self.invoke.call_count, 1)
        manifest.write_bytes(original)
        continue_run(folder)
        self.assertEqual(self.invoke.call_count, 2)
        saved = read_run(folder)
        self.assertEqual(saved.remaining, 0)
        for result in saved.rows:
            self.assertAlmostEqual(result["confidence"], .6)
            self.assertEqual(result["raw_confidence"], .9)
            self.assertEqual(read_metadata(result)["status"], "已校准")
        # 已完成的校准工作簿可离线恢复，无需携带训练参数。
        loaded = create_run(self.root, sources, rows=saved.rows)
        self.assertEqual(read_run(loaded).rows, saved.rows)
        candidates = read_candidates(folder, "a", "model-a", saved.plan["prompt_version"], sources)
        self.assertTrue(all(r["confidence"] == .9 for r in candidates.values()))

    def test_cli_single_and_fusion_export(self):
        for fusion in (False, True):
            with self.subTest(fusion=fusion):
                params = self.root / "params.json"
                params.write_text(json.dumps(self.profile(fusion)), "utf-8")
                output = self.root / ("fusion.xlsx" if fusion else "single.xlsx")
                script = Path(__file__).resolve().parents[1] / "predict.py"
                args = [str(script), "--input_dir", str(self.root), "--output", str(output)]
                if fusion:
                    args.append("--fusion")
                with patch.object(sys, "argv", [*args, "--calibration", str(params)]):
                    runpy.run_path(str(script), run_name="__main__")
                params.unlink()
                if fusion:
                    with patch.object(sys, "argv", [*args, "--resume", "--overwrite"]):
                        runpy.run_path(str(script), run_name="__main__")
                row, = restore(output)
                self.assertAlmostEqual(row["confidence"], .6)
                self.assertEqual(row["raw_confidence"], .9)
                self.assertEqual(row["review_status"], "待审核")
                if fusion:
                    self.assertEqual(json.loads(row["fusion_a"])["confidence"], .9)
                    self.assertEqual(json.loads(row["fusion_b"])["confidence"], .9)
                book = load_workbook(BytesIO(workbook_bytes([row])))
                self.assertEqual(book.sheetnames, ["定位结果"])
                self.assertEqual([c.value for c in book.active[1][:5]], STANDARD)
                self.assertEqual(book.active["D2"].value, row["confidence"])
                book.close()
                with self.assertRaisesRegex(ValueError, "校准"):
                    restore(BytesIO(workbook_bytes([dict(row, raw_confidence=.2)])))
        self.assertEqual(self.invoke.call_count, 3)
        self.assertEqual(self.judge.call_count, 1)
