"""仅补跑评审。用临时图片和模拟响应验证复用、续跑和合并。"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from workbench.evaluation.calibration import fit
from predict import save_results
from workbench.common.run_history import (
    continue_run, create_review_repair_run, create_run, failed_review, file_hash, preview_result_reuse,
    read_run, run_lock
)
from tests import copy_workbench, mock_translation
from tests.test_backend_fusion import DECISION, VISUAL
from workbench.location.vlm import ConfigurationError


class ReviewRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, VLM_MODEL_A="model-a", VLM_MODEL_B="model-b",
            GPT_BACKEND="api", CODEX_MODEL="offline", CODEX_REASONING_EFFORT="ultra",
            CODEX_TRANSLATION_EFFORT="medium", DASHSCOPE_API_KEY="offline", GEO_TRACE="0"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        self.login = self.enterContext(patch("workbench.common.codex_gpt.check_login", return_value="offline"))
        self.enterContext(patch("workbench.common.codex_gpt.structured", side_effect=AssertionError("禁止真实 CLI")))
        mock_translation(self, self.root)
        self.judge = self.enterContext(patch("workbench.location.judge.Judge.request"))
        self.paths = {}
        for i, name in enumerate(("v.png", "ok.png", "d.png")):
            path = self.root / name
            Image.new("RGB", (32, 32), (90, i, 12)).save(path)
            self.paths[name] = path
        unknown = dict(country="未知", city="未知", confidence=.1, reasoning="合理拒答", evidence_details="[]")
        with patch("workbench.location.vlm.Locator.locate", return_value=unknown):
            self.judge.side_effect = [VISUAL, DECISION] * 3
            prior = create_run(self.root, self.paths, fusion=True, gpt_backend="codex")
            continue_run(prior)
        self.locator = self.enterContext(patch("workbench.location.fusion.Locator", side_effect=AssertionError("不可调用 A/B")))
        self.parent = create_run(self.root, self.paths, fusion=True, gpt_backend="codex",
                                 reuse_a=prior, reuse_b=prior)
        bad = "{}", dict(output_tokens=1, input_tokens=8)
        self.judge.side_effect = [bad, bad, VISUAL, DECISION, VISUAL, bad, bad]
        rows = continue_run(self.parent)
        rows[1].update(review_status="暂缓", review_time="已记录", review_comment="人工意见")
        save_results(rows, self.parent / "results.xlsx")
        self.run = read_run(self.parent)
        self.digest = file_hash(self.run.path)
        self.judge.reset_mock()
        self.judge.side_effect = [VISUAL, DECISION] * 2

    def create(self, *names):
        return create_review_repair_run(self.parent, names, expected_hash=self.digest)

    def test_workbench_repair_and_open_merged_results(self):
        from streamlit.testing.v1 import AppTest
        from tests import chinese_ui
        copy_workbench(self.root)
        folder = self.root / "runs" / self.parent.name
        shutil.copytree(self.parent, folder)
        self.login.reset_mock()
        ui = chinese_ui(AppTest.from_file(self.root / "app.py", default_timeout=15)).run()
        ui.session_state["local_only"] = True

        def click(label):
            button = next(b for b in ui.button if b.label == label)
            self.assertFalse(button.disabled)
            button.click().run()
            self.assertFalse(ui.exception or ui.error, (ui.exception, ui.error))

        click("打开结果")
        self.assertEqual(ui.multiselect[0].value, ["v.png", "d.png"])
        self.assertNotIn("开始补跑", [b.label for b in ui.button])
        click("评估准确率")
        ui.selectbox(key="av-analysis-filter").set_value("技术失败").run()
        self.assertFalse(ui.exception)
        self.assertEqual(ui.session_state["av-analysis-name"], "v.png")
        self.assertIn("去结果页补跑评审", [b.label for b in ui.button])
        self.assertTrue(any("视觉盲审 · 重试" in t.value and "scene" in t.value for t in ui.text))
        click("去结果页补跑评审")
        self.judge.assert_not_called()
        click("仅补跑评审并合并")
        self.login.assert_not_called()
        self.judge.assert_not_called()
        click("确认调用")
        self.assertEqual(file_hash(folder / "results.xlsx"), self.digest)
        self.assertNotEqual(ui.session_state["path"].parent, folder)
        self.assertEqual(len(ui.session_state["rows"]), 3)
        self.assertNotIn("仅补跑评审并合并", [b.label for b in ui.button])
        self.assertEqual([c.args[0] for c in self.judge.call_args_list], ["visual", "decision"] * 2)
        self.locator.assert_not_called()
        click("历史运行")
        self.assertTrue(any("仅补跑评审 V9 · 2 张" in el.proto.body for el in ui.get("html")))

    def test_both_stages_only_rejudge_and_keep_result_order(self):
        self.assertEqual([failed_review(r) for r in self.run.rows], [True, False, True])
        folder = self.create("d.png", "v.png")
        self.assertEqual(read_run(folder).remaining, 2)
        continue_run(folder)
        run = read_run(folder)
        self.assertEqual(run.plan["fusion"], self.run.plan["fusion"])
        self.assertEqual(run.plan["translation"], self.run.plan["translation"])
        self.assertEqual([r["image_name"] for r in run.rows], list(self.paths))
        self.assertEqual([c.args[0] for c in self.judge.call_args_list], ["visual", "decision"] * 2)
        self.locator.assert_not_called()
        for row in run.rows:
            self.assertFalse(failed_review(row))
            for role in ("a", "b"):
                self.assertEqual(row[f"fusion_{role}_input_tokens"], 0)
            audit = json.loads(row["fusion_audit"])
            if row["image_name"] == "ok.png":
                self.assertEqual(audit["carried_from"], self.parent.name)
                self.assertEqual(row["review_comment"], "人工意见")
                self.assertEqual(row["review_status"], "暂缓")
            else:
                self.assertEqual(audit["repair_from"], self.parent.name)
                self.assertEqual(audit["repair_roles"], ["judge"])
        self.assertEqual(file_hash(self.run.path), self.digest)
        self.assertEqual(preview_result_reuse(self.paths, run, gpt_backend="codex").remaining, 0)

    def test_pause_and_resume_with_previous_successful_visual(self):
        folder = self.create("v.png", "d.png")
        self.judge.side_effect = [VISUAL, ConfigurationError("模拟中断"), DECISION, VISUAL, DECISION]
        with self.assertRaisesRegex(ConfigurationError, "模拟中断"):
            continue_run(folder)
        continue_run(folder)
        self.assertEqual([c.args[0] for c in self.judge.call_args_list],
                         ["visual", "decision", "decision", "visual", "decision"])
        self.assertEqual(read_run(folder).remaining, 0)
        self.locator.assert_not_called()

    def test_repeated_failure_and_unselected_failure_can_both_be_retried(self):
        folder = self.create("v.png")
        self.judge.side_effect = [("{}", {})] * 2
        continue_run(folder)
        self.judge.side_effect = [VISUAL, DECISION] * 2
        retry = create_review_repair_run(folder, ["v.png", "d.png"],
                                         expected_hash=file_hash(folder / "results.xlsx"))
        self.assertFalse(any(failed_review(r) for r in continue_run(retry)))
        self.locator.assert_not_called()

    def test_checks_source_before_creating_batch(self):
        self.assertFalse(failed_review(dict(self.run.rows[0], fusion_a=None)))
        old = json.loads(self.run.rows[0]["fusion_audit"])
        self.assertEqual(old.pop("validation_stage"), "visual")
        legacy = dict(self.run.rows[0], fusion_audit=json.dumps(old))
        self.assertTrue(failed_review(legacy))
        self.assertFalse(failed_review(dict(legacy, reasoning="技术失败 · 图片损坏")))
        for names in ([], ["ok.png"], ["v.png", "v.png"], ["other.png"]):
            with self.assertRaisesRegex(ValueError, "请选择"):
                self.create(*names)
        with run_lock(self.parent), self.assertRaises(BlockingIOError):
            self.create("d.png")
        with patch.dict(os.environ, CODEX_REASONING_EFFORT="high"), self.assertRaisesRegex(ValueError, "配置"):
            self.create("d.png")
        self.paths["d.png"].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "原图"):
            self.create("d.png")
        self.digest = "changed"
        with self.assertRaisesRegex(ValueError, "更新"):
            self.create("v.png")
        self.judge.assert_not_called()
        self.locator.assert_not_called()

    def test_unfinished_or_changed_source_is_not_submitted(self):
        manifest = self.parent / "progress.json"
        manifest.write_text(json.dumps(dict(self.run.plan, status="运行中")))
        with self.assertRaisesRegex(ValueError, "已完成"):
            self.create("v.png")
        manifest.write_text(json.dumps(self.run.plan))
        row = self.run.rows[0]
        row["fusion_audit"] = json.dumps(dict(json.loads(row["fusion_audit"]), version="other"))
        save_results(self.run.rows, self.run.path)
        self.digest = file_hash(self.run.path)
        with self.assertRaisesRegex(ValueError, "配置"):
            self.create("v.png")
        self.judge.assert_not_called()
        self.locator.assert_not_called()

    def test_snapshot_and_workbook_must_match(self):
        row = self.run.rows[0]
        row["fusion_a"] = json.dumps(dict(json.loads(row["fusion_a"]), reasoning="已修改"))
        save_results(self.run.rows, self.run.path)
        self.digest = file_hash(self.run.path)
        with self.assertRaisesRegex(ValueError, "快照"):
            self.create("v.png")
        (self.parent / "candidates.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "候选"):
            self.create("d.png")
        self.judge.assert_not_called()

    def test_missing_candidates_never_fall_back_to_new_predictions(self):
        folder = self.create("v.png")
        path = folder / "progress.json"
        plan = json.loads(path.read_text())
        del plan["reuse_sha256"]
        path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "补跑范围"):
            continue_run(folder)
        self.judge.assert_not_called()
        self.locator.assert_not_called()

    @patch("workbench.evaluation.calibration.MIN_SAMPLES", 2)
    def test_merged_batch_can_be_the_frozen_calibration_group(self):
        folder = self.create("v.png", "d.png")
        reply = dict(country="法国", city="里昂", confidence=.8, reasoning="地标", evidence_details="[]")
        with patch("workbench.location.fusion._review", side_effect=lambda *_: (reply.copy(), {"decision": "融合"})):
            continue_run(folder)
        merged = read_run(folder)
        answers = {n: dict(country="法国", city="里昂" if n == "v.png" else "巴黎") for n in self.paths}
        profile = fit(merged.rows, answers)
        paths = dict(self.paths, extra=b"new image")
        preview = preview_result_reuse(paths, merged, calibration=profile, gpt_backend="codex")
        self.assertEqual(preview.remaining, 1)
        self.assertEqual(list(preview.fitting), list(self.paths))
        new = create_run(self.root, paths, fusion=True, calibration=profile,
                         reuse_results=preview, gpt_backend="codex")
        rows = read_run(new).rows
        self.assertEqual([r["confidence"] for r in rows], [r["confidence"] for r in merged.rows])
        self.locator.assert_not_called()
        self.judge.assert_not_called()
