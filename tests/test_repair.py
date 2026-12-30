"""融合结果补跑。全程模拟定位与评审，不接触项目批次。"""

import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from openpyxl import load_workbook

from workbench.evaluation.error_report import markdown_report
from evaluate import evaluate_report
from workbench.location.fusion import failed_candidates
from predict import STANDARD, restore, save_results, workbook_bytes
from workbench.common.run_history import continue_run, create_repair_run, create_run, file_hash, read_run
from tests import mock_translation
from tests.test_backend_fusion import DECISION, VISUAL
from workbench.location.vlm import ConfigurationError


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, VLM_MODEL_A="model-a", VLM_MODEL_B="model-b",
            GPT_BACKEND="api", JUDGE_MODEL="api-judge", CODEX_MODEL="cli-judge", CODEX_REASONING_EFFORT="ultra",
            OPENAI_API_KEY="offline", DASHSCOPE_API_KEY="offline", GEO_TRACE="0"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        mock_translation(self, self.root)
        self.enterContext(patch("workbench.common.codex_gpt.check_login", return_value="offline"))
        self.enterContext(patch("workbench.common.codex_gpt.structured", side_effect=AssertionError("禁止真实 CLI")))
        self.enterContext(patch("workbench.location.vlm.Locator.locate", autospec=True, side_effect=self.locate))
        self.judge = self.enterContext(patch("workbench.location.judge.Judge.request", side_effect=[VISUAL, DECISION]))
        self.paths = {}
        for i, name in enumerate(("a.png", "ok.png", "b.png", "both.png"), 1):
            path = self.root / name
            Image.new("RGB", (60, 40), (i * 20, 0, 0)).save(path)
            self.paths[name] = path
        self.calls = []
        self.fail = {(1, "a"), (3, "b"), (4, "a"), (4, "b")}
        self.parent = create_run(self.root, self.paths, fusion=True)
        rows = continue_run(self.parent)
        rows[0].update(review_status="修正", review_comment="原有意见", review_country="法国")
        rows[1].update(review_status="暂缓", review_comment="待核实")
        save_results(rows, self.parent / "results.xlsx")
        self.digest = file_hash(self.parent / "results.xlsx")
        self.calls.clear()
        self.fail.clear()
        self.judge.reset_mock()
        self.judge.side_effect = [VISUAL, DECISION] * 3

    def locate(self, locator, image, stats, **kwargs):
        item = (image.getpixel((0, 0))[0] // 20, locator.model[-1])
        self.calls.append(item)
        stats.update(token_details='[{"input_tokens":20,"output_tokens":6}]', input_tokens=20, output_tokens=6)
        if item in self.fail:
            raise ValueError("模拟超时")
        return dict(country="未知", city="未知", confidence=.1, reasoning="合理拒答", evidence_details="[]")

    def create(self, *names):
        return create_repair_run(self.parent, names, gpt_backend="codex", expected_hash=self.digest)

    def test_repair_both_routes_and_mixed_report(self):
        folder = self.create("both.png", "b.png", "a.png")
        self.assertEqual(read_run(folder).remaining, 3)
        continue_run(folder)
        self.assertCountEqual(self.calls, [(1, "a"), (3, "b"), (4, "a"), (4, "b")])
        self.assertEqual(self.judge.call_count, 6)
        run = read_run(folder)
        self.assertEqual([r["image_name"] for r in run.rows], list(self.paths))
        self.assertEqual([r["input_tokens"] for r in run.rows], [None, 0, None, None])
        self.assertEqual([r["fusion_a_input_tokens"] for r in run.rows], [20, 0, 0, 20])
        self.assertEqual([r["fusion_b_input_tokens"] for r in run.rows], [0, 0, 20, 20])
        self.assertEqual(run.rows[1]["review_comment"], "待核实")
        self.assertFalse(run.rows[0]["review_comment"])
        self.assertEqual(file_hash(self.parent / "results.xlsx"), self.digest)
        self.assertFalse(any(failed_candidates(r) for r in run.rows))
        book = load_workbook(BytesIO(workbook_bytes(run.rows, standard_only=True)))
        self.assertEqual([c.value for c in book.active[1]], STANDARD)
        book.close()
        rows = restore(BytesIO(workbook_bytes(run.rows)))
        imported = create_run(self.root, self.paths, rows)
        self.assertEqual(len(read_run(imported).rows), 4)
        truth = self.root / "answers.csv"
        truth.write_text("image_name,country,city\n" + "".join(f"{name},法国,里昂\n" for name in self.paths))
        report = evaluate_report(run.path, truth)
        for text in (report.text, markdown_report(report)):
            for part in ("api-judge", "cli-judge", "补跑 3 张，沿用 1 张", "含不同评审配置"):
                self.assertIn(part, text)

    def test_interrupted_decision_preserves_successful_locator_and_observation(self):
        self.paths["ok.png"].unlink()  # 未选原图移走不影响补跑。
        folder = self.create("a.png")
        self.judge.side_effect = [VISUAL, ConfigurationError("模拟中断"), DECISION]
        with self.assertRaisesRegex(ConfigurationError, "中断"):
            continue_run(folder)
        self.assertEqual(read_run(folder).remaining, 1)
        continue_run(folder)
        self.assertEqual(self.calls, [(1, "a")])
        self.assertEqual([c.args[0] for c in self.judge.call_args_list], ["visual", "decision", "decision"])
        self.assertEqual(read_run(folder).remaining, 0)

    def test_repeat_failure_skips_judge_and_can_try_again(self):
        folder = self.create("a.png")
        self.fail.add((1, "a"))
        row = continue_run(folder)[0]
        self.assertEqual(json.loads(row["fusion_audit"])["decision"], "降级至 B")
        self.assertEqual(list(failed_candidates(row)), ["a"])
        self.judge.assert_not_called()
        self.fail.clear()
        retry = create_repair_run(folder, ["a.png"], gpt_backend="codex", expected_hash=file_hash(read_run(folder).path))
        self.assertFalse(failed_candidates(continue_run(retry)[0]))
        self.assertEqual(self.calls, [(1, "a"), (1, "a")])

    def test_stop_on_modified_checkpoint_or_snapshot(self):
        folder = self.create("a.png", "b.png")
        self.judge.side_effect = ConfigurationError("模拟中断")
        with self.assertRaises(ConfigurationError):
            continue_run(folder)
        stage = folder / "stages" / "00000.json"
        saved = json.loads(stage.read_text())
        del saved["b"]
        stage.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "断点"):
            continue_run(folder)
        (folder / "candidates.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "候选记录"):
            continue_run(folder)
        self.assertEqual(self.calls, [(1, "a")])

    def test_no_calls_on_stale_ineligible_or_mismatched_input(self):
        for names in ([], ["ok.png"], ["a.png", "a.png"], ["unknown.jpg"]):
            with self.assertRaisesRegex(ValueError, "请选择"):
                self.create(*names)
        with patch.dict(os.environ, VLM_MODEL_A="different"):
            with self.assertRaisesRegex(ValueError, "模型 A"):
                self.create("a.png")
        self.paths["a.png"].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "原图"):
            self.create("a.png")
        self.digest = "stale"
        with self.assertRaisesRegex(ValueError, "更新"):
            self.create("b.png")
        self.assertEqual(self.calls, [])
        self.assertEqual(list(self.root.glob("*/progress.json")), [self.parent / "progress.json"])
        self.judge.assert_not_called()
