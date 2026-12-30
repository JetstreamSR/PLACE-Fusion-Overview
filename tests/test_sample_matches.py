"""首次解压后，用公开示例的 3 张预测和答案离线复算，不依赖个人缓存或模型配置。"""

import os
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from tests import copy_workbench
from workbench.evaluation import smart_match
from workbench.common.sample_images import DATASET, prepare_example


ROOT = Path(__file__).resolve().parents[1]
ANSWERS = DATASET / "answers.csv"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def changed_answers():
    # 三个模型均未报出 121.jpg 的城市，改答案后待核对的地名组不变。
    return ANSWERS.read_bytes().replace("新加坡,通话".encode(), "测试城市,通话".encode(), 1)


class SampleMatchesTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        sample = self.root / "runs" / "demo-v9"
        prepare_example(sample, DATASET)
        self.table = sample / "results.xlsx"
        self.cache = self.root / "runs" / ".smart-match"
        self.enterContext(patch.dict(os.environ, GPT_BACKEND="codex", CODEX_MODEL="other-cli",
                                     JUDGE_MODEL="other-api", OPENAI_API_KEY="", DASHSCOPE_API_KEY="", GEO_TRACE="0"))
        self.enterContext(patch("workbench.evaluation.smart_match.CACHE", self.cache))
        for target in ("socket.socket.connect", "subprocess.run", "workbench.common.codex_gpt.check_login",
                       "workbench.evaluation.smart_match.resolve", "workbench.evaluation.smart_match._write"):
            guard = self.enterContext(patch(target, side_effect=AssertionError(target)))
            self.addCleanup(guard.assert_not_called)

    def tearDown(self):
        self.assertFalse(self.cache.exists())

    def check_scores(self, report, saved):
        self.assertRegex(report, r"Country Accuracy\s+66\.67% \(2/3\)")
        self.assertRegex(report, r"City Accuracy\s+33\.33% \(1/3\)")
        self.assertEqual("V9 demo" in report, saved)
        if saved:
            self.assertIn("Butterworth", report)
            self.assertIn("山打根与亚庇", report)

    def evaluate(self, predictions, *options, answers=ANSWERS):
        script = str(ROOT / "evaluate.py")
        args = [script, "--predictions", str(predictions), "--ground_truth", str(answers), *options]
        output = StringIO()
        with patch.object(sys, "argv", args), redirect_stdout(output), redirect_stderr(StringIO()):
            runpy.run_path(script, run_name="__main__")
        return output.getvalue()

    def test_replay_all_sample_tables(self):
        self.check_scores(self.evaluate(self.table, "--local-only"), False)
        self.check_scores(self.evaluate(self.table, "--use-saved-matches"), True)

    def test_missing_or_changed_archive_never_triggers_online_fallback(self):
        record = self.root / "matches.json"
        with patch.object(smart_match, "SAMPLE", record):
            with self.assertRaises(SystemExit):
                self.evaluate(self.table, "--use-saved-matches")
            original = (DATASET / record.name).read_text("utf-8")
            changed = original.replace('"city": "不同"', '"city": "相同"', 1)
            self.assertNotEqual(changed, original)
            record.write_text(changed, "utf-8")
            with self.assertRaises(SystemExit):
                self.evaluate(self.table, "--use-saved-matches")
            self.check_scores(self.evaluate(self.table, "--local-only"), False)

    def test_reject_changed_files_and_conflicting_options(self):
        # 修改无需智能核对的行，防止程序仅靠文件名或待核对地名列表认出示例。
        changed_truth = self.root / ANSWERS.name
        changed_truth.write_bytes(changed_answers())
        changed_prediction = self.root / "predictions.xlsx"
        book = load_workbook(self.table)
        row = next(row for row in book.active.rows if row[0].value == "148.jpg")
        row[2].value = "未知"
        book.save(changed_prediction)
        book.close()
        for pred, truth, options in ((self.table, changed_truth, ()), (changed_prediction, ANSWERS, ()),
                                     (self.table, ANSWERS, ("--smart-match",))):
            with self.subTest(pred=pred, truth=truth, options=options):
                with self.assertRaises(SystemExit) as error:
                    self.evaluate(pred, "--use-saved-matches", *options, answers=truth)
                self.assertNotEqual(error.exception.code, 0)

    def click(self, label):
        next(b for b in self.ui.button if b.label == label).click().run()
        self.assertFalse(self.ui.error or self.ui.exception, (self.ui.error, self.ui.exception))

    def upload_and_replay(self, path):
        self.ui = ui = chinese_ui(AppTest.from_file(copy_workbench(self.root), default_timeout=25)).run()
        self.click("评估已有预测文件")
        ui.file_uploader[0].upload(path.name, path.read_bytes(), XLSX).run()
        ui.file_uploader[1].upload(ANSWERS.name, ANSWERS.read_bytes(), "text/csv").run()
        self.check_scores(ui.code[0].value, False)
        for radio in ui.radio:
            if radio.label == "匹配调用方式":
                self.assertEqual(radio.value, "OpenAI API")
        self.click("使用已有匹配")
        self.check_scores(ui.code[0].value, True)
        method = next(r for r in ui.radio if r.label == "匹配调用方式")
        self.assertTrue(method.disabled)
        self.assertEqual(method.value, "OpenAI API")
        return ui

    def test_upload_replay_and_restore(self):
        ui = self.upload_and_replay(self.table)
        self.click("恢复本地评分")
        self.check_scores(ui.code[0].value, False)
        ui.file_uploader[1].upload(ANSWERS.name, changed_answers(), "text/csv").run()
        self.assertNotIn("使用已有匹配", [b.label for b in ui.button])
        self.check_scores(ui.code[0].value, False)

    def test_rematch_only_opens_configuration(self):
        ui = self.upload_and_replay(self.table)
        self.click("重新匹配")
        method = next(r for r in ui.radio if r.label == "匹配调用方式")
        self.assertFalse(method.disabled)
        self.assertEqual(method.value, "OpenAI API")
        self.assertNotIn("确认调用", [b.label for b in ui.button])
