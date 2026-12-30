"""仅用临时图片及模拟回复验证融合通道与断点。"""

import json
import os
import runpy
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from workbench.evaluation.error_report import markdown_report
from evaluate import evaluate_report
from workbench.location.fusion import fusion_settings, model_label
from predict import restore, retry, save_results
from workbench.common.run_history import continue_run, create_run, read_run
from tests import mock_translation
from workbench.location.vlm import ConfigurationError


VISUAL = json.dumps(dict(scene="室内", observations=[])), {}
DECISION = json.dumps(dict(candidate="无", level="不可定位", selected=[], reviews=[], confidence=.1,
                           reasoning="没有有效线索", supplement_country=None, country_clue=None,
                           district_ref=None, locality_ref=None, risk_code="none", risk_reason="无")), {}


class BackendFusionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = self.root / "input.png"
        Image.new("RGB", (32, 32), "gray").save(self.image)
        self.files = {self.image.name: self.image}
        self.enterContext(patch.dict(os.environ, GPT_BACKEND="api", VLM_MODEL_A="a", VLM_MODEL_B="b",
            JUDGE_MODEL="test", JUDGE_REASONING_EFFORT="medium", CODEX_MODEL="", CODEX_REASONING_EFFORT="",
            CODEX_TRANSLATION_EFFORT="medium", DASHSCOPE_API_KEY="test", OPENAI_API_KEY="", GEO_TRACE="0"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        self.login = self.enterContext(patch("workbench.common.codex_gpt.check_login", return_value="/tmp/codex"))
        self.cli = self.enterContext(patch("workbench.common.codex_gpt.structured"))
        self.locate = self.enterContext(patch("workbench.location.vlm.Locator.locate", return_value=dict(
            country="未知", city="未知", confidence=.1, reasoning="没有线索", evidence_details="[]")))
        self.translate = mock_translation(self, self.root)

    def command(self, *options):
        script = str(Path(__file__).resolve().parents[1] / "predict.py")
        args = [script, "--fusion", "--input_dir", str(self.root), "--output", str(self.root / "out.xlsx")]
        with patch.object(sys, "argv", [*args, *options]), patch("sys.stdout", StringIO()) as stdout:
            runpy.run_path(script, run_name="__main__")
        return stdout.getvalue()

    def test_same_model_different_labels(self):
        with patch.dict(os.environ, GPT_BACKEND="codex", CODEX_MODEL="test", CODEX_REASONING_EFFORT="medium"):
            self.assertEqual(model_label(fusion_settings()), "a + b → test [CLI]")
            self.assertEqual(model_label(fusion_settings("api")), "a + b → test")
            single = create_run(self.root, self.files, gpt_backend="codex")
            self.assertNotIn("fusion", read_run(single).plan)
            self.login.assert_not_called()

    def test_single_cli_flag_and_retry_keep_the_selected_translation(self):
        self.locate.return_value.update(country="法国", city="里昂")
        script = str(Path(__file__).resolve().parents[1] / "predict.py")
        output = self.root / "single.xlsx"
        args = [script, "--input_dir", str(self.root), "--output", str(output), "--gpt-backend", "codex"]
        with patch.object(sys, "argv", args), patch("sys.stdout", StringIO()) as stdout:
            runpy.run_path(script, run_name="__main__")
        self.assertIn("地名翻译 · gpt-6.3-astra · Medium · 本机 Codex CLI", stdout.getvalue())
        row, = restore(output)
        self.assertNotIn("fusion_audit", row)
        self.assertEqual((row["translation_model"], row["translation_effort"]), ("gpt-6.3-astra", "medium"))
        self.locate.return_value.update(city="巴黎")
        retry(row, self.image.read_bytes(), {"brightness": 1.2}, "太暗", output=output)
        self.assertEqual(row["retry_translation_backend"], "codex")
        self.assertEqual(row["retry_translation_effort"], "medium")
        self.assertEqual([call.args[0]["translation_backend"] for call in self.translate.call_args_list],
                         ["codex", "codex"])
        self.assertEqual(os.environ["GPT_BACKEND"], "api")

    def test_single_resume_locks_translation_channel_and_effort(self):
        self.locate.return_value.update(country="法国", city="里昂")
        folder = create_run(self.root, self.files, gpt_backend="codex")
        with patch.dict(os.environ, CODEX_TRANSLATION_EFFORT="high"):
            with self.assertRaisesRegex(ConfigurationError, "翻译"):
                continue_run(folder)
        self.locate.assert_not_called()
        self.translate.assert_not_called()
        with patch.dict(os.environ, CODEX_REASONING_EFFORT="high"):
            row, = continue_run(folder)
        self.assertEqual(row["translation_backend"], "codex")
        self.assertEqual(self.translate.call_args.args[0], read_run(folder).plan["translation"])
        save_results([dict(row, translation_backend="api")], folder / "results.xlsx")
        with self.assertRaisesRegex(ValueError, "翻译"):
            read_run(folder)

    def test_legacy_cli_resume_and_retry_keep_ultra(self):
        self.locate.return_value.update(country="法国", city="里昂")
        saved = dict(translation_model="gpt-6.3-astra", translation_backend="codex",
                     translation_effort="ultra", translation_version="d2cebed692ca")
        with patch("workbench.common.run_history.translation_config", return_value=saved):
            folder = create_run(self.root, self.files, gpt_backend="codex")
        continue_run(folder)
        run = read_run(folder)
        row, = run.rows
        self.locate.return_value.update(city="巴黎")
        retry(row, self.image.read_bytes(), {"brightness": 1.2}, "太暗", output=run.path)
        self.assertEqual([call.args[0] for call in self.translate.call_args_list], [saved, saved])
        self.assertEqual(row["retry_translation_effort"], "ultra")
        self.assertEqual(row["retry_translation_version"], saved["translation_version"])

    def test_command_codex_resume_requires_explicit_channel(self):
        self.cli.side_effect = [VISUAL, ConfigurationError("模拟中断"), DECISION]
        with patch("sys.stderr", StringIO()) as errors:
            with self.assertRaises(SystemExit):
                self.command("--gpt-backend", "codex")
            self.assertIn("模拟中断", errors.getvalue())
            with self.assertRaises(SystemExit):
                self.command("--resume")
            self.assertIn("--gpt-backend codex", errors.getvalue())
            with self.assertRaises(SystemExit):
                self.command("--resume", "--gpt-backend", "api")
            self.assertIn("不能切换", errors.getvalue())
            self.assertEqual(self.cli.call_count, 2)
        folder = self.root / "out.fusion"
        stage = folder / "stages" / "00000.json"
        saved = json.loads(stage.read_text())
        self.assertEqual(saved["backend"], "codex")
        stage.write_text(json.dumps(dict(saved, backend="api")))
        with self.assertRaisesRegex(ValueError, "阶段记录"):
            continue_run(folder)
        stage.write_text(json.dumps(saved))
        stdout = self.command("--resume", "--gpt-backend", "codex")
        self.assertIn("评审配置 C · gpt-6.3-astra · Ultra · 本机 Codex CLI", stdout)
        self.assertIn("地名翻译 · gpt-6.3-astra · Medium · 本机 Codex CLI", stdout)
        self.assertEqual(self.locate.call_count, 2)
        self.assertEqual(self.cli.call_count, 3)
        self.assertEqual(self.cli.call_args.args[1:3], ("gpt-6.3-astra", "ultra"))
        row, = read_run(folder).rows
        truth = self.root / "truth.csv"
        truth.write_text("image_name,country,city\ninput.png,法国,里昂\n", "utf-8")
        report = evaluate_report(folder / "results.xlsx", truth)
        info = "评审配置 C · gpt-6.3-astra · Ultra · 本机 Codex CLI"
        self.assertIn(info, report.text)
        exported = markdown_report(report, mode="典型案例", model="test · Medium · OpenAI API")
        self.assertIn(info, exported)
        self.assertIn("分析模型 D · test · Medium · OpenAI API", exported)
        self.assertNotIn("分析模型 D", markdown_report(report))
        audit = json.loads(row["fusion_audit"])
        self.assertEqual(audit.pop("backend"), "codex")
        save_results([dict(row, fusion_audit=json.dumps(audit))], folder / "results.xlsx")
        with self.assertRaisesRegex(ValueError, "通道"):
            read_run(folder)

    def test_legacy_api_resume_with_codex_default(self):
        folder = create_run(self.root, self.files, fusion=True)
        with patch("workbench.location.fusion.judge.Judge") as judge:
            judge.return_value.request.side_effect = [VISUAL, ConfigurationError("模拟中断"), DECISION]
            with self.assertRaises(ConfigurationError):
                continue_run(folder)
            for path in (folder / "progress.json", folder / "stages" / "00000.json"):
                record = json.loads(path.read_text())
                record.get("fusion", record).pop("backend")
                path.write_text(json.dumps(record))
            with patch.dict(os.environ, GPT_BACKEND="codex"):
                row, = continue_run(folder)
            judge.assert_called_with("test", "medium", backend="api")
            self.assertEqual(json.loads(row["fusion_audit"])["backend"], "api")
            self.assertEqual(self.locate.call_count, 2)
