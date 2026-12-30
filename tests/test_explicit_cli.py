"""命令行不得从旧环境继承 Codex，也不能把选择通道当成同意发送地名。"""

import os
import runpy
import sys
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.test_error_cases import prediction, table, truth


class ExplicitCliTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, GPT_BACKEND="codex", JUDGE_MODEL="test-api"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch("subprocess.run", side_effect=AssertionError("禁止 CLI")))

    def command(self, file, *options):
        script = str(Path(__file__).resolve().parents[1] / file)
        with patch.object(sys, "argv", [script, *map(str, options)]), patch("sys.stdout", StringIO()):
            runpy.run_path(script, run_name="__main__")

    def test_predict_uses_api_by_default_in_both_modes(self):
        (self.root / "input.png").touch()
        args = ["--input_dir", self.root, "--output", self.root / "results.xlsx"]
        with patch("workbench.common.run_history.prediction_plan", side_effect=StopIteration) as plan:
            with self.assertRaises(StopIteration):
                self.command("predict.py", *args)
            self.assertEqual(plan.call_args.kwargs["gpt_backend"], "api")
        with patch("workbench.common.run_history.fusion_cli", side_effect=StopIteration) as fusion:
            with self.assertRaises(StopIteration):
                self.command("predict.py", *args, "--fusion")
            self.assertEqual(fusion.call_args.args[2].gpt_backend, "api")

    def test_evaluate_requires_opt_in_even_with_legacy_environment(self):
        source, label = self.root / "pred.csv", self.root / "truth.csv"
        source.write_bytes(table([prediction("a", "阿马拉布拉", "缅甸")]).getvalue())
        label.write_bytes(table([truth("a", "阿玛拉布拉", "缅甸")]).getvalue())
        args = ["--predictions", source, "--ground_truth", label]
        usage = dict(input_tokens=0, output_tokens=0, requested=0, cached=0, failed=1)
        with patch("workbench.evaluation.smart_match.resolve", return_value=({}, usage)) as resolve:
            self.command("evaluate.py", *args)
            self.command("evaluate.py", *args, "--gpt-backend", "codex")
            resolve.assert_not_called()
            self.command("evaluate.py", *args, "--smart-match")
            self.assertEqual(resolve.call_count, 1)
            self.assertEqual(resolve.call_args.args[1]["backend"], "api")
