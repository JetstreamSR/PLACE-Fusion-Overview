"""离线验证补跑范围、计费渠道和原批次保护。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from tests import chinese_ui
from tests import copy_workbench, mock_translation

with patch("dotenv.load_dotenv"):
    from workbench.location.judge import Judge
    from predict import restore
    from workbench.common.run_history import continue_run, create_run
    from workbench.location.vlm import ChatOpenAI


class RepairUITest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch.dict(
            os.environ, GPT_BACKEND="api", CODEX_MODEL="gpt-6.3-astra", CODEX_REASONING_EFFORT="ultra",
            VLM_MODEL="qwen3.6-plus", VLM_MODEL_A="qwen3.6-plus", VLM_MODEL_B="kimi-k2.6",
            JUDGE_MODEL="gpt-6.2-sol", OPENAI_API_KEY="", DASHSCOPE_API_KEY="offline",
            DASHSCOPE_BASE_URL="https://example.invalid/v1", GEO_TRACE="0"))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mock_translation(self, self.root)
        copy_workbench(self.root)
        self.login = self.enterContext(patch("workbench.common.codex_gpt.check_login", return_value="/tmp/codex"))
        self.cli = self.enterContext(patch("workbench.common.codex_gpt.structured", side_effect=self.replies("CODEX_MODEL")))
        self.invoke = self.enterContext(patch.object(ChatOpenAI, "invoke", autospec=True, side_effect=self.locate))

    def locate(self, client, *args, **kwargs):
        model = client.model_name
        self.counts[model] += 1
        if self.counts[model] == self.fail_at.get(model):
            raise ValueError("模拟接口故障")
        city = "里昂" if model == "qwen3.6-plus" else "巴黎"
        result = dict(country="法国", city=city, confidence=.9, reasoning=f"{city}独立判断",
                      evidence=[dict(description="路标线索", bbox=[100, 100, 800, 800])])
        return SimpleNamespace(content=json.dumps(result), response_metadata={},
                               usage_metadata=dict(input_tokens=123, output_tokens=42))

    @staticmethod
    def replies(model):
        refs = ["E1", "E2"]
        visual = dict(scene="街道", observations=[dict(ref=r, observation="路标") for r in refs])
        decision = dict(level="城市级", candidate="A", selected=refs, confidence=.8, reasoning="最终裁决依据",
                        supplement_country=None, country_clue=None,
                        district_ref=None, locality_ref=None, risk_code="none", risk_reason="无",
                        reviews=[dict(ref=r, quote=None, verdict="支持", reason="可见标志") for r in refs])
        return [(json.dumps(data), dict(input_tokens=100, output_tokens=80, model=os.environ[model]))
                for data in (visual, decision)]

    def open_results(self, failures=True):
        self.counts = {"qwen3.6-plus": 0, "kimi-k2.6": 0}
        self.fail_at = {"kimi-k2.6": 1, "qwen3.6-plus": 2} if failures else {}
        sources = {}
        for color in (["red", "green", "blue"] if failures else ["blue"]):
            name = color + ".png"
            sources[name] = self.root / name
            Image.new("RGB", (120, 95), color).save(sources[name])
        with patch.dict(os.environ, OPENAI_API_KEY="offline"), patch.object(
                Judge, "request", side_effect=self.replies("JUDGE_MODEL")):
            self.folder = create_run(self.root / "runs", sources, fusion=True, gpt_backend="api")
            continue_run(self.folder)
        self.invoke.reset_mock()
        self.original = self.snapshot()
        self.ui = chinese_ui(AppTest.from_file(self.root / "app.py", default_timeout=20)).run()
        self.click("打开结果")

    def snapshot(self):
        return {p: p.read_bytes() for p in self.folder.rglob("*") if p.is_file()}

    def click(self, label):
        button = next(b for b in self.ui.button if b.label == label)
        self.assertFalse(button.disabled)
        button.click().run()
        self.assertFalse(self.ui.error or self.ui.exception, (self.ui.error, self.ui.exception))

    def test_completed_candidates_have_no_repair_control(self):
        self.open_results(failures=False)
        self.assertFalse(any(e.label.startswith("补跑失败模型") for e in [*self.ui.expander, *self.ui.status]))
        self.assertNotIn("开始补跑", [b.label for b in self.ui.button])
        self.invoke.assert_not_called()
        self.cli.assert_not_called()

    def test_only_selected_failure_runs_via_cli_without_api_key(self):
        self.open_results()
        ui = self.ui
        key = "repair-images-" + self.folder.name
        self.assertTrue(any(e.label.startswith("补跑失败模型") for e in [*ui.expander, *ui.status]))
        self.assertCountEqual(ui.multiselect(key=key).value, ["red.png", "green.png"])
        self.assertEqual(len(ui.multiselect(key=key).options), 2)
        route = next(r for r in ui.radio if r.label == "GPT 调用方式")
        self.assertEqual(route.value, "OpenAI API")
        route.set_value("本机 Codex CLI").run()
        ui.multiselect(key=key).set_value([]).run()
        self.assertFalse(any(b.label == "开始补跑" and not b.disabled for b in ui.button))
        ui.multiselect(key=key).set_value(["red.png"]).run()
        route = next(r for r in ui.radio if r.label == "GPT 调用方式")
        self.assertEqual(route.value, "OpenAI API")
        route.set_value("本机 Codex CLI").run()
        self.invoke.assert_not_called()
        self.cli.assert_not_called()
        self.assertEqual(list((self.root / "runs").iterdir()), [self.folder])
        self.click("开始补跑")
        self.login.assert_not_called()
        self.invoke.assert_not_called()
        self.cli.assert_not_called()
        self.click("确认调用")
        self.invoke.assert_called_once()
        self.assertEqual(self.invoke.call_args.args[0].model_name, "kimi-k2.6")
        self.assertEqual([c.args[1:3] for c in self.cli.call_args_list], [("gpt-6.3-astra", "ultra")] * 2)
        new_path = ui.session_state["path"]
        self.assertNotEqual(new_path.parent, self.folder)
        self.assertEqual(self.snapshot(), self.original)
        before = {r["image_name"]: r for r in restore(self.folder / "results.xlsx")}
        after = {r["image_name"]: r for r in restore(new_path)}
        self.assertEqual(list(after), list(before))
        self.assertTrue(json.loads(after["red.png"]["fusion_a"])["reused"])
        self.assertEqual(json.loads(after["red.png"]["fusion_b"])["reasoning"], "巴黎独立判断")
        self.assertEqual(after["red.png"]["reasoning"], "最终裁决依据")
        self.assertEqual(after["red.png"]["translation_backend"], "codex")
        self.assertEqual(after["red.png"]["translation_model"], "gpt-6.3-astra")
        for name in ("green.png", "blue.png"):
            for field in ("country", "city", "confidence", "reasoning", "translation_backend", "translation_model"):
                self.assertEqual(after[name][field], before[name][field])
