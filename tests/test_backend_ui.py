"""隔离会话、批次与模型，验证两种 GPT 计费渠道不会相互覆盖。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from tests import copy_workbench
from workbench.common.run_history import create_run, read_run
from workbench.evaluation import smart_match
from workbench.location.vlm import ConfigurationError


class BackendUITest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch.dict(os.environ, GPT_BACKEND="api", CODEX_MODEL="gpt-6.3-astra",
                                     CODEX_REASONING_EFFORT="ultra", CODEX_TRANSLATION_EFFORT="medium",
                                     JUDGE_MODEL="api-judge",
                                     VLM_MODEL_A="a", VLM_MODEL_B="b", OPENAI_API_KEY="",
                                     DASHSCOPE_API_KEY="offline", GEO_TRACE="0"))
        self.login = self.enterContext(patch("workbench.common.codex_gpt.check_login", return_value="/tmp/codex"))
        self.run_batch = self.enterContext(patch("workbench.common.run_history.continue_run", return_value=[]))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        copy_workbench(self.root)
        self.image = self.root / "a.png"
        Image.new("RGB", (80, 60), "gray").save(self.image)
        self.ui = self.start()

    def start(self):
        return chinese_ui(AppTest.from_file(self.root / "app.py", default_timeout=15)).run()

    def button(self, label):
        return next(b for b in self.ui.button if b.label == label)

    def click(self, label):
        self.button(label).click().run()
        self.assertFalse(self.ui.error or self.ui.exception, (self.ui.error, self.ui.exception))

    def visible(self):
        return " ".join([c.value for c in self.ui.caption] + [e.proto.body for e in self.ui.get("html")])

    def test_fusion_preference_and_saved_backend(self):
        ui = self.ui
        ui.text_input[0].set_value(str(self.root)).run()
        self.click("读取图片")
        self.assertTrue(self.button("开始融合").disabled)
        self.login.assert_not_called()
        self.login.side_effect = ConfigurationError("模拟未登录")
        ui.radio(key="gpt_backend").set_value("本机 Codex CLI").run()
        self.assertFalse(self.button("开始融合").disabled)
        self.click("设置")
        self.assertIn("GPT-6.3 Astra · Ultra", self.visible())
        self.assertIn("地名翻译 · Medium", self.visible())
        self.assertEqual(ui.radio(key="gpt_backend").value, "本机 Codex CLI")
        self.click("返回")
        self.assertFalse(self.button("开始融合").disabled)
        self.click("开始融合")
        self.login.assert_not_called()
        self.click("确认调用")
        self.assertIn("模拟未登录", [w.value for w in ui.warning])
        self.run_batch.assert_not_called()
        self.login.side_effect = None
        ui.run()
        self.click("开始融合")
        self.click("确认调用")
        plan = read_run(self.run_batch.call_args.args[0]).plan
        self.assertEqual(plan["fusion"]["backend"], "codex")
        self.assertEqual(plan["fusion"]["effort"], "ultra")
        self.assertEqual(plan["translation"]["translation_backend"], "codex")
        self.assertEqual(plan["translation"]["translation_model"], plan["fusion"]["judge"])
        self.assertEqual(plan["translation"]["translation_effort"], "medium")
        self.assertEqual(os.environ["GPT_BACKEND"], "api")
        self.assertEqual(self.start().radio(key="gpt_backend").value, "OpenAI API")

    def test_single_translation_follows_selection_without_changing_locator(self):
        ui = self.ui
        ui.text_input[0].set_value(str(self.root)).run()
        self.click("读取图片")
        ui.radio(key="run_mode").set_value("单模型定位").run()
        locator = ui.selectbox(key="single_choice").value
        self.assertEqual(ui.radio(key="gpt_backend").value, "OpenAI API")
        self.assertIn("api-judge", self.visible())
        self.assertIn("仅向 OpenAI 发送地名文本", self.visible())
        self.assertTrue(self.button("开始定位").disabled)
        self.login.assert_not_called()
        ui.radio(key="gpt_backend").set_value("本机 Codex CLI").run()
        self.assertFalse(self.button("开始定位").disabled)
        self.assertIn("GPT-6.3 Astra · Medium", self.visible())
        self.click("开始定位")
        self.run_batch.assert_not_called()
        self.login.assert_not_called()
        self.click("确认调用")
        plan = read_run(self.run_batch.call_args.args[0]).plan
        self.assertEqual(plan["model"], locator)
        self.assertNotIn("fusion", plan)
        self.assertEqual(plan["translation"]["translation_backend"], "codex")
        self.assertEqual(plan["translation"]["translation_model"], "gpt-6.3-astra")
        self.assertEqual(plan["translation"]["translation_effort"], "medium")
        ui = self.start()
        self.assertEqual(ui.radio(key="gpt_backend").value, "OpenAI API")
        self.assertTrue(any("翻译沿用原批次的 本机 Codex CLI" in e.proto.body for e in ui.get("html")))

    def test_resume_explains_original_route(self):
        create_run(self.root / "runs", {"a.png": self.image}, fusion=True, gpt_backend="api")
        self.ui.radio(key="gpt_backend").set_value("本机 Codex CLI").run()
        self.assertIn("原批次的 OpenAI API", self.visible())
        self.click("历史运行")
        self.assertIn("原批次的 OpenAI API", self.visible())
        self.run_batch.assert_not_called()

    def test_resume_requires_confirmation_even_for_saved_cli(self):
        create_run(self.root / "runs", {"a.png": self.image}, fusion=True, gpt_backend="codex")
        with patch.dict(os.environ, GPT_BACKEND="codex"):
            self.ui = self.start()
            self.assertEqual(self.ui.radio(key="gpt_backend").value, "OpenAI API")
            self.click("断点续跑")
            self.assertTrue(any("本机 Codex CLI" in w.value for w in self.ui.warning))
            self.click("取消")
            self.click("历史运行")
            self.click("继续运行")
            self.login.assert_not_called()
            self.run_batch.assert_not_called()
            self.click("确认调用")
            self.run_batch.assert_called_once()

    def test_smart_match_requires_confirmation_and_is_isolated(self):
        ui = self.ui
        ui.radio(key="gpt_backend").set_value("本机 Codex CLI").run()
        self.click("评估已有预测文件")
        pred = "image_name,country,city,confidence,reasoning\n" + "".join(
            f"{i}.png,法国,马赛,.8,线索\n" for i in range(11))
        truth = "image_name,country,city\n" + "".join(f"{i}.png,法国,马塞\n" for i in range(11))
        pair = ("法国", "马赛", "法国", "马塞")
        decision = dict(country="相同", city="相同", reason="这是马赛的另一种音译。")
        usage = dict(input_tokens=87, output_tokens=31, requested=1, cached=0, failed=0)
        with patch("workbench.evaluation.smart_match.resolve", return_value=({pair: decision}, usage)) as match:
            ui.file_uploader[0].upload("pred.csv", pred.encode(), "text/csv").run()
            self.assertNotIn("开始智能匹配", [b.label for b in ui.button])
            ui.file_uploader[1].upload("truth.csv", truth.encode(), "text/csv").run()
            method = next(r for r in ui.radio if r.label == "匹配调用方式")
            self.assertEqual(method.value, "OpenAI API")
            self.assertTrue(self.button("开始智能匹配").disabled)
            method.set_value("本机 Codex CLI").run()
            self.assertIn("使用 ChatGPT 订阅额度", self.visible())
            self.click("开始智能匹配")
            self.click("取消")
            self.click("开始智能匹配")
            match.assert_not_called()
            self.click("确认调用")
            match.assert_called_once()
            pairs, config = match.call_args.args
            self.assertEqual(pairs, [pair])
            self.assertEqual((config["backend"], config["model"], config["effort"]),
                             ("codex", "gpt-6.3-astra", "ultra"))
            self.assertEqual(match.call_args.kwargs["cache_dir"], self.root.resolve() / "runs" / ".smart-match")
            self.assertIn("输入 87 Token", self.visible())
            self.assertIn("城市命中 11 张", self.visible())
            self.assertIn(decision["reason"], [t.value for t in ui.text])
            matched = ui.code[0].value
            self.assertIn(decision["reason"], matched)
            ui.selectbox(key="comparison_filter").set_value("城市命中").run()
            self.click("下一页")
            self.assertEqual(ui.code[0].value, matched)
            ui.session_state["evaluation_tabs"] = "错误案例分析"
            ui.run()
            self.assertIn("首轮未命中与异常 · 0 / 11 张", [s.value for s in ui.subheader])
            ui.session_state["evaluation_tabs"] = "准确率与逐图对照"
            ui.run()
            self.assertEqual(ui.code[0].value, matched)
            self.assertIn(decision["reason"], [t.value for t in ui.text])
            match.assert_called_once()
            with patch.dict(os.environ, OPENAI_API_KEY="offline"):
                self.assertTrue(ui.radio(key=method.key).disabled)
                self.click("重新匹配")
                self.assertFalse(ui.radio(key=method.key).disabled)
                self.assertEqual(ui.radio(key=method.key).value, "OpenAI API")
                self.assertIn("按 API 用量计费", self.visible())
                self.assertIn("城市命中 11 张", self.visible())
                self.click("开始智能匹配")
                match.assert_called_once()
                self.click("确认调用")
                self.assertTrue(match.call_args.kwargs["refresh"])
                self.assertEqual(match.call_args.args[1]["model"], "api-judge")
                self.assertIn("城市命中 11 张", self.visible())
                ui.file_uploader[1].upload("truth.csv", truth.replace("马塞", "巴黎").encode(), "text/csv").run()
            self.assertIn("城市未匹配 11 张", self.visible())
            self.assertNotIn(decision["reason"], [t.value for t in ui.text])
            self.assertEqual(match.call_count, 2)
        self.login.assert_not_called()

    def test_read_previous_cli_matches_offline_even_with_api_selected(self):
        pred = "image_name,country,city,confidence,reasoning\na.png,法国,马赛,.8,街景"
        truth = "image_name,country,city\na.png,法国,马塞"
        pair = ("法国", "马赛", "法国", "马塞")
        key = smart_match._key(smart_match.settings("codex"), pair)
        path = self.root / "runs" / ".smart-match" / (key + ".json")
        smart_match._write(path, dict(country="相同", city="相同", reason="这是马赛的另一种音译。"))
        before = path.read_bytes()
        with patch.object(smart_match, "resolve", side_effect=AssertionError("只能读本机记录")):
            for _ in range(2):
                self.ui = self.start()
                self.click("评估已有预测文件")
                self.ui.file_uploader[0].upload("pred.csv", pred.encode(), "text/csv").run()
                self.ui.file_uploader[1].upload("truth.csv", truth.encode(), "text/csv").run()
                self.assertIn("已有匹配", self.visible())
                self.assertNotIn("匹配调用方式", [r.label for r in self.ui.radio])
                self.assertIn("城市未匹配 1 张", self.visible())
                self.assertNotIn("开始智能匹配", [b.label for b in self.ui.button])
                self.click("使用已有匹配")
                method = next(r for r in self.ui.radio if r.label == "匹配调用方式")
                self.assertEqual(method.value, "OpenAI API")
                self.assertTrue(method.disabled)
                self.assertIn("新请求 0 组", self.visible())
                self.assertIn("复用缓存 1 组", self.visible())
                self.assertIn("城市命中 1 张", self.visible())
                self.assertIn("这是马赛的另一种音译。", self.ui.code[0].value)
                self.click("重新匹配")
                self.ui.radio(key=method.key).set_value("本机 Codex CLI").run()
                self.click("开始智能匹配")
                self.click("取消重新匹配")
                self.assertNotIn("确认调用", [b.label for b in self.ui.button])
                self.assertTrue(self.ui.radio(key=method.key).disabled)
                self.assertIn("城市命中 1 张", self.visible())
                self.click("恢复本地评分")
                self.assertIn("城市未匹配 1 张", self.visible())
        self.login.assert_not_called()
        self.assertEqual(path.read_bytes(), before)

    def test_partial_cache_only_sends_confirmed_missing_names(self):
        pred = "image_name,country,city,confidence,reasoning\na.png,法国,马赛,.8,街景\nb.png,法国,里昂,.8,广场"
        truth = "image_name,country,city\na.png,法国,马塞\nb.png,法国,巴黎"
        pair = ("法国", "马赛", "法国", "马塞")
        key = smart_match._key(smart_match.settings("api"), pair)
        path = self.root / "runs" / ".smart-match" / (key + ".json")
        smart_match._write(path, dict(country="相同", city="相同", reason="这是马赛的另一种音译。"))
        second = ("法国", "里昂", "法国", "巴黎")
        usage = dict(input_tokens=11, output_tokens=12, requested=1, cached=0, failed=0)
        decisions = {second: dict(country="相同", city="不同", reason="两个城市。")}
        with patch.dict(os.environ, OPENAI_API_KEY="offline"), patch.object(
                smart_match, "resolve", return_value=(decisions, usage)) as resolve:
            self.click("评估已有预测文件")
            self.ui.file_uploader[0].upload("pred.csv", pred.encode(), "text/csv").run()
            self.ui.file_uploader[1].upload("truth.csv", truth.encode(), "text/csv").run()
            self.click("开始智能匹配")
            self.ui.file_uploader[1].upload("new.csv", truth.replace("巴黎", "尼斯").encode(), "text/csv").run()
            self.assertNotIn("确认调用", [b.label for b in self.ui.button])
            self.ui.file_uploader[1].upload("truth.csv", truth.encode(), "text/csv").run()
            self.assertNotIn("确认调用", [b.label for b in self.ui.button])
            self.click("开始智能匹配")
            resolve.assert_not_called()
            self.click("确认调用")
            self.assertEqual(resolve.call_args.args[0], [second])
            self.assertIn("复用缓存 1 组", self.visible())
            self.assertIn("城市命中 1 张", self.visible())
            resolve.assert_called_once()

    def test_smart_match_failure_keeps_local_scores(self):
        ui = self.ui
        self.click("评估已有预测文件")
        pred = "image_name,country,city,confidence,reasoning\na.png,法國,馬賽,.8,街景"
        truth = "image_name,country,city\na.png,法国,马赛"
        usage = dict(input_tokens=None, output_tokens=None, requested=1, cached=0, failed=1,
                     warning="核对失败，沿用本地评分。")
        with patch.dict(os.environ, OPENAI_API_KEY="offline"), patch(
                "workbench.evaluation.smart_match.resolve", return_value=({}, usage)) as match:
            ui.file_uploader[0].upload("pred.csv", pred.encode(), "text/csv").run()
            ui.file_uploader[1].upload("truth.csv", truth.encode(), "text/csv").run()
            self.assertIn("城市命中 1 张", self.visible())
            self.assertNotIn("开始智能匹配", [b.label for b in ui.button])
            ui.file_uploader[1].upload("truth.csv", truth.replace("马赛", "马塞").encode(), "text/csv").run()
            ui.run()
            match.assert_not_called()
            self.click("开始智能匹配")
            self.click("确认调用")
            ui.run()
            match.assert_called_once()
            self.assertIn(usage["warning"], [w.value for w in ui.warning])
            self.assertIn("输出 未知 Token", self.visible())
            self.assertIn("城市未匹配 1 张", self.visible())
            self.click("恢复本地评分")
            self.assertNotIn(usage["warning"], [w.value for w in ui.warning])
            self.assertIn("城市未匹配 1 张", self.visible())
            match.assert_called_once()

    def test_lock_local_only_before_loading_answers(self):
        self.click("设置")
        ui = self.ui
        ui.checkbox(key="local_only_option").check().run()
        self.click("评估已有预测文件")
        with patch("workbench.evaluation.smart_match.resolve") as match:
            pred = "image_name,country,city,confidence,reasoning\na.png,法国,马赛,.8,街景"
            truth = "image_name,country,city\na.png,法国,马塞"
            ui.file_uploader[0].upload("pred.csv", pred.encode(), "text/csv").run()
            ui.file_uploader[1].upload("truth.csv", truth.encode(), "text/csv").run()
            self.assertIn("仅本地评分", self.visible())
            self.assertNotIn("开始智能匹配", [b.label for b in ui.button])
            self.assertIn("城市未匹配 1 张", self.visible())
            match.assert_not_called()

    def test_error_backend_is_independent(self):
        self.ui.session_state["local_only"] = True
        ui = self.ui
        ui.radio(key="gpt_backend").set_value("本机 Codex CLI").run()
        self.click("评估已有预测文件")
        pred = b"image_name,country,city,confidence,reasoning\na.png,France,Lyon,.8,test"
        truth = b"image_name,country,city\na.png,France,Paris"
        ui.file_uploader[0].upload("pred.csv", pred, "text/csv").run()
        ui.file_uploader[1].upload("truth.csv", truth, "text/csv").run()
        next(r for r in ui.radio if r.label == "分析方式").set_value("全部错例").run()
        ui.file_uploader[2].upload("a.png", self.image.read_bytes(), "image/png").run()
        backend = next(r for r in ui.radio if r.label == "GPT 调用方式")
        self.assertEqual(backend.value, "OpenAI API")
        backend.set_value("本机 Codex CLI").run()
        self.assertFalse(self.button("开始深度分析").disabled)
        reply = dict(category="无法确定", reason="模拟", evidence="模拟", uncertainty="模拟", suggestion="模拟")
        with patch("workbench.common.codex_gpt.structured", return_value=(json.dumps(reply), {})) as request:
            self.click("开始深度分析")
            self.login.assert_not_called()
            request.assert_not_called()
            self.click("确认调用")
            self.assertEqual(request.call_args.args[1:3], ("gpt-6.3-astra", "ultra"))
            ui.radio(key=backend.key).set_value("OpenAI API").run()
            self.assertTrue(self.button("开始深度分析").disabled)
            request.assert_called_once()
        self.click("设置")
        self.assertEqual(ui.radio(key="gpt_backend").value, "OpenAI API")
