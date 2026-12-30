"""隔离工作台、原图和网络，验证融合、恢复、盲审与原始结果对照。"""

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

from evaluate import evaluate_report
from workbench.location.judge import Judge
from predict import restore
from workbench.location.vlm import ChatOpenAI


class FusionUITest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch.dict(
            os.environ, DASHSCOPE_API_KEY="offline-a", OPENAI_API_KEY="offline-j",
            DASHSCOPE_BASE_URL="https://example.invalid/v1", GEO_TRACE="0",
            VLM_MODEL="qwen3.6-plus", VLM_MODEL_A="qwen3.6-plus", VLM_MODEL_B="kimi-k2.6",
            JUDGE_MODEL="gpt-6.2-sol"))
        self.invoke = self.enterContext(patch.object(ChatOpenAI, "invoke", autospec=True, side_effect=self.predict))
        self.judge = self.enterContext(patch.object(Judge, "request", side_effect=self.review))
        self.refuse = False
        self.risk = False
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.translator = mock_translation(self, self.folder)
        copy_workbench(self.folder)
        Image.new("RGB", (120, 95), "gray").save(self.folder / "private.png")
        self.ui = chinese_ui(AppTest.from_file(self.folder / "app.py", default_timeout=15)).run()
        self.ui.session_state["local_only"] = True  # 隔离与本用例无关的智能匹配
        self.assertEqual(self.ui.radio(key="run_mode").value, "多模型融合")
        self.ui.text_input[0].set_value(str(self.folder)).run()
        self.click("读取图片")
        self.check()
        self.assertNotIn("单价", self.visible())
        self.assertIn("kimi-k2.6", self.visible())
        self.invoke.assert_not_called()
        self.judge.assert_not_called()

    @staticmethod
    def predict(client, *args, **kwargs):
        city = "里昂" if client.model_name == "qwen3.6-plus" else "巴黎"
        text = json.dumps(dict(country="法国", city=city, confidence=.9, reasoning=f"{city}独立判断",
                               evidence=[dict(description="路标线索", bbox=[100, 100, 800, 800])]))
        counts = (123, 42) if client.model_name == "qwen3.6-plus" else (311, 62)
        usage = dict(input_tokens=counts[0], output_tokens=counts[1])
        return SimpleNamespace(content=text, usage_metadata=usage, response_metadata={})

    def review(self, stage, content, max_output_tokens):
        refs = ("E1", "E2")
        if stage == "visual":
            data = dict(scene="可见街道", observations=[dict(ref=r, observation="疑似路标") for r in refs])
        else:
            data = dict(level="不可定位" if self.refuse else "城市级", candidate="无" if self.refuse else "A",
                        selected=[] if self.refuse else list(refs), confidence=.1 if self.refuse else .8,
                        supplement_country=None, country_clue=None,
                        district_ref=None, locality_ref=None, risk_code="city" if self.risk else "none",
                        risk_reason="只能看清国家级道路标识" if self.risk else "无",
                        reasoning="最终裁决依据", reviews=[dict(ref=r, quote=None, verdict="支持", reason="可见标志") for r in refs])
        return json.dumps(data), dict(input_tokens=100, output_tokens=80, model=os.environ["JUDGE_MODEL"])

    def check(self):
        self.assertFalse(self.ui.exception or self.ui.error, (self.ui.exception, self.ui.error))

    def click(self, label):
        next(b for b in self.ui.button if b.label == label).click().run()
        self.check()

    def launch(self, label):
        services = (self.invoke, self.judge, self.translator)
        before = [service.call_count for service in services]
        self.click(label)
        self.assertEqual([service.call_count for service in services], before)
        self.click("确认调用")

    def visible(self):
        return " ".join([el.value for k in ("caption", "text", "markdown") for el in self.ui.get(k)]
                        + [el.proto.body for el in self.ui.get("html")])

    def usage(self, title):
        table, = [el.proto.body for el in self.ui.get("html") if 'class="token-usage"' in el.proto.body]
        for item in (title, "模型", "输入 Token", "输出 Token"):
            self.assertIn(item, table)
        self.assertNotIn("估算费用", self.visible())
        return table

    def test_translation_only_preserves_source_and_review_and_counts_only_new_tokens(self):
        from workbench.common.run_history import read_run, create_retranslation_run
        from predict import translation_config
        from workbench.common.token_usage import token_summary

        self.launch("开始融合")
        file = self.ui.session_state["path"]
        before = file.read_bytes()
        row, = restore(file)
        self.invoke.reset_mock()
        self.judge.reset_mock()
        self.translator.reset_mock()
        self.ui.run()
        self.translator.assert_not_called()
        config = translation_config(row["prompt_version"], "api")
        with self.assertRaisesRegex(ValueError, "核对"):
            create_retranslation_run(file.parent, config=config, expected_hash="outdated")
        self.translator.assert_not_called()

        def respond(config, entries, **kwargs):
            for item in entries:
                self.assertEqual(set(item), {"id", "country", "city"})
            return json.dumps(dict(places=[dict(id=e["id"], country=["法国"], city=[e["city"]])
                                           for e in entries])), 67, 18

        self.translator.side_effect = respond
        self.launch("开始重译并另存")
        self.translator.assert_called_once()
        self.assertEqual(len(self.translator.call_args.args[1]), 2)
        self.invoke.assert_not_called()
        self.judge.assert_not_called()
        self.assertIn("仅重译地名", self.visible())
        self.assertEqual(file.read_bytes(), before)
        new = read_run(self.ui.session_state["path"].parent)
        self.assertNotEqual(file.parent, new.folder)
        self.assertEqual(new.plan["retranslated_from"], file.parent.name)
        self.assertEqual(new.remaining, 0)
        result, = new.rows
        for field in ("image_sha256", "confidence", "evidence_details", "reasoning", "city_original"):
            self.assertEqual(row[field], result[field])
        for field in ("decision", "observations", "reviews"):
            self.assertEqual(json.loads(row["fusion_audit"])[field], json.loads(result["fusion_audit"])[field])
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (67, 18))
        totals = {r["用途"]: r["输入 Token"] for r in token_summary(new.rows)}
        self.assertEqual(totals, {"定位 A": "0（复用）", "定位 B": "0（复用）", "评审": "0（复用）", "地名翻译": "67"})
        self.click("历史运行")
        self.assertIn("仅重译地名", self.visible())
        self.translator.assert_called_once()

    def test_import_controls_explain_requests_without_starting_a_run(self):
        ui = self.ui
        self.assertFalse(ui.checkbox(key="enable_calibration").value)
        self.assertNotIn("高级设置", [e.label for e in [*ui.expander, *ui.status]])
        self.assertIn("复用历史预测", [e.label for e in ui.status])
        self.assertIn("定位提示词</span><b>V6", self.visible())
        self.assertIn("评审提示词</span><b>V9", self.visible())
        self.assertIn("每张通常 4 次请求", self.visible())
        self.assertIn("可能产生费用", self.visible())
        ui.radio(key="run_mode").set_value("单模型定位").run()
        self.assertNotIn("复用历史预测", [e.label for e in ui.status])
        self.assertIn("每张通常 1 次请求", self.visible())
        self.assertIn("适合快速试跑", self.visible())
        self.click("设置")
        self.assertFalse(ui.checkbox(key="blind_first").value)
        self.assertIn("隐藏模型答案", self.visible())
        self.invoke.assert_not_called()
        self.judge.assert_not_called()

    def test_credentials_and_restore(self):
        ui = self.ui
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            ui.run()
            self.assertTrue(next(b for b in ui.button if b.label == "开始融合").disabled)
            self.assertIn("OPENAI_API_KEY", ui.warning[0].value)
        ui.run()
        self.launch("开始融合")
        self.assertEqual((self.invoke.call_count, self.judge.call_count), (2, 2))
        original = ui.session_state["path"]
        self.assertIn("定位完成", [t.value for t in ui.title])
        self.assertIn("候选分歧 1", [b.label for b in ui.button])
        self.assertTrue(next(b for b in ui.button if b.label == "只看风险").disabled)
        self.click("查看依据")
        self.assertIn("结果 · 融合", self.visible())
        self.assertIn("两路候选对地点或层级的判断不同", self.visible())
        for text in ("里昂独立判断", "巴黎独立判断", "最终裁决依据", "可见街道", "疑似路标", "可见标志"):
            self.assertIn(text, self.visible())
        per_image = self.usage("本图 Token 用量")
        for cells in ("qwen3.6-plus</td><td>123</td><td>42", "kimi-k2.6</td><td>311</td><td>62",
                      "gpt-6.2-sol</td><td>200</td><td>160"):
            self.assertIn(cells, per_image)
        self.assertFalse(ui.slider)
        self.click("人工复核（可选）")
        next(r for r in ui.radio if r.label == "选择处理方式").set_value("未知").run()
        self.click("保存意见")
        self.assertEqual(restore(original)[0]["review_status"], "未知")
        self.assertEqual(ui.session_state["page"], "定位结果")
        self.click("评估准确率")
        self.assertEqual(self.usage("本批 Token 用量"), per_image.replace("本图", "本批"))
        answer = self.folder / "answers.csv"
        answer.write_text("image_name,country,city\nprivate.png,France,Lyon\n", "utf-8")
        ui.file_uploader[0].upload(answer.name, answer.read_bytes(), "text/csv").run()
        self.check()
        self.assertEqual(self.visible().count('class="metric-help"'), 10)
        self.assertIn("融合对比", [tab.label for tab in ui.tabs])
        comparison = next(d.value for d in ui.dataframe if {"方案", "城市准确率"} <= set(d.value))
        self.assertEqual(list(comparison["城市准确率"]), ["100.00% (1/1)", "0.00% (0/1)", "100.00% (1/1)"])
        self.assertEqual(ui.code[0].value, evaluate_report(original, answer).text)
        self.click("新建批次")
        with patch.dict(os.environ, OPENAI_API_KEY="", DASHSCOPE_API_KEY=""):
            ui.file_uploader[0].upload("download.xlsx", original.read_bytes(),
                                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
            self.assertFalse(ui.checkbox)
            self.assertNotIn("可能产生费用", self.visible())
            self.click("恢复本地记录")
            self.click("查看依据")
            self.assertIn("可见街道", self.visible())
        self.assertEqual((self.invoke.call_count, self.judge.call_count), (2, 2))

    def test_bad_fusion_configuration_keeps_local_preview(self):
        with patch.dict(os.environ, VLM_MODEL_A="", VLM_MODEL_B=""):
            self.ui.run()
            self.check()
            self.assertEqual(self.ui.selectbox(key="preview_name").value, "private.png")
            self.assertFalse(any(b.label == "开始融合" for b in self.ui.button))
            self.ui.radio(key="run_mode").set_value("单模型定位").run()
            self.assertTrue(any(b.label == "开始定位" for b in self.ui.button))
        self.invoke.assert_not_called()
        self.judge.assert_not_called()

    def test_screening_and_manual_review(self):
        self.risk = True
        self.launch("开始融合")
        ui = self.ui
        book = ui.session_state["path"]
        original = book.read_bytes()
        self.assertEqual(ui.button(key="risk-0").label, "城市依据不足")
        self.assertEqual(restore(book)[0]["review_status"], "待审核")
        self.click("只看风险")
        self.click("城市依据不足")
        self.assertIn("只能看清国家级道路标识", self.visible())
        self.assertFalse(any(b.key == "save-opinion" for b in ui.button))
        self.click("返回结果列表")
        self.click("显示全部")
        self.click("评估准确率")
        self.assertIn("疑似过度推断占比", self.visible())
        self.assertIn("导出评估报告", [b.label for b in ui.get("download_button")])
        self.assertFalse(ui.code or any("城市准确率" in d.value for d in ui.dataframe))
        self.assertTrue(any("国家 / 城市" in d.value for d in ui.dataframe))
        self.click("查看候选分歧 · 1")
        self.assertEqual(ui.session_state["result_filter"], "候选分歧")
        self.click("评估准确率")
        self.click("查看风险图片 · 1")
        self.assertEqual(book.read_bytes(), original)
        self.click("人工复核（可选）")
        next(r for r in ui.radio if r.label == "选择处理方式").set_value("确认首轮").run()
        self.click("保存意见")
        saved = restore(book)[0]
        self.assertEqual(saved["review_status"], "确认首轮")
        self.assertEqual(saved["risk_title"], "城市依据不足")
        self.assertEqual(saved["risk_reason"], "只能看清国家级道路标识")
        self.assertEqual(saved["reasoning"], "最终裁决依据")
        self.assertEqual(ui.session_state["page"], "定位结果")
        self.assertEqual(ui.button(key="risk-0").label, "城市依据不足")
        self.assertEqual((self.invoke.call_count, self.judge.call_count), (2, 2))

    def test_blind_and_reuse(self):
        self.refuse = True
        ui = self.ui
        self.click("设置")
        ui.checkbox(key="blind_first").check().run()
        self.click("返回")
        # 同一套定位提示词，先生成旧评审批次，再用当前评审复用两路候选。
        with patch("workbench.location.judge.VERSION", "a518d2c426ad"):
            self.launch("开始融合")
        self.assertFalse(any(b.label in ("导出 Excel", "评估准确率", "人工复核（可选）", "返回结果列表")
                             for b in ui.button))
        for name in ("nav1", "history-link", "settings-link"):
            self.assertTrue(ui.button(key=name).disabled)
        self.assertFalse(ui.get("download_button") or ui.selectbox or ui.dataframe)
        for clue in ("法国", "里昂", "巴黎", "路标线索", "最终裁决依据", "可见街道", "private.png", "输入 Token"):
            self.assertNotIn(clue, self.visible())
        ui.main.radio[-1].set_value("待定").run()
        self.click("提交并查看结果")
        self.click("设置")
        ui.checkbox(key="blind_first").uncheck().run()
        self.click("历史运行")
        self.assertIn("融合 V6", self.visible())
        self.assertIn("评审 V6", self.visible())
        self.click("新建批次")
        with patch.dict(os.environ, DASHSCOPE_API_KEY=""):
            ui.radio(key="run_mode").set_value("多模型融合").run()
            for key in ("reuse_a", "reuse_b"):
                ui.selectbox(key=key).select_index(1).run()
            self.assertIn("每张通常 2 次请求", self.visible())
            self.launch("开始融合")
        self.assertEqual((self.invoke.call_count, self.judge.call_count), (2, 4))
        self.assertFalse(restore(ui.session_state["path"])[0]["blind_level"])
        self.click("查看依据")
        self.assertIn("复用历史预测", self.visible())
        self.assertIn("评审提示词 V9", self.visible())
        table = self.usage("本图 Token 用量")
        self.assertEqual(table.count("<td>0（复用）</td>"), 4)
        self.assertIn("gpt-6.2-sol</td><td>200</td><td>160", table)

    def test_custom_judge_shows_tokens(self):
        with patch.dict(os.environ, JUDGE_MODEL="alternative-vlm", JUDGE_REASONING_EFFORT=""):
            self.ui.run()
            self.assertIn("alternative-vlm", self.visible())
            self.launch("开始融合")
            self.click("评估准确率")
            self.assertIn("alternative-vlm</td><td>200</td><td>160", self.usage("本批 Token 用量"))

    def test_single_and_enhancement_tokens(self):
        self.ui.radio(key="run_mode").set_value("单模型定位").run()
        self.launch("开始定位")
        self.click("查看依据")
        self.assertIn("qwen3.6-plus</td><td>123</td><td>42", self.usage("本图 Token 用量"))
        self.assertFalse(self.ui.slider)
        self.click("人工复核（可选）")
        self.assertIn("预览只在本机处理", self.visible())
        self.ui.slider[0].set_value(1.2).run()
        self.assertIn("可能产生费用", self.visible())
        self.ui.text_input[0].set_value("模拟增强").run()
        self.launch("使用当前图片重新识别")
        self.assertIn("qwen3.6-plus</td><td>246</td><td>84", self.usage("本图 Token 用量"))
        self.click("返回结果列表")
        self.click("评估准确率")
        self.assertIn("qwen3.6-plus</td><td>246</td><td>84", self.usage("本批 Token 用量"))
        self.judge.assert_not_called()

    def test_pick_single_model_for_new_run_and_enhancement(self):
        ui = self.ui
        ui.radio(key="run_mode").set_value("单模型定位").run()
        self.assertEqual(ui.selectbox(key="single_choice").options, ["qwen3.6-plus", "kimi-k2.6"])
        ui.selectbox(key="single_choice").set_value("kimi-k2.6").run()
        self.invoke.assert_not_called()
        self.launch("开始定位")
        path = ui.session_state["path"]
        self.assertEqual(restore(path)[0]["model"], "kimi-k2.6")
        self.assertEqual(json.loads(path.with_name("progress.json").read_text())["model"], "kimi-k2.6")
        self.click("查看依据")
        self.click("人工复核（可选）")
        ui.slider[0].set_value(1.2).run()
        ui.text_input[0].set_value("模拟增强").run()
        self.launch("使用当前图片重新识别")
        self.assertEqual(restore(path)[0]["retry_model"], "kimi-k2.6")
        self.assertEqual(os.environ["VLM_MODEL"], "qwen3.6-plus")
        self.assertEqual([call.args[0].model_name for call in self.invoke.call_args_list], ["kimi-k2.6"] * 2)
        self.judge.assert_not_called()

    def test_degraded_result(self):
        def only_a(client, *args, **kwargs):
            if client.model_name == "kimi-k2.6":
                raise ValueError("模拟接口故障")
            return self.predict(client)

        self.invoke.side_effect = only_a
        self.launch("开始融合")
        self.judge.assert_not_called()
        self.click("查看依据")
        self.assertIn("结果 · 降级至 A", self.visible())
        self.assertIn("需人工复核", self.ui.warning[0].value)
        self.assertIn("gpt-6.2-sol</td><td>0（未调用）</td><td>0（未调用）", self.usage("本图 Token 用量"))
