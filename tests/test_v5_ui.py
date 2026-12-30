"""用模拟回复走通译名展示、独立复核和离线评估。"""

import hashlib
import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpyxl import Workbook
from PIL import Image
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from tests import copy_workbench
from workbench.location import translate
from workbench.location.judge import Judge
from predict import DETAILS, STANDARD
from workbench.location.vlm import V5_VERSION, ChatOpenAI


class V5UITest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch.dict(os.environ, DASHSCOPE_API_KEY="offline", OPENAI_API_KEY="offline",
                                     DASHSCOPE_BASE_URL="https://example.invalid/v1", GEO_TRACE="0",
                                     VLM_MODEL="model-a", VLM_MODEL_A="model-a", VLM_MODEL_B="model-b",
                                     GPT_BACKEND="api", JUDGE_MODEL="test-judge", GEO_TRANSLATE_MODEL="old-translator"))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        copy_workbench(root)
        self.image = root / "sample.jpg"
        Image.new("RGB", (120, 95), "gray").save(self.image)
        self.enterContext(patch.object(translate, "CACHE", root / "names.sqlite3"))
        prediction = dict(country="France", city="Marseille", district="Belsunce",
                          confidence=.8, reasoning="示例路牌", evidence=[dict(description="路牌", bbox=[0, 0, 999, 999])])
        self.prediction = self.enterContext(patch.object(ChatOpenAI, "invoke", return_value=SimpleNamespace(
            content=json.dumps(prediction), usage_metadata={}, response_metadata={})))
        translated = dict(id=1, country=["法国"], city=["马赛", "马塞"], geo_district=["贝尔桑斯"])
        self.translator = self.enterContext(patch.object(translate, "_request", return_value=(
            json.dumps(dict(places=[translated])), 88, 44)))
        self.ui = chinese_ui(AppTest.from_file(root / "app.py", default_timeout=15)).run()
        self.ui.text_input[0].set_value(str(root)).run()
        self.click("读取图片")

    def click(self, label):
        next(b for b in self.ui.button if b.label == label).click().run()
        self.assertFalse(self.ui.exception or self.ui.error, (self.ui.exception, self.ui.error))

    def launch(self, label):
        services = (self.prediction, self.translator)
        before = [service.call_count for service in services]
        self.click(label)
        self.assertEqual([service.call_count for service in services], before)
        self.click("确认调用")

    def visible(self):
        return " ".join([e.value for kind in ("caption", "text", "warning", "markdown") for e in self.ui.get(kind)]
                        + [e.proto.body for e in self.ui.get("html")])

    def test_smart_match_survives_detail_without_changing_predictions(self):
        ui = self.ui
        ui.radio(key="run_mode").set_value("单模型定位").run()
        self.launch("开始定位")
        file = ui.session_state["path"]
        saved = file.read_bytes()
        self.click("历史运行")
        self.click("查看结果")
        self.click("评估准确率")
        labels = "image_name,country,city\nsample.jpg,法国,马塞\n".encode()
        decision = dict(country="相同", city="相同", reason="马塞和马赛是同一城市的不同译名。")
        usage = dict(input_tokens=40, output_tokens=12, requested=1, cached=0, failed=0)
        downloads = {}
        download = DeltaGenerator.download_button

        def capture(widget, label, data, file_name, **kwargs):
            downloads[file_name] = data
            return download(widget, label, data, file_name, **kwargs)

        self.enterContext(patch.object(DeltaGenerator, "download_button", capture))
        pair = ("法国", "马赛", "法国", "马塞", "France", "Marseille", (), ("马塞",))
        with patch("workbench.evaluation.smart_match.resolve", return_value=({pair: decision}, usage)) as match:
            ui.file_uploader[0].upload("answers.csv", labels, "text/csv").run()
            match.assert_not_called()
            self.assertIn("城市未匹配 1 张", self.visible())
            self.assertEqual(next(r for r in ui.radio if r.label == "匹配调用方式").value, "OpenAI API")
            self.click("开始智能匹配")
            match.assert_not_called()
            self.click("确认调用")
            self.assertEqual(match.call_args.args[0], [pair])
            self.assertEqual(match.call_args.args[1]["backend"], "api")
            self.assertIn("新请求 1 组", self.visible())
            self.assertIn("城市 智能匹配", self.visible())
            self.assertIn(decision["reason"], downloads["evaluation.txt"])
            self.assertEqual(downloads["evaluation.txt"], ui.code[0].value)
            self.assertIn("智能地名匹配", downloads["error_report.md"])
            matched = downloads.copy()
            downloads.clear()
            ui.button(key="compare-0").click().run()
            self.click("返回结果评估")
            self.assertIn(decision["reason"], self.visible())
            self.assertIn("城市命中 1 张", self.visible())
            self.assertEqual(downloads, matched)
            self.click("恢复本地评分")
            self.assertIn("城市未匹配 1 张", self.visible())
            self.assertNotIn(decision["reason"], self.visible())
            self.assertNotIn(decision["reason"], downloads["evaluation.txt"])
            self.click("查看智能评分")
            self.assertEqual(downloads, matched)
            match.assert_called_once()
        self.assertEqual(file.read_bytes(), saved)

    def test_names_box_and_alias_scoring(self):
        self.ui.session_state["local_only"] = True
        ui = self.ui
        ui.radio(key="run_mode").set_value("单模型定位").run()
        self.launch("开始定位")
        self.assertIn("法国 / 马赛", self.visible())
        self.assertIn("France / Marseille", self.visible())
        self.assertNotIn("马塞", self.visible())
        original = ui.session_state["path"].read_bytes()
        self.click("导出 Excel")
        self.assertIn("results.xlsx", self.visible())
        self.assertEqual([b.label for b in ui.get("download_button")], ["下载 Excel"])
        next(r for r in ui.radio if r.label == "选择导出内容").set_value("标准五列 · 提交结果").run()
        self.assertIn("predictions.xlsx", self.visible())
        self.assertEqual([b.label for b in ui.get("download_button")], ["下载 Excel"])
        self.click("取消")
        self.assertEqual(original, ui.session_state["path"].read_bytes())
        self.click("证据框过大 1")
        self.click("查看依据")
        self.assertIn("单模型原始描述", self.visible())
        self.assertNotIn("评审核验说明", self.visible())
        for text in ("城市别名 · 马塞", "地名翻译 · 成功", "贝尔桑斯", "Belsunce",
                     "test-judge</td><td>88</td><td>44", "超过 90%"):
            self.assertIn(text, self.visible())
        self.click("评估准确率")
        labels = "image_name,country,city\nsample.jpg,法国,马塞\n".encode()
        ui.file_uploader[0].upload("answers.csv", labels, "text/csv").run()
        self.assertFalse(ui.error or ui.exception)
        self.assertIn("含别名　100.00% (1/1)", self.visible())
        self.assertIn("0.00% (0/1)", self.visible())
        table = next(d.value for d in ui.dataframe if "城市匹配" in d.value)
        self.assertEqual(table["城市匹配"].tolist(), ["别名匹配"])
        ui.selectbox(key="comparison_filter").set_value("城市未匹配").run()
        ui.button(key="compare-0").click().run()
        self.assertEqual(ui.session_state["detail_index"], 0)
        self.click("返回结果评估")
        self.assertEqual(ui.selectbox(key="comparison_filter").value, "城市未匹配")
        self.assertIn("含别名　100.00% (1/1)", self.visible())
        self.click("查看证据框过大 · 1")
        self.assertEqual(ui.session_state["result_filter"], "证据框过大")
        self.translator.assert_called_once()
        self.prediction.assert_called_once()

    def test_fused_evidence_source_and_comparison(self):
        ui = self.ui
        refs = ("E1", "E2")
        visual = dict(scene="街道", observations=[dict(ref=r, observation=f"标牌{r}") for r in refs])
        decision = dict(level="城市级", candidate="A", selected=["E2", "E1"], confidence=.8,
                        supplement_country=None, country_clue=None, district_ref=None, locality_ref=None, risk_code="none",
                        risk_reason="无", reasoning="两处标牌",
                        reviews=[dict(ref=r, quote=None, verdict="支持", reason=f"可读文字{r}") for r in refs])
        with patch.object(Judge, "request", side_effect=[(json.dumps(data), {}) for data in (visual, decision)]):
            self.launch("开始融合")
        self.click("查看依据")
        self.assertIn("证据 1 · 评审核验说明 · E2", self.visible())
        self.assertEqual(ui.text[0].value, "可读文字E2")
        self.assertIn("原始描述 · 路牌", ui.text[1].value)
        self.assertEqual(ui.text[2].value, "匿名逐框观察 · 标牌E2")
        next(r for r in ui.radio if r.label == "核对证据框").set_value(2).run()
        self.assertIn("匿名逐框观察 · 标牌E1", self.visible())
        self.assertNotIn("匿名逐框观察 · 标牌E2", self.visible())
        self.click("人工复核（可选）")
        self.assertIn("证据 1 · 评审核验说明 · E2", self.visible())
        self.assertEqual([r.value for r in ui.radio if "是否与画面相符" in r.label], ["待核验"] * 2)

        # 只替换测试会话的副本，不写回工作簿。记录缺失或版本不匹配时不得标为核验说明。
        row = ui.session_state["rows"][0]
        audit = json.loads(row["fusion_audit"])
        raw = json.loads(row["fusion_a"])["evidence_details"]
        for fields, expected in [
            (dict(fusion_audit=json.dumps(dict(audit, reviews=[]))), "缺少匹配的核验记录"),
            (dict(prompt_version=V5_VERSION, evidence_details=raw), "历史候选原始描述"),
            (dict(fusion_audit=json.dumps(dict(audit, decision="降级至 A", selected=[], reviews=[])), evidence_details=raw),
             "降级至 A · 单模型原始描述"),
        ]:
            ui.session_state["rows"] = [dict(row, **fields)]
            ui.run()
            self.assertFalse(ui.exception or ui.error, (expected, [error.value for error in ui.error]))
            self.assertIn(expected, self.visible())
            self.assertNotIn("评审核验说明", self.visible())

    def test_refused_fusion_keeps_candidates(self):
        self.click("设置")
        self.ui.checkbox(key="blind_first").check().run()
        self.click("返回")
        refs = ("E1", "E2")
        visual = dict(scene="街道", observations=[dict(ref=r, observation="路牌") for r in refs])
        decision = dict(level="不可定位", candidate="无", selected=[], confidence=.1,
                        supplement_country=None, country_clue=None, district_ref=None, locality_ref=None, risk_code="none",
                        risk_reason="无", reasoning="地名看不清",
                        reviews=[dict(ref=r, quote=None, verdict="无法确认", reason="模糊") for r in refs])
        with patch.object(Judge, "request", side_effect=[(json.dumps(data), {}) for data in (visual, decision)]):
            self.launch("开始融合")
        for clue in ("France", "Marseille", "马赛", "马塞", "test-judge", "地名翻译", "疑似过度拒答"):
            self.assertNotIn(clue, self.visible())
        self.assertFalse(self.ui.get("download_button"))
        self.ui.main.radio[-1].set_value("待定").run()
        self.click("提交并查看结果")
        self.click("返回结果列表")
        self.click("疑似过度拒答 1")
        self.click("查看依据")
        self.assertIn("未知 / 未知", self.visible())
        self.assertIn("两路候选给出同一国家和城市", self.visible())
        for text in ("法国 / 马赛", "France / Marseille", "城市别名 · 马塞"):
            self.assertEqual(self.visible().count(text), 2)
        self.click("评估准确率")
        self.click("查看疑似过度拒答 · 1")
        self.translator.assert_called_once()
        self.assertEqual(self.prediction.call_count, 2)

    def test_legacy_workbook_only_displays_saved_names(self):
        row = dict(image_name=self.image.name, image_sha256=hashlib.sha256(self.image.read_bytes()).hexdigest(),
                   model="old-model", prompt_version="348603de2257", country="法国", city="马赛",
                   reasoning="原视觉依据", confidence=.8, evidence_details="[]", review_status="待审核",
                   retry_status="未执行")
        book, data = Workbook(), BytesIO()
        book.active.title = "标准结果"
        for sheet, header in ((book.active, STANDARD), (book.create_sheet("完整记录"), DETAILS[:47])):
            sheet.append(header)
            sheet.append([row.get(k) for k in header])
        book.save(data)
        self.ui.file_uploader[0].upload("old.xlsx", data.getvalue(),
                                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
        self.click("恢复本地记录")
        self.click("查看依据")
        self.assertIn("法国 / 马赛", self.visible())
        self.assertIn("原视觉依据", self.visible())
        self.assertNotIn("原名 ·", self.visible())
        self.assertNotIn("地名翻译", self.visible())
        self.prediction.assert_not_called()
        self.translator.assert_not_called()

    def test_enhancement_after_translation_failure(self):
        self.ui.radio(key="run_mode").set_value("单模型定位").run()
        self.translator.side_effect = ValueError("模拟翻译故障")
        self.launch("开始定位")
        self.assertIn("France / Marseille", self.visible())
        self.assertIn("翻译失败", self.visible())
        self.click("查看依据")
        self.click("人工复核（可选）")
        self.ui.slider[0].set_value(1.2).run()
        self.assertIn("翻译沿用原批次的 OpenAI API", self.visible())
        self.ui.text_input[0].set_value("模拟增强").run()
        self.translator.side_effect = None
        self.launch("使用当前图片重新识别")
        self.assertIn("地名翻译 · 失败", self.visible())
        self.assertIn("地名翻译 · 成功", self.visible())
        self.assertIn("城市别名 · 马塞", self.visible())
        self.assertEqual(self.ui.session_state["rows"][0]["city"], "Marseille")
        self.assertEqual(self.ui.session_state["rows"][0]["retry_translation_backend"], "api")
        self.assertEqual(self.ui.session_state["rows"][0]["retry_translation_model"], "test-judge")
