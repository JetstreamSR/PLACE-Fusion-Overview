"""离线检查按图、按方案对照的交互和数据边界。"""

import hashlib
import json
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from workbench.ui.analysis_viewer import image_groups


def _app():
    import streamlit as st
    from workbench.ui.analysis_viewer import image_viewer

    state = st.session_state
    if "detail" in state:
        st.button("返回", on_click=state.pop, args=("detail",))
        return
    state.chosen = image_viewer(state.rows, state.report, state.sources, state.batch, key="test",
                                names=state.get("names"), focus=state.pop("focus", None),
                                group=state.pop("group", None), on_detail=lambda i: state.update(detail=i))


def _prediction(city, reason, confidence):
    return dict(country="日本", city=city, reasoning=reason, confidence=confidence,
                evidence_details=json.dumps([dict(id=i, description=f"{reason}·{i}", bbox=[0, 0, 500, 500])
                                             for i in (1, 2)]))


class AnalysisViewerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        image = BytesIO()
        Image.new("RGB", (128, 80), "white").save(image, format="PNG")
        self.data = image.getvalue()
        self.sources = {f"img{i}.png": self.data for i in range(7)}
        self.rows, matches = [], []
        for i, name in enumerate(self.sources):
            audit = dict(decision="融合", observations={"scene": "港口"})
            result = _prediction("横滨市", "融合说明", 0.9)
            if i == 1:
                result.update(city="未知")
                audit.update(decision="仅国家")
            elif i == 2:
                result.update(country="未知", city="未知")
                audit.update(decision="拒答")
            elif i == 3:
                result.update(country="未知", city="未知", reasoning="技术失败 · 融合裁决两次返回均未通过校验")
                audit.update(decision="技术失败")
            self.rows.append(dict(result, image_name=name, image_sha256=hashlib.sha256(self.data).hexdigest(),
                                  fusion_a=json.dumps(dict(_prediction("横滨市", "候选甲", .8), city_original="横浜市")),
                                  fusion_b=json.dumps(_prediction("横滨市", "候选乙", .7)), fusion_audit=json.dumps(audit)))
            for label in ("定位 A", "定位 B", "融合"):
                city = "未匹配" if i in (0, 5) else "直接匹配"
                matches.append({"图片": name, "方案": label, "参考": "日本/横滨", "匹配理由": "同一城市",
                                "国家匹配": "直接匹配", "城市匹配": city})
        matches.append({"图片": "missing.png", "方案": "融合", "参考": "日本/东京", "匹配理由": "没有结果",
                        "国家匹配": "缺失预测", "城市匹配": "缺失预测"})
        self.report = SimpleNamespace(matches=matches, answers={"img0.png": {"分组": "反诈专项"}})
        self.rows.reverse()  # 预测与答案顺序不同

    def start(self, **kwargs):
        self.ui = chinese_ui(AppTest.from_function(_app, default_timeout=10))
        self.state = self.ui.session_state
        for k, v in dict(rows=self.rows, report=self.report, sources=self.sources, batch="one", **kwargs).items():
            self.state[k] = v
        self.ui.run()
        self.assertFalse(self.ui.exception)

    def click(self, key):
        self.ui.button(key="av-test-" + key).click().run()
        self.assertFalse(self.ui.exception)

    def visible(self):
        return "".join(s.proto.body for s in self.ui.get("html")) + "".join(s.value for s in self.ui.caption)

    def test_groups_partial_refusal_failure_and_no_truth(self):
        groups = image_groups(self.rows, self.report)
        self.assertEqual(groups["仅国家"], ["img1.png"])
        self.assertEqual(groups["完全拒答"], ["img2.png"])
        self.assertEqual(groups["技术失败"], ["img3.png"])
        self.assertEqual(groups["两路命中后未报城市"], ["img1.png", "img2.png"])
        self.assertEqual(groups["城市未匹配"], ["img0.png", "img5.png"])
        self.assertEqual(groups["反诈专项"], ["img0.png"])
        self.assertEqual(groups["缺失预测"], ["missing.png"])
        self.assertFalse(image_groups(self.rows, None)["城市未匹配"])

    def test_search_pages_focus_and_return_from_detail(self):
        self.start()
        self.click("next-page")
        self.assertEqual(self.state.chosen, "img5.png")
        self.click("thumb-6")
        self.assertEqual(self.state.chosen, "img6.png")
        self.ui.text_input[0].set_value("missing").run()
        self.assertEqual(self.state.chosen, "missing.png")
        self.assertFalse(any(b.key == "av-test-detail" for b in self.ui.button))
        self.state.group, self.state.focus = "城市未匹配", "img5.png"
        self.ui.run()
        self.assertEqual(self.state.chosen, "img5.png")
        self.assertTrue(self.ui.button(key="av-test-next").disabled)
        self.click("prev")
        self.assertEqual(self.state.chosen, "img0.png")
        self.ui.text_input[0].set_value("IMG5").run()
        self.click("detail")
        self.assertEqual(self.state.detail, 1)
        self.ui.button[0].click().run()
        self.assertEqual(self.ui.text_input[0].value, "IMG5")
        self.assertEqual(self.ui.selectbox[0].value, "城市未匹配")
        self.assertEqual(self.state.chosen, "img5.png")
        self.state.batch = "two"
        self.ui.run()
        self.assertEqual(self.state.chosen, "img0.png")
        self.ui.text_input[0].set_value("zzz").run()
        self.assertIsNone(self.state.chosen)
        self.click("reset")
        self.assertEqual(self.state.chosen, "img0.png")

    def test_model_and_box_switch_without_rescoring(self):
        self.start()
        self.assertIn("融合说明·1", self.visible())
        def choose(key, value):
            next(b for b in self.ui.get("button_group") if b.key == "av-test-" + key).set_value(value).run()
            self.assertFalse(self.ui.exception)
        choose("box", 2)
        self.assertIn("融合说明·2", self.visible())
        choose("role", "定位 A")
        self.assertIn("候选甲·1", self.visible())
        self.assertIn("横浜市", self.visible())
        choose("box", 0)
        self.assertNotIn("候选甲·1", self.visible())
        self.click("expand")
        self.assertEqual(self.ui.button(key="av-test-expand").label, "还原")
        choose("role", "定位 B")
        self.assertIn("候选乙·1", self.visible())
        self.state.focus = "img3.png"
        self.ui.run()
        self.assertIn("GPT 视觉盲审已完成", self.visible())
        self.assertIn("融合裁决两次返回均未通过校验", self.visible())

    def test_same_name_changed_bytes_no_preview_and_missing_rows(self):
        self.sources["img0.png"] = b"wrong"
        self.start(names=["img0.png", "missing.png"])
        self.assertTrue(any("同名图片内容已改变" in x.value for x in self.ui.info))
        self.assertFalse(self.ui.get("image"))
        self.click("next")
        self.assertEqual(self.state.chosen, "missing.png")
        self.assertIn("日本 / 东京", self.visible())

    def test_empty_and_external_upload_checks_both_digests(self):
        self.start(names=[])
        self.assertIsNone(self.state.chosen)
        self.assertTrue(self.ui.info)
        code = """import streamlit as st
from workbench.ui.analysis_viewer import image_viewer
s = st.session_state
s.chosen = image_viewer(s.rows, s.report, {}, 'external')
"""
        ui = chinese_ui(AppTest.from_string(code))
        ui.session_state["rows"] = [dict(image_name="img0.png", country="日本", city="横滨",
                                         confidence="0.8", reasoning="五列预测")]
        ui.session_state["report"] = None
        ui.run()
        self.assertFalse(ui.file_uploader)
        self.assertIn("五列预测", "".join(e.proto.body for e in ui.get("html")))
        ui.session_state["av-analysis-supplement"] = True
        ui.run()
        ui.file_uploader[0].upload("img0.png", self.data, "image/png").run()
        self.assertTrue(ui.get("image"))
        ui.session_state["rows"] = self.rows
        self.report.answers["img0.png"]["SHA-256"] = "f" * 64
        ui.session_state["report"] = self.report
        ui.session_state["av-analysis-supplement"] = False
        ui.run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.get("image"))
        self.assertTrue(any("同名图片内容已改变" in x.value for x in ui.info))
