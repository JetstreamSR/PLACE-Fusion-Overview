"""离线核对统计口径、适用范围与结果展示。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from evaluate import read_prediction_rows, read_tables
from workbench.evaluation.audit_summary import evidence_boxes, summarize
from workbench.evaluation.review import ARCHIVE, saved_ai_review
from workbench.common.sample_images import DATASET, prepare_example
from workbench.ui.ai_review import review_markdown

BOX = dict(id=1, description="街道标识", bbox=[10, 20, 100, 200])
CITY = dict(country="中国", city="北京")
PARTIAL = dict(country="中国", city="未知")
UNKNOWN = dict(country="未知", city="未知")
NONE = dict(level="不可定位", country="", city="", reason="信息不足")
COUNTRY = dict(level="仅国家", country="中国", city="", reason="没有城市线索")


def panel():
    import streamlit as st
    from workbench.ui.ai_review import review_panel
    review_panel(st.session_state.audit, key="test")


class AuditSummaryTest(unittest.TestCase):
    def test_sample_same_verdict_and_legacy_export(self):
        sample = Path(self.enterContext(TemporaryDirectory())) / "runs" / "demo-v9"
        prepare_example(sample, DATASET)
        records = {r["image_name"]: r for r in read_prediction_rows(sample / "results.xlsx")}
        answers = read_tables(DATASET / "answers.csv", prediction=False)[0]
        old = saved_ai_review(records, answers)
        data = json.loads(ARCHIVE.read_bytes())
        latest = summarize(records, data["blind"], data["evidence"], answers=answers)
        self.assertEqual(latest["metrics"], old["metrics"])
        self.assertEqual([(r["图片"], r["核对结果"]) for r in latest["blind"]],
                         [(r["图片"], r["核对结果"]) for r in old["blind"]])
        document = review_markdown(old)
        for phrase in ("1/2", "6/6", "148.jpg", "121.jpg", "128.jpg"):
            self.assertIn(phrase, document)

    def test_only_verified_refusals_count(self):
        records = dict(a=UNKNOWN, b=UNKNOWN, c=UNKNOWN, d=PARTIAL, e=PARTIAL, f=PARTIAL,
                       g=CITY, h=dict(UNKNOWN, reasoning="技术失败 · 解码失败"), i=UNKNOWN)
        blind = dict(a=NONE, b=COUNTRY, c=dict(COUNTRY, country="日本"), d=dict(COUNTRY, level="待定"),
                     e=dict(COUNTRY, level="城市级", city="北京市"), g=COUNTRY, h=NONE, i=NONE)
        answers = {n: CITY for n in records}
        answers["b"] = PARTIAL
        del answers["i"]
        report = summarize(records, blind, {}, answers=answers)
        self.assertEqual(report["blind_total"], 7)
        self.assertEqual([r["图片"] for r in report["blind"]], ["a", "b", "c", "d", "e", "i"])
        self.assertEqual([t[1:] for t in report["metrics"]], [(1, 2), (1, 2), (0, 0)])
        self.assertEqual(report["flags"], {"国家": 0, "城市": 0})
        self.assertIn("待复核 2 张", review_markdown(report))
        self.assertIn("未完成 1 张", review_markdown(report))

    def test_full_without_answers_and_after_adding_them(self):
        records = dict(a=PARTIAL, b=CITY, c=CITY, d=CITY, e=UNKNOWN)
        blind = dict(a=NONE, b=COUNTRY, c=NONE, d=dict(COUNTRY, country="日本"), e=NONE)
        first = summarize(records, blind, {}, full=True)
        self.assertTrue(all(total == 0 for _, _, total in first["metrics"]))
        self.assertEqual(first["flags"], {"国家": 2, "城市": 3})
        self.assertIn("疑似过度推断 4 张", review_markdown(first))
        final = summarize(records, blind, {}, answers={n: CITY for n in records}, full=True)
        self.assertEqual(final["flags"], {"国家": 2, "城市": 2})
        self.assertIn("疑似过度推断 3 张", review_markdown(final))
        self.assertIn("国家疑似过度推断", final["blind"][0]["核对结果"])
        self.assertEqual([v[1:] for v in final["metrics"]], [(1, 1), (2, 2), (0, 0)])

    def test_usable_evidence_coverage_and_safe_reports(self):
        invalid = [None, 1, "2", {}, dict(BOX, id=0), dict(BOX, id=False),
                   dict(BOX, id=7), dict(BOX, id=7), dict(BOX, id=8, description="  "),
                   dict(BOX, id=9, bbox=None), dict(BOX, id=10, bbox=[1, 2, 0, 100]),
                   dict(BOX, id=11, bbox=[False, 0, 10, 100]), dict(BOX, id=12, bbox=[1, 1, 1, 1500])]
        row = dict(CITY, evidence_details=json.dumps([BOX, *invalid]))
        self.assertEqual(evidence_boxes(row), [BOX])
        for v in (None, "[[", "{}", "null", "5"):
            self.assertFalse(evidence_boxes(dict(CITY, evidence_details=v)))
        fail = dict(row, reasoning="技术失败")
        self.assertFalse(evidence_boxes(fail))
        records = dict(a=row, b=row, c=row, d=row, e=fail)
        votes = {n: {"1": dict(label=v, reason="<b>物体|标牌</b>\n![图](x)")} for n, v in
                 zip("abce", ("支持", "矛盾", "无法确认", "支持"))}
        report = summarize(records, {}, votes)
        self.assertEqual(report["metrics"][-1][1:], (1, 3))
        self.assertEqual(report["frame_total"], 4)
        self.assertEqual(report["blind_total"], 0)
        text = review_markdown(report)
        self.assertIn("待核验 1 条", text)
        self.assertNotIn("<b>", text)
        self.assertNotIn("![图]", text)
        self.assertNotIn("## 拒答盲审", text)

    def test_panel_has_no_requests_and_handles_partial_and_empty_results(self):
        records = dict(a=PARTIAL, b=dict(CITY, evidence_details=json.dumps([BOX])))
        evidence = {"b": {"1": dict(label="支持", reason="字样吻合")}}
        with patch("socket.socket.connect", side_effect=AssertionError("禁止网络")):
            ui = chinese_ui(AppTest.from_function(panel, default_timeout=10))
            for report in (summarize(records, {}, {}), summarize(records, {}, evidence),
                           summarize(records, {"a": NONE, "b": COUNTRY}, evidence, full=True)):
                report["lines"].append("累计输入 12 Token")
                ui.session_state["audit"] = report
                ui.run()
                self.assertFalse(ui.error or ui.exception)
                self.assertIn("累计输入 12 Token", [v.value for v in ui.caption])
                self.assertIn("累计输入 12 Token", review_markdown(report))
            self.assertIn("全量盲审", ui.segmented_control[0].options)
            self.assertIn("疑似过度推断", ui.dataframe[0].value["核对结果"].iloc[0])
