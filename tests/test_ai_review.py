"""只读核对随包样例、隔离规则、地名线索与离线展示。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from evaluate import evaluate_report, read_prediction_rows, read_tables, refusal_report
from tests import copy_workbench
from workbench.evaluation.review import ARCHIVE, saved_ai_review
from workbench.common.sample_images import DATASET, prepare_example
from predict import restore, workbook_bytes
from workbench.ui.analysis_viewer import image_groups
from workbench.ui.places import FINE, fine_places, place_card

TRUTH = DATASET / "answers.csv"


class AIReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sample = Path(cls.enterClassContext(TemporaryDirectory())) / "runs" / "demo-v9"
        prepare_example(sample, DATASET)
        cls.pred = sample / "results.xlsx"
        cls.standard = sample / "predictions.xlsx"
        cls.standard.write_bytes(workbook_bytes(restore(cls.pred), standard_only=True))
        cls.data = {r["image_name"]: r for r in read_prediction_rows(cls.pred)}
        cls.answers = read_tables(TRUTH, prediction=False)[0]

    def test_independent_of_manual_review_and_scoring(self):
        report = evaluate_report(self.pred, TRUTH)
        self.assertFalse(report.refusal_lines)
        self.assertIn("已核验 0/6", report.text)
        self.assertIn("人工合理拒答比例未测", report.text)
        self.assertEqual(report.metrics, evaluate_report(self.standard, TRUTH).metrics)
        audit = report.ai_review
        self.assertEqual([(n,d) for _,n,d in audit["metrics"]], [(1,1), (1,2), (6,6)])
        self.assertEqual(len(audit["frames"]), 6)
        self.assertEqual(len(audit["blind"]), 2)
        # 用已有人工计分器校验相同口径，使用内存副本，不写回。
        archive = json.loads(ARCHIVE.read_bytes())
        rows = {n:dict(r) for n,r in self.data.items()}
        for n, vote in archive["blind"].items():
            rows[n].update(blind_level=vote["level"], blind_country=vote["country"], blind_city=vote["city"])
        lines, labels = refusal_report(rows, self.answers)
        self.assertEqual(labels, {r["图片"]:r["核对结果"] for r in audit["blind"]})
        self.assertIn("1/2", lines[-1])
        self.assertFalse(any(r["blind_level"] for r in self.data.values()))

    def test_different_inputs_never_inherit_results(self):
        self.assertIsNone(saved_ai_review({}))
        first = next(iter(self.data))
        self.assertIsNone(saved_ai_review(self.data, {**self.answers, first: {"country":"甲","city":"乙"}}))
        for key in ("image_sha256", "country", "city", "evidence_details", "reasoning"):
            changed = {**self.data, first: {**self.data[first],key:"已修改"}}
            self.assertIsNone(saved_ai_review(changed))
        self.assertIsNone(evaluate_report(self.standard, TRUTH).ai_review)
        self.assertIsNotNone(saved_ai_review(dict(reversed(self.data.items()))))

    def test_detail_labels_and_filter(self):
        self.assertEqual(len(image_groups(list(self.data.values()), None)[FINE]),1)
        self.assertIn("Sekupang",place_card(self.data["148.jpg"]))
        self.assertFalse(fine_places(self.data["128.jpg"]))
        self.assertIn("候选线索",place_card(json.loads(self.data["148.jpg"]["fusion_b"]),candidate=True))
        self.assertNotIn("<img",place_card(dict(city="北京", geo_locality="<img>")))

    def test_upload_without_network(self):
        with TemporaryDirectory() as folder, patch("socket.socket.connect",side_effect=AssertionError("禁止网络")):
            ui = chinese_ui(AppTest.from_file(copy_workbench(Path(folder)),default_timeout=20)).run()
            ui.session_state["local_only"] = True
            next(b for b in ui.button if b.label=="评估已有预测文件").click().run()
            ui.file_uploader[0].upload(self.pred.name,self.pred.read_bytes(),"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
            ui.file_uploader[1].upload(TRUTH.name,TRUTH.read_bytes(),"text/csv").run()
            self.assertFalse(ui.error or ui.exception)
            ui.text_input(key="av-analysis-query").set_value("148.jpg").run()
            self.assertIn("Sekupang","".join(e.proto.body for e in ui.get("html")))
            ui.session_state["evaluation_tabs"]="可定位性与风险"
            ui.run()
            self.assertFalse(ui.error or ui.exception)
            self.assertIn("6/6","".join(e.proto.body for e in ui.get("html")))
            self.assertIn("下载 AI 辅助审核报告",[b.label for b in ui.get("download_button")])
