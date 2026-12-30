"""在解压目录的临时副本检查随包批次，隔离人工意见、真实历史和模型。"""

import json
import os
import shutil
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from evaluate import read_prediction_rows, read_tables
from predict import STANDARD
from tests import copy_workbench
from workbench.common import sample_images
from workbench.common.run_history import list_runs, read_run
from workbench.common.sample_images import DATASET, EXAMPLE
from workbench.evaluation import audit, review, smart_match
from workbench.evaluation.calibration import check_profile, fit
from workbench.ui import history_demo
from workbench.ui.analysis_viewer import _source


PROJECT = Path(__file__).resolve().parents[1]


class HistoryDemoTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.before = self.snapshot()
        self.example = self.root / "runs" / EXAMPLE.name
        self.dataset = self.root / DATASET.name
        shutil.copytree(DATASET, self.dataset)
        # app.py 在临时目录执行，导入的模块仍可能持有开发目录的绝对路径。
        # 一并重定向工作簿、离线审核和地名判定。
        for module in (sample_images, history_demo, smart_match, review, audit):
            for key, path in list(vars(module).items()):
                if isinstance(path, Path) and (path.is_relative_to(EXAMPLE) or path.is_relative_to(DATASET)):
                    self.enterContext(patch.object(module, key, self.root / path.relative_to(PROJECT)))
        self.assertEqual(history_demo.EXAMPLE, self.example)
        self.assertEqual(history_demo.TABLE, self.example / "results.xlsx")
        self.assertEqual(history_demo.ANSWERS, self.dataset / "answers.csv")
        self.assertEqual(history_demo.IMAGES, self.dataset / "images")
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="", DASHSCOPE_API_KEY="", GEO_TRACE="0"))
        for target in ("socket.socket.connect", "subprocess.run", "workbench.common.codex_gpt.check_login",
                       "workbench.evaluation.smart_match.resolve", "workbench.evaluation.audit.Plan.run",
                       "workbench.common.run_history.create_run", "workbench.ui.run_monitor.start"):
            guard = self.enterContext(patch(target, side_effect=AssertionError(target)))
            self.addCleanup(guard.assert_not_called)
        self.app = copy_workbench(self.root)
        self.reopen()
        self.assertFalse(self.example.exists())
        history_demo.ensure_example(self.root / "runs")

    def reopen(self):
        self.ui = chinese_ui(AppTest.from_file(self.app, default_timeout=25)).run()
        self.assertFalse(self.ui.error or self.ui.exception, (self.ui.error, self.ui.exception))

    def snapshot(self):
        return {p: sha256(p.read_bytes()).hexdigest() for folder in (EXAMPLE, DATASET) for p in folder.rglob("*")
                if p.is_file() and not p.name.startswith(".")}

    def tearDown(self):
        self.assertEqual(self.snapshot(), self.before)
        records, errors = list_runs(self.root / "runs")
        self.assertEqual(errors, [])
        self.assertEqual([record.folder for record in records], [self.example])

    def click(self, label):
        buttons = [b for b in self.ui.button if b.label == label]
        self.assertEqual(len(buttons), 1, label)
        buttons[0].click().run()
        self.assertFalse(self.ui.error or self.ui.exception, (self.ui.error, self.ui.exception))

    def check_scores(self, saved=True):
        text = "\n".join(item.value for item in self.ui.code)
        self.assertRegex(text, r"Country Accuracy\s+66\.67% \(2/3\)")
        self.assertRegex(text, r"City Accuracy\s+33\.33% \(1/3\)")
        self.assertEqual("V9 demo" in text, saved)

    def test_direct_demo_is_bilingual_and_leaves_the_workbook_untouched(self):
        workbook = history_demo.TABLE.read_bytes()
        ui = AppTest.from_file(self.app, default_timeout=25).run()
        ui.button(key="demo-start").click().run()
        self.assertFalse(ui.error or ui.exception)
        self.assertIn("Demo", ui.title[0].value)
        self.assertIn("The fixed sign reads", "".join(e.proto.body for e in ui.get("html")))
        ui.button(key="av-demo-thumb-1").click().run()
        self.assertIn("Both models suggest Malaysia", "".join(e.proto.body for e in ui.get("html")))
        ui.button(key="switch-language").click().run()
        self.assertIn("示例", ui.title[0].value)
        self.assertIn("两路国家判断均为", "".join(e.proto.body for e in ui.get("html")))
        self.assertEqual(ui.session_state["av-demo-name"], "128.jpg")
        ui.button(key="switch-language").click().run()
        self.assertEqual(ui.session_state["av-demo-name"], "128.jpg")
        self.assertIn("Both models suggest Malaysia", "".join(e.proto.body for e in ui.get("html")))
        self.assertEqual(history_demo.TABLE.read_bytes(), workbook)

    def test_demo_scores_and_saved_ai_review(self):
        ui = self.ui
        self.click("历史运行")
        self.click("打开示例")
        self.check_scores()
        self.assertEqual(ui.session_state["av-demo-name"], "148.jpg")
        self.assertTrue(ui.get("image"))
        box = next(b for b in ui.get("button_group") if b.key == "av-demo-box")
        box.set_value(2).run()
        self.assertIn("证据 2", "".join(e.proto.body for e in ui.get("html")))
        self.assertTrue(ui.get("image"))
        for local in (True, False):
            next(c for c in ui.checkbox if c.label == "仅看本地评分").set_value(local).run()
            self.check_scores(not local)
        ui.session_state["demo-tabs"] = "AI 辅助审核"
        ui.run()
        self.assertFalse(ui.error or ui.exception)
        self.assertIn("6/6", "".join(e.proto.body for e in ui.get("html")))
        self.assertRegex("".join(e.value for e in ui.markdown), r"2\s*张")
        self.assertFalse({"开始 AI 审核", "继续 AI 审核", "重新匹配", "确认调用"} & {b.label for b in ui.button})
        self.click("返回历史运行")
        self.assertEqual(sum(b.label == "打开示例" for b in ui.button), 1)
        self.assertNotIn("rows", ui.session_state)

    def test_demo_tabs_and_local_lock(self):
        ui = self.ui
        ui.session_state["local_only"] = True
        self.click("历史运行")
        self.click("打开示例")
        self.check_scores(False)
        self.assertNotIn("仅看本地评分", [c.label for c in ui.checkbox])
        for tab in ("融合对比", "可定位性与风险", "置信度校准", "错误案例分析"):
            ui.session_state["demo-tabs"] = tab
            ui.run()
            self.assertFalse(ui.error or ui.exception, (tab, ui.error, ui.exception))
            self.assertNotIn("确认调用", [b.label for b in ui.button])
            self.assertNotIn("分析方式", [r.label for r in ui.radio])
        self.click("看图对照")
        self.assertTrue(ui.get("image"))
        self.check_scores(False)

    def test_all_pictures_are_bound_to_the_batch_and_excluded_from_recalibration(self):
        run = read_run(self.example)
        self.assertEqual(run.remaining, 0)
        self.assertEqual(run.plan["completed"], 3)
        self.assertTrue(all(not Path(item["path"]).is_absolute() for item in run.plan["images"].values()))
        rows = read_prediction_rows(run.path)
        indexed = {r["image_name"]: dict(r) for r in rows}
        self.assertTrue(history_demo.matches_dataset(indexed))
        indexed["148.jpg"]["image_sha256"] = "0" * 64
        self.assertFalse(history_demo.matches_dataset(indexed))
        photos = {p.name: p for p in (self.dataset / "images").glob("*.jpg")}
        self.assertEqual({name: p.resolve() for name, p in run.sources(verify=True).items()},
                         {name: p.resolve() for name, p in photos.items()})
        self.assertEqual(set(photos), {r["image_name"] for r in rows})
        self.assertEqual(len(photos), 3)
        self.assertEqual(sum(len(json.loads(r["evidence_details"] or "[]")) for r in rows), 6)
        hashes = []
        for row in rows:
            photo = photos[row["image_name"]]
            with Image.open(photo) as image:
                self.assertFalse(image.getexif())
            digest = sha256(_source(photo, row)).hexdigest()
            hashes.append(digest)
            self.assertTrue(sample_images.same_image(digest.upper(), row["image_sha256"]))
            for candidate in ("fusion_a", "fusion_b"):
                self.assertEqual(json.loads(row[candidate])["image_sha256"], digest)
        with self.assertRaises(ValueError):
            _source(photos[rows[0]["image_name"]], rows[1])
        labels = read_tables(history_demo.ANSWERS, prediction=False)[0]
        profile = fit(run.rows, labels)
        with self.assertRaisesRegex(ValueError, "缺少可用校准参数"):
            check_profile(profile, profile["signature"], hashes)
        # Add a mixed synthetic group to make the overlap guard reachable.
        extra = [dict(run.rows[0], image_name=f"synthetic-{i}", image_sha256=f"{i:064x}") for i in range(10)]
        for i, row in enumerate(extra):
            labels[row["image_name"]] = dict(country=row["country"], city=row["city"] if i else "巴黎")
        profile = fit(run.rows + extra, labels)
        with self.assertRaisesRegex(ValueError, "3 张原图与校准集重合"):
            check_profile(profile, profile["signature"], hashes)

    def test_review_is_saved_without_changing_predictions_or_archived_scores(self):
        def predictions():
            return [tuple(row[k] for k in STANDARD) for row in read_run(self.example).rows]

        original = predictions()
        self.click("历史运行")
        self.click("人工复核")
        self.assertEqual(self.ui.session_state["path"], self.example / "results.xlsx")
        next(r for r in self.ui.radio if r.label == "选择处理方式").set_value("确认首轮").run()
        note = "临时目录的复核意见"
        next(t for t in self.ui.text_area if t.label == "备注（选填）").set_value(note)
        self.ui.button(key="save-opinion").click().run()
        self.assertFalse(self.ui.error or self.ui.exception, (self.ui.error, self.ui.exception))
        self.assertEqual(predictions(), original)
        self.reopen()
        self.click("历史运行")
        self.click("查看结果")
        saved = [r for r in self.ui.session_state["rows"] if r.get("review_comment") == note]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["review_status"], "确认首轮")
        self.assertTrue(saved[0]["review_time"])
        self.reopen()
        self.click("历史运行")
        self.click("打开示例")
        self.check_scores()
        self.ui.session_state["demo-tabs"] = "AI 辅助审核"
        self.ui.run()
        self.assertIn("6/6", "".join(e.proto.body for e in self.ui.get("html")))

    def test_correct_selected_image_then_verify_first_pass(self):
        self.click("历史运行")
        self.click("打开示例")
        self.click("人工复核")
        ui = self.ui
        next(r for r in ui.radio if r.label == "选择处理方式").set_value("修正").run()
        next(t for t in ui.text_input if t.label == "修正国家").set_value("缅甸")
        next(t for t in ui.text_input if t.label == "修正城市").set_value("临时修正")
        ui.button(key="save-opinion").click().run()
        self.assertFalse(ui.error or ui.exception, (ui.error, ui.exception))
        row = next(r for r in read_run(self.example).rows if r["image_name"] == "148.jpg")
        self.assertEqual(row["review_city"], "临时修正")
        self.assertNotEqual(row["city"], row["review_city"])
        report, rows, _ = history_demo.load_example(False)
        self.assertEqual(report.metrics["城市准确率"], "33.33% (1/3)")
        rows[0]["reasoning"] = "改动首轮证据后不得复用"
        self.assertIsNone(smart_match.sample_matches("changed", sha256(history_demo.ANSWERS.read_bytes()).hexdigest(),
                                                     report.pending_pairs, rows=rows))

    def test_manual_blind_review_is_saved_independently(self):
        self.click("历史运行")
        self.click("拒答盲审")
        self.assertEqual(self.ui.session_state["path"], self.example / "results.xlsx")
        self.assertFalse(self.ui.file_uploader or self.ui.get("download_button"))
        next(r for r in self.ui.radio if r.label == "只看这张图，能确定到哪一级？").set_value("待定").run()
        self.click("提交并继续")
        rows = read_run(self.example).rows
        saved = [r for r in rows if r.get("blind_time")]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["blind_level"], "待定")
        self.assertFalse(saved[0].get("review_time"))
        self.reopen()
        self.click("历史运行")
        self.assertTrue(next(b for b in self.ui.button if b.label == "打开示例").disabled)
        self.click("继续盲审")
        self.assertFalse(self.ui.file_uploader or self.ui.get("download_button"))

    def test_opening_demo_preserves_current_batch(self):
        current = dict(path=self.root / "user.xlsx", sources={"mine.jpg": b"local"},
                       rows=[dict(image_name="mine.jpg", country="法国", city="巴黎")])
        for key, value in deepcopy(current).items():
            self.ui.session_state[key] = value
        self.click("历史运行")
        self.click("打开示例")
        self.check_scores()
        self.click("返回历史运行")
        for key, value in current.items():
            self.assertEqual(self.ui.session_state[key], value)
