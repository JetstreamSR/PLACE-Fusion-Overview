"""在临时目录里模拟扩充图片集，验证完整结果复用与原有候选复用互不干扰。"""

import json
import os
import unittest
from unittest.mock import patch

from PIL import Image

from calibrate import profile_bytes
from workbench.evaluation.calibration import FIT_STATUS, fit, read_metadata
from predict import restore, save_results
from workbench.common.run_history import create_run, read_run, write_progress
from tests import test_fusion_ui


class FullReuseUITest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, GPT_BACKEND="api", PYTHON_DOTENV_DISABLED="1"))
        # 只复用隔离的工作台和模拟服务，不继承原测试用例。
        self.app = test_fusion_ui.FusionUITest()
        self.addCleanup(self.app.doCleanups)
        self.app.setUp()
        self.ui = self.app.ui

    def prepare_source(self, *, refused=False):
        self.app.refuse = refused
        self.app.launch("开始融合")
        self.source = self.ui.session_state["path"]
        if refused:
            old, = restore(self.source)
            old.update(blind_level="不可定位", review_comment="看不清路标")
            save_results([old], self.source)
        self.original = self.source.read_bytes()
        self.app.invoke.reset_mock()
        self.app.judge.reset_mock()

    def choose_full(self, profile=None, choice=None):
        self.app.click("新建批次")
        self.app.click("读取图片")
        mode = self.ui.radio(key="reuse_mode")
        self.assertEqual(mode.value, "仅复用独立预测")
        mode.set_value("复用完整结果").run()
        if profile:
            self.ui.file_uploader(key="new-fusion-calibration").upload(
                "params.json", profile_bytes(profile), "application/json").run()
            self.ui.checkbox(key="enable_calibration").check().run()
        self.select_source(choice or self.source)

    def select_source(self, path):
        source = self.ui.selectbox(key="reuse_source")
        self.assertEqual(source.label, "来源批次")
        index, = [i for i, name in enumerate(source.options) if path.parent.name in name]
        source.select_index(index).run()
        self.app.check()
        self.app.invoke.assert_not_called()
        self.app.judge.assert_not_called()

    def new_results(self):
        self.assertEqual(self.source.read_bytes(), self.original)
        path = self.ui.session_state["path"]
        self.assertNotEqual(path.parent, self.source.parent)
        return restore(path)

    def calibration_source(self):
        # 用一份模拟裁决构造十张不同原图，保留单图批次以测试选错来源。
        self.prepare_source()
        single = self.source
        template, = restore(single)
        for i in range(9):
            Image.new("RGB", (60, 60), (i, 20, 40)).save(self.app.folder / f"{i}.png")
        paths = {p.name: p for p in self.app.folder.glob("*.png")}
        run = read_run(create_run(single.parent.parent, paths, fusion=True))
        rows = [dict(template, image_name=n, image_sha256=item["sha256"])
                for n, item in run.plan["images"].items()]
        save_results(rows, run.path)
        write_progress(run.folder, run.plan, len(rows), "已完成")
        self.source = run.path
        self.original = self.source.read_bytes()
        answers = {r["image_name"]: dict(country="法国", city=r["city"] if i < 6 else "尼斯")
                   for i, r in enumerate(rows)}
        Image.new("RGB", (60, 60), "navy").save(self.app.folder / "added.png")
        return fit(rows, answers), single

    def test_calibrate_only_new_images(self):
        profile, _ = self.calibration_source()
        self.choose_full(profile)
        self.assertIn("拟合组 10 张", self.app.visible())
        self.assertIn("验证组 1 张", self.app.visible())
        self.app.launch("开始定位剩余 1 张")
        self.assertEqual((self.app.invoke.call_count, self.app.judge.call_count), (2, 2))
        rows = {r["image_name"]: r for r in self.new_results()}
        fresh = rows.pop("added.png")
        self.assertEqual(read_metadata(fresh)["status"], "已校准")
        self.assertAlmostEqual(fresh["confidence"], .6)
        self.assertEqual(len(rows), 10)
        for r in rows.values():
            self.assertEqual(read_metadata(r)["status"], FIT_STATUS)
            self.assertEqual((r["raw_confidence"], r["confidence"], r["input_tokens"]), (.8, .8, 0))

    def test_partial_fit_source_blocks_start_and_allows_reselection(self):
        profile, single = self.calibration_source()
        self.choose_full(profile, single)
        self.assertTrue(self.ui.warning)
        self.assertFalse(any(b.label.startswith(("开始定位", "开始融合", "生成完整结果"))
                             for b in self.ui.button))
        self.select_source(self.source)
        self.assertTrue(any(b.label == "开始定位剩余 1 张" and not b.disabled for b in self.ui.button))
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_only_new_image_needs_location_and_review(self):
        self.prepare_source()
        # 新图排在旧图之前，完成后仍按导入顺序展示。
        Image.new("RGB", (120, 95), "navy").save(self.app.folder / "added.png")
        self.choose_full()
        self.app.launch("开始定位剩余 1 张")
        self.assertEqual((self.app.invoke.call_count, self.app.judge.call_count), (2, 2))
        fresh, reused = self.new_results()
        self.assertEqual((fresh["image_name"], reused["image_name"]), ("added.png", "private.png"))
        self.assertNotIn("carried_from", json.loads(fresh["fusion_audit"]))
        self.assertEqual(json.loads(reused["fusion_audit"])["carried_from"], self.source.parent.name)
        old, = restore(self.source)
        for key in ("country", "city", "confidence", "reasoning", "evidence_details"):
            self.assertEqual(reused[key], old[key])
        self.assertGreater(fresh["input_tokens"], 0)
        self.assertEqual((reused["input_tokens"], reused["output_tokens"], reused["seconds"]), (0, 0, 0))

    def test_all_matched_runs_offline_without_credentials(self):
        self.prepare_source()
        with patch.dict(os.environ, DASHSCOPE_API_KEY="", OPENAI_API_KEY=""), \
                patch("workbench.location.translate._request") as translate, patch("workbench.ui.run_monitor.start") as start:
            self.choose_full()
            self.assertNotIn("可能产生费用", self.app.visible())
            self.app.click("生成完整结果")
            start.assert_not_called()
            translate.assert_not_called()
        self.app.invoke.assert_not_called()
        self.app.judge.assert_not_called()
        reused, = self.new_results()
        self.assertEqual(json.loads(reused["fusion_audit"])["carried_from"], self.source.parent.name)

    def test_same_name_different_content_blocks_start(self):
        self.prepare_source()
        Image.new("RGB", (120, 95), "navy").save(self.app.folder / "private.png")
        self.choose_full()
        self.assertTrue(any("没有可复用的完整结果" in item.value for item in self.ui.warning))
        self.assertFalse(any(b.label.startswith(("开始定位", "开始融合", "生成完整结果"))
                             for b in self.ui.button))
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_refusal_keeps_human_notes_without_forcing_blind_review(self):
        self.prepare_source(refused=True)
        Image.new("RGB", (75, 60), "red").save(self.app.folder / "z.png")
        self.choose_full()
        self.app.launch("开始定位剩余 1 张")
        self.assertEqual(self.ui.session_state["page"], "定位结果")
        copied, new = self.new_results()
        self.assertEqual((copied["blind_level"], copied["review_comment"]), ("不可定位", "看不清路标"))
        self.assertFalse(new["blind_level"])

    def test_returning_to_candidate_mode_runs_judge_again(self):
        self.prepare_source()
        self.choose_full()
        self.ui.radio(key="reuse_mode").set_value("仅复用独立预测").run()
        for key in ("reuse_a", "reuse_b"):
            self.ui.selectbox(key=key).select_index(1).run()
        self.assertIn("每张通常 2 次请求", self.app.visible())
        self.app.launch("开始融合")
        self.app.invoke.assert_not_called()
        self.assertEqual(self.app.judge.call_count, 2)
        reviewed, = self.new_results()
        self.assertNotIn("carried_from", json.loads(reviewed["fusion_audit"]))
