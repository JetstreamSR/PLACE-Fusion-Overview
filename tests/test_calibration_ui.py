"""校准工具只读已有预测，所有样本、答案与输出均在临时目录。"""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

import calibrate
from workbench.evaluation.calibration import FIT_STATUS, fit, load_profile, read_metadata
from workbench.ui.calibration_ui import status_text
from evaluate import read_tables
from predict import restore, save_results, translation_config, workbook_bytes
from tests import copy_workbench, mock_translation
from workbench.location.vlm import model_settings, prompt_version

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class CalibrationStatusTest(unittest.TestCase):
    def test_skipped_group_explains_training_outcome(self):
        for reason in ("全部答对", "全部答错", "有效样本不足 10 条"):
            self.assertIn("拟合时该组" + reason, status_text(reason))
        self.assertEqual(status_text("已校准"), "已校准")
        self.assertEqual(status_text("未报地点"), "保留原分 · 未报地点")


class CalibrationToolsTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        self.enterContext(patch.dict(os.environ, VLM_MODEL="model-a", OPENAI_API_KEY="", DASHSCOPE_API_KEY="",
                                     GPT_BACKEND="api", JUDGE_MODEL="judge", GEO_TRACE="0"))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mock_translation(self, self.root)
        self.project = self.root / "project"
        self.project.mkdir()
        copy_workbench(self.project)
        model, prompt = model_settings()
        self.rows = [dict(image_name=f"{i}.jpg", country="法国", city="里昂", reasoning="图中文字", confidence=.9,
                          image_sha256=hashlib.sha256(str(i).encode()).hexdigest(), model=model,
                          prompt_version=prompt_version(prompt), review_status="自动完成", evidence_details="[]",
                          **translation_config(prompt_version(prompt)))
                     for i in range(150)]
        self.train = self.root / "训练.xlsx"
        self.labels = self.root / "答案.csv"
        save_results(self.rows[:10], self.train)
        self.labels.write_text("image_name,country,city\n" +
                               "".join(f"{i}.jpg,法国,{'里昂' if i < 6 else '巴黎'}\n" for i in range(10)))
        self.profile = fit(self.rows[:10], read_tables(self.labels, prediction=False)[0])

    def ui(self):
        ui = chinese_ui(AppTest.from_file(self.project / "app.py", default_timeout=15)).run()
        ui.session_state["local_only"] = True
        return ui

    def check(self, ui):
        self.assertFalse(ui.exception or ui.error, (ui.exception, ui.error))

    def cli(self, *args):
        with patch.object(sys, "argv", ["calibrate.py", *map(str, args)]), contextlib.redirect_stdout(io.StringIO()):
            calibrate.main()

    def test_fit_separate_files_and_apply_without_truth(self):
        first, later = self.root / "first.xlsx", self.root / "later.xlsx"
        save_results(self.rows[:4], first)
        save_results(self.rows[4:10], later)
        params, output = self.root / "params.json", self.root / "out.xlsx"
        self.cli("fit", "--local-only", "--predictions", first, later, "--ground_truth", self.labels, "--output", params)
        self.assertEqual(load_profile(params.read_bytes()), self.profile)
        self.labels.unlink()
        independent = self.root / "independent.xlsx"
        save_results([self.rows[11]], independent)
        self.cli("apply", "--predictions", independent, "--calibration", params, "--output", output)
        result, = restore(output)
        self.assertAlmostEqual(result["confidence"], .6)
        self.assertEqual(result["raw_confidence"], .9)
        self.assertEqual(read_metadata(result)["status"], "已校准")
        self.assertEqual(restore(independent)[0]["confidence"], .9)

    def test_fusion_candidates_fit_independently(self):
        rows = [dict(row, model="model-a + model-b → judge",
                     fusion_a=json.dumps(row), fusion_b=json.dumps(dict(row, model="model-b", confidence=.7)),
                     fusion_audit=json.dumps(dict(decision="融合", version="V1", effort="medium")))
                for row in self.rows[:10]]
        labels = read_tables(self.labels, prediction=False)[0]
        for source in ("a", "b"):
            profile = fit(calibrate.original_rows(rows, source), labels)
            self.assertEqual(profile["signature"]["model"], "model-" + source)
            self.assertNotIn("judge_version", profile["signature"])

    def test_offline_fit_reject_overlap_and_export(self):
        ui = self.ui().button(key="nav3").click().run()
        ui.file_uploader[0].upload(self.train.name, self.train.read_bytes(), XLSX).run()
        ui.file_uploader[1].upload(self.labels.name, self.labels.read_bytes(), "text/csv").run()
        ui.button(key="open-calibration").click().run()
        ui.button(key="generate-profile").click().run()
        self.check(ui)
        self.assertIn("下载校准参数", [x.label for x in ui.get("download_button")])
        ui.button(key="use-profile").click().run()
        ui.file_uploader(key="apply-calibration").upload("params.json", calibrate.profile_bytes(self.profile),
                                                         "application/json").run()
        self.check(ui)
        self.assertIn("重合", ui.warning[-1].value)
        self.assertNotIn("下载校准结果", [x.label for x in ui.get("download_button")])
        ui = self.ui().button(key="nav3").click().run()
        path = self.root / "independent.xlsx"
        save_results(self.rows[11:15], path)
        raw = path.read_bytes()
        ui.file_uploader[0].upload(path.name, raw, XLSX).run()
        ui.button(key="open-calibration").click().run()
        ui.button(key="use-profile").click().run()
        ui.file_uploader(key="apply-calibration").upload("params.json", calibrate.profile_bytes(self.profile),
                                                         "application/json").run()
        self.check(ui)
        self.assertIn("下载校准结果", [x.label for x in ui.get("download_button")])
        self.assertEqual(path.read_bytes(), raw)
        self.assertFalse((self.project / "runs").exists())

    def test_cross_actions_export_and_reload_all_100_without_modifying_source(self):
        rows = self.rows[:100]
        ranked = sorted(rows, key=lambda r: r["image_sha256"])
        lines = ["image_name,country,city"]
        for i, r in enumerate(ranked):
            r["city"] = f"城市{i}"
            correct = i < 40 or 50 <= i < 80
            lines.append(f"{r['image_name']},法国,{r['city'] if correct else '其他' + str(i)}")
        raw = workbook_bytes(rows)
        ui = self.ui().button(key="nav3").click().run()
        ui.file_uploader[0].upload("sample.xlsx", raw, XLSX).run()
        ui.button(key="open-calibration").click().run()
        self.assertTrue(ui.button(key="cross-fit").disabled)
        ui.file_uploader[1].upload("answers.csv", "\n".join(lines).encode(), "text/csv").run()
        ui.button(key="open-calibration").click().run()
        self.assertEqual(ui.session_state["report_tab"], "置信度校准")
        self.assertFalse(ui.button(key="cross-fit").disabled)
        with patch("workbench.ui.calibration_ui.workbook_bytes", wraps=workbook_bytes) as export:
            ui.button(key="cross-fit").click().run()
        self.check(ui)
        self.assertIn("下载交叉校准结果", [b.label for b in ui.get("download_button")])
        self.assertNotIn("下载校准参数", [b.label for b in ui.get("download_button")])
        self.assertIn("可比较 100 张", " ".join(c.value for c in ui.caption))
        data = workbook_bytes(export.call_args.args[0])
        restored = restore(io.BytesIO(data))
        self.assertEqual([r["image_name"] for r in restored], [r["image_name"] for r in rows])
        self.assertEqual(len(restored), 100)
        for r in restored:
            self.assertAlmostEqual(r["confidence"], .6 if read_metadata(r)["fold"] == 1 else .8)
        self.assertTrue(all(not r.get("calibration") for r in restore(io.BytesIO(raw))))
        ui.button(key="generate-profile").click().run()
        self.check(ui)
        self.assertIn("下载校准参数", [b.label for b in ui.get("download_button")])
        self.assertNotIn("下载交叉校准结果", [b.label for b in ui.get("download_button")])
        ui.file_uploader[0].upload("cross.xlsx", data, XLSX).run()
        ui.button(key="open-calibration").click().run()
        self.check(ui)
        self.assertNotIn("cross-fit", [b.key for b in ui.button])
        self.assertIn("可比较 100 张", " ".join(c.value for c in ui.caption))

    def test_full_batch_split_and_exclusion(self):
        # 任意外部工作簿，无本机初测集。按内容分组，输出仍按输入顺序。
        rows = self.rows[:101]
        ranked = sorted(rows, key=lambda r: r["image_sha256"])
        ranked[-1].update(country="未知", city="未知", confidence=.1)
        labels = "image_name,country,city\n" + "".join(
            f"{r['image_name']},法国,{'里昂' if i < 30 else '巴黎' if i < 52 else '尼斯'}\n"
            for i, r in enumerate(ranked))
        raw = workbook_bytes(rows)
        ui = self.ui().button(key="nav3").click().run()
        ui.file_uploader[0].upload("all.xlsx", raw, XLSX).run()
        ui.file_uploader[1].upload("answers.csv", labels.encode(), "text/csv").run()
        ui.button(key="open-calibration").click().run()
        with patch("workbench.ui.calibration_ui.workbook_bytes", wraps=workbook_bytes) as export:
            ui.button(key="holdout").click().run()
        self.check(ui)
        for label in ("下载校准对照报告", "下载校准参数", "下载校准结果"):
            self.assertIn(label, [x.label for x in ui.get("download_button")])
        caption = " ".join(str(x.value) for x in [*ui.caption, *ui.markdown])
        self.assertIn("拟合组 50 张", caption)
        self.assertIn("验证组 51 张", caption)
        self.assertIn("已校准 50 张", caption)
        self.assertIn("同城的 2 张", caption)
        self.assertEqual(ui.dataframe[-1].value["样本"].tolist(), [48, 48])
        saved = restore(io.BytesIO(workbook_bytes(export.call_args.args[0])))
        self.assertEqual([r["image_name"] for r in saved], [r["image_name"] for r in rows])
        fit_ids = {r["image_sha256"] for r in ranked[:50]}
        for r, source in zip(saved, rows):
            self.assertEqual(r["raw_confidence"], source["confidence"])
            if r["image_sha256"] in fit_ids:
                self.assertEqual(read_metadata(r)["status"], FIT_STATUS)
                self.assertEqual(r["confidence"], source["confidence"])
            elif r["country"] == "未知":
                self.assertEqual(read_metadata(r)["status"], "未报地点")
            else:
                self.assertAlmostEqual(r["confidence"], .6)
        ui.button(key="generate-profile").click().run()
        self.check(ui)
        self.assertIn("拟合用图 101 张", " ".join(x.value for x in ui.caption))
        self.assertNotIn("下载校准结果", [x.label for x in ui.get("download_button")])

    def test_no_usable_offset_keeps_all_records_despite_split(self):
        rows = self.rows[:20]
        labels = "image_name,country,city\n" + "".join(f"{r['image_name']},法国,里昂\n" for r in rows)
        ui = self.ui().button(key="nav3").click().run()
        ui.file_uploader[0].upload("all.xlsx", workbook_bytes(rows), XLSX).run()
        ui.file_uploader[1].upload("answers.csv", labels.encode(), "text/csv").run()
        ui.button(key="open-calibration").click().run()
        ui.button(key="holdout").click().run()
        self.check(ui)
        downloads = [x.label for x in ui.get("download_button")]
        self.assertNotIn("下载校准参数", downloads)
        self.assertIn("下载原始结果（未校准）", downloads)

    def test_new_batch_uses_uploaded_profile_only_after_click(self):
        Image.new("RGB", (60, 60), "gray").save(self.root / "new.png")
        ui = self.ui()
        ui.text_input[0].set_value(str(self.root)).run()
        next(b for b in ui.button if b.label == "读取图片").click().run()
        ui.radio(key="run_mode").set_value("单模型定位").run()
        next(c for c in ui.checkbox if c.label == "应用置信度校准").check().run()
        self.assertFalse(any(b.label == "开始定位" for b in ui.button))
        ui.file_uploader(key="new-calibration").upload("params.json", calibrate.profile_bytes(self.profile),
                                                      "application/json").run()
        self.check(ui)
        self.assertTrue(next(b for b in ui.button if b.label == "开始定位").disabled)
        self.assertFalse((self.project / "runs").exists())

    def test_remember_selection_but_reset_opt_in_when_switching_modes(self):
        with patch.dict(os.environ, VLM_MODEL_A="a", VLM_MODEL_B="b", JUDGE_MODEL="judge"):
            ui = self.ui().radio(key="run_mode").set_value("单模型定位").run()
            ui.file_uploader(key="new-calibration").upload(
                "params.json", calibrate.profile_bytes(self.profile), "application/json").run()
            self.check(ui)
            self.assertFalse(ui.checkbox(key="enable_calibration").value)
            self.assertTrue(any("可用但未启用" in c.value for c in ui.caption))
            ui.checkbox(key="enable_calibration").check().run()
            self.assertTrue(any("本批启用" in c.value for c in ui.caption))
            ui.radio(key="gpt_backend").set_value("本机 Codex CLI").run()
            self.check(ui)
            self.assertFalse(ui.checkbox(key="enable_calibration").value)
            self.assertIsNone(ui.file_uploader(key="new-calibration-codex").value)
            self.assertFalse(any("可用但未启用" in c.value for c in ui.caption))
            ui.radio(key="gpt_backend").set_value("OpenAI API").run()
            self.check(ui)
            self.assertTrue(any("可用但未启用" in c.value for c in ui.caption))
            ui.radio(key="run_mode").set_value("多模型融合").run()
            self.check(ui)
            self.assertFalse(ui.checkbox(key="enable_calibration").value)
            self.assertIsNone(ui.file_uploader(key="new-fusion-calibration").value)
            self.assertFalse(any("可用但未启用" in c.value for c in ui.caption))
            ui.file_uploader(key="new-fusion-calibration").upload(
                "single.json", calibrate.profile_bytes(self.profile), "application/json").run()
            self.assertIn("不匹配", ui.warning[-1].value)
            ui.radio(key="run_mode").set_value("单模型定位").run()
            self.check(ui)
            self.assertFalse(ui.checkbox(key="enable_calibration").value)
            self.assertTrue(any("可用但未启用" in c.value for c in ui.caption))
            self.assertFalse(ui.warning)

    def test_bad_replacement_cannot_silently_use_previous_parameters(self):
        Image.new("RGB", (60, 60), "gray").save(self.root / "new.png")
        ui = self.ui().radio(key="run_mode").set_value("单模型定位").run()
        ui.text_input[0].set_value(str(self.root)).run()
        next(b for b in ui.button if b.label == "读取图片").click().run()
        ui.file_uploader(key="new-calibration").upload(
            "params.json", calibrate.profile_bytes(self.profile), "application/json").run()
        ui.checkbox(key="enable_calibration").check().run()
        ui.file_uploader(key="new-calibration").set_value(("bad.json", b"{", "application/json")).run()
        self.check(ui)
        self.assertIn("无法读取校准参数", ui.warning[-1].value)
        self.assertFalse(any("本批启用" in c.value for c in ui.caption))
        self.assertFalse(any(b.label == "开始定位" for b in ui.button))
        ui.file_uploader(key="new-calibration").set_value(None).run()
        self.check(ui)
        self.assertFalse(ui.checkbox(key="enable_calibration").value)
        self.assertTrue(any(b.label == "开始定位" for b in ui.button))
        self.assertFalse((self.project / "runs").exists())

    def test_profile_in_new_batch_and_validation_subset(self):
        from openpyxl import Workbook

        image = self.root / "new.png"
        Image.new("RGB", (60, 60), "gray").save(image)
        truth = self.project / "data" / "answers.xlsx"
        truth.parent.mkdir()
        book = Workbook()
        book.active.append(["image_name", "country", "city", "SHA-256"])
        book.active.append([image.name, "法国", "尼斯", hashlib.sha256(image.read_bytes()).hexdigest()])
        book.active.append(["omitted.png", "法国", "里昂", "a" * 64])
        book.save(truth)
        with patch.dict(os.environ, DASHSCOPE_API_KEY="offline-test", OPENAI_API_KEY="offline-test"), patch(
            "workbench.location.vlm.Locator.locate", return_value=dict(country="法国", city="尼斯", confidence=.9,
                                                     reasoning="模拟定位", evidence_details="[]")
        ) as locate:
            ui = self.ui()
            ui.text_input[0].set_value(str(self.root)).run()
            next(b for b in ui.button if b.label == "读取图片").click().run()
            ui.radio(key="run_mode").set_value("单模型定位").run()
            next(c for c in ui.checkbox if c.label == "应用置信度校准").check().run()
            ui.file_uploader(key="new-calibration").upload("params.json", calibrate.profile_bytes(self.profile),
                                                          "application/json").run()
            locate.assert_not_called()
            next(b for b in ui.button if b.label == "开始定位").click().run()
            locate.assert_not_called()
            next(b for b in ui.button if b.label == "确认调用").click().run()
            self.check(ui)
            self.assertAlmostEqual(restore(ui.session_state["path"])[0]["confidence"], .6)
            ui.button(key="to-report").click().run()
            self.assertTrue(ui.session_state["match_batch"])
            self.check(ui)
            self.assertIn("100.00% (1/1)", ui.code[0].value)
            self.assertIn("校准后", ui.code[0].value)
            self.assertNotIn("omitted.png", ui.code[0].value)
            next(b for b in ui.button if b.label == "新建批次").click().run()
            fresh = self.ui().radio(key="run_mode").set_value("单模型定位").run()
            for page in (ui, fresh):
                self.check(page)
                self.assertFalse(page.checkbox(key="enable_calibration").value)
                self.assertTrue(any("可用但未启用" in c.value for c in page.caption))
                page.checkbox(key="enable_calibration").check().run()
                self.assertTrue(any("本批启用" in c.value for c in page.caption))
            locate.assert_called_once()
