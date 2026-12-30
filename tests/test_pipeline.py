"""运行 python -m unittest discover -s tests -v。只用临时文件和模拟响应，不访问云端。"""

import json
import os
import shutil
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from evaluate import evaluate
from workbench.location.images import FORMATS, crop_box, enhance, list_images, load_image, prepare_image
from predict import STANDARD, predict_batch, restore, retry, save_results, route_review, translation_config
from workbench.common.run_history import (
    continue_run, create_run, is_running, list_runs, read_run, run_lock, version_label
)
from tests import copy_workbench, mock_translation
from workbench.location.vlm import (
    ChatOpenAI, ConfigurationError, Locator, V5_VERSION, V6_VERSION, model_settings, parse_result,
    prompt_version
)


def reply(city, district="未知", locality="未知"):
    """仅用于测试保存和计分，不能用作定位实验结果。"""
    text = json.dumps(dict(country="法国", city=city, district=district, locality=locality,
                           confidence=0.7, reasoning="模拟依据",
                           evidence=[dict(description="测试区域", bbox=[0, 0, 500, 500])]))
    return SimpleNamespace(content=text, usage_metadata={}, response_metadata={})


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        mock_translation(self, self.folder)
        self.output = self.folder / "results.xlsx"
        env = patch.dict(os.environ, DASHSCOPE_API_KEY="offline-test", OPENAI_API_KEY="offline-test",
                         GPT_BACKEND="api", GEO_TRACE="0",
                         DASHSCOPE_BASE_URL="https://example.invalid/v1")
        env.start()
        self.addCleanup(env.stop)
        self.image = self.folder / "改名.JPG"
        Image.new("RGB", (100, 60), "gray").save(self.image, format="PNG")

    def test_images(self):
        self.assertEqual(list_images(self.folder), [self.image])
        original = load_image(self.image)
        changed = enhance(original, {"brightness": 1.5})
        self.assertNotEqual(original.tobytes(), changed.tobytes())
        self.assertEqual(original.tobytes(), load_image(self.image).tobytes())
        self.assertEqual(prepare_image(Image.new("RGB", (4096, 600))).size, (2048, 300))
        self.assertEqual(crop_box(original, [0, 0, 1000, 1000]).size, original.size)

    def test_formats_and_skips(self):
        for fmt, extensions in FORMATS.items():
            for ext in extensions:
                with self.subTest(ext=ext):
                    path = self.folder / ("手机照片" + ext.upper())
                    Image.new("RGB", (96, 64), "red").save(path, format=fmt)
                    self.assertEqual(load_image(path).size, (96, 64))
                    self.assertEqual(load_image(path.read_bytes()).mode, "RGB")
        for name in ["相机.DNG", "动画.gif", "答案.xlsx"]:
            (self.folder / name).touch()
        skipped = []
        self.assertEqual(len(list_images(self.folder, skipped)), 11)
        self.assertEqual(set(skipped), {"相机.DNG", "动画.gif"})

    @patch.object(ChatOpenAI, "invoke")
    def test_multiframe(self, invoke):
        invoke.return_value = reply("未知")
        for fmt, selected in [("HEIF", "主图"), ("TIFF", "第一页")]:
            path = self.folder / ("两张" + FORMATS[fmt][0])
            first = Image.new("RGB", (96, 64), "red")
            second = Image.new("RGB", (96, 64), "blue")
            first.save(path, format=fmt, save_all=True, append_images=[second], primary_index=1)
            red, _, blue = load_image(path).getpixel((10, 10))
            self.assertEqual(blue > red, fmt == "HEIF")
            predict_batch({path.name: path}, self.output)
            self.assertIn(selected, restore(self.output)[0]["warnings"])
        self.assertEqual(invoke.call_count, 2)

    def test_bad_box_preserves_location(self):
        text = reply("里昂").content.replace("500, 500", "1500, 500")
        row = parse_result(text)
        self.assertEqual(row["city"], "里昂")
        self.assertIsNone(json.loads(row["evidence_details"])[0]["bbox"])
        with self.assertRaises(ValueError):
            parse_result("不完整的输出")

    @patch.object(ChatOpenAI, "invoke")
    def test_batch_and_restore(self, invoke):
        invoke.side_effect = [IndexError("空消息"), reply("里昂")]
        rows = predict_batch({"坏图.png": b"bad", "空响应.jpg": self.image,
                              "=test.JPG": self.image}, self.output)
        self.assertEqual(invoke.call_count, 2)
        self.assertTrue(all(r["reasoning"].startswith("技术失败") for r in rows[:2]))
        restored = restore(self.output)
        self.assertEqual((restored[2]["image_name"], restored[2]["city"]), ("=test.JPG", "里昂"))

    @patch.object(ChatOpenAI, "invoke")
    def test_translation_failure_preserves_location_and_enhancement(self, invoke):
        from predict import retry, review_reasons
        from workbench.common.token_usage import token_summary
        msg = reply("Lyon")
        msg.content = msg.content.replace("法国", "France")
        msg.usage_metadata = dict(input_tokens=123, output_tokens=34)
        invoke.return_value = msg
        translated = json.dumps(dict(places=[dict(id=1, country=["法国"], city=["里昂"])]))
        with patch("workbench.location.translate.CACHE", self.folder / "cache.db"), patch(
                "workbench.location.translate._request", side_effect=[TimeoutError(), (translated, 45, 12)]) as translator:
            predict_batch({self.image.name: self.image}, self.output)
            row, = restore(self.output)
            self.assertEqual((row["city"], row["city_original"], row["translation_status"]), ("Lyon", "Lyon", "失败"))
            self.assertIn("地名翻译不完整", review_reasons(row))
            self.assertIsNone(row["input_tokens"])
            retry(row, self.image.read_bytes(), {"contrast": 1.5}, "增强可读性", output=self.output)
            save_results([row], self.output)
            after, = restore(self.output)
            self.assertEqual((after["city"], after["retry_city"], after["retry_city_original"]), ("Lyon", "里昂", "Lyon"))
            self.assertEqual(after["retry_input_tokens"], 168)
            totals = {r["用途"]: r["输入 Token"] for r in token_summary([after])}
            self.assertEqual(totals, {"单模型": "246", "地名翻译": "45（部分）"})
            self.assertEqual(translator.call_count, 2)

    @patch.object(ChatOpenAI, "invoke")
    def test_translation_change_guards_resume_not_history(self, invoke):
        invoke.return_value = reply("里昂")
        folder = create_run(self.folder / "runs", {"1.jpg": self.image, "2.jpg": self.image})
        def pause(stage, value=None):
            if stage == "已保存":
                (folder / ".pause").touch()
        continue_run(folder, pause)
        with patch.dict(os.environ, JUDGE_MODEL="different"):
            self.assertEqual(read_run(folder).remaining, 1)
            with self.assertRaisesRegex(ConfigurationError, "翻译"):
                continue_run(folder)
            invoke.assert_called_once()
        self.assertEqual(len(continue_run(folder)), 2)
        self.assertEqual(invoke.call_count, 2)

    def test_metrics(self):
        rows = [
            ["a", "France", "Lyon", .9, "正确"],
            ["b", "法国", "巴黎", .6, "城市错误"],
            ["c", "法国", "未知", .4, "仅国家"],
            ["d", "未知", "未知", 0, "技术失败"],
        ]
        save_results([dict(zip(STANDARD, r)) for r in rows], self.output)
        truth = self.folder / "答案.csv"
        truth.write_text("image_name,country,city\n" + "".join(f"{n},法国,里昂\n" for n in "dcba"), "utf-8")
        report = evaluate(self.output, truth)
        for fragment in ["75.00% (3/4)", "25.00% (1/4)", "50.00% (2/4)", "50.00% (1/2)",
                         "0.900 (n=1)", "0.600 (n=1)", "技术失败 1"]:
            self.assertIn(fragment, report)
        for section in ("可定位性", "分场景评估", "首轮证据审核"):
            self.assertNotIn(section, report)
        truth.write_text(truth.read_text("utf-8") + "a,法国,里昂\n", "utf-8")
        with self.assertRaisesRegex(ValueError, "重复"):
            evaluate(self.output, truth)

    def test_no_complete_answers(self):
        csv = self.folder / "predictions.csv"
        csv.write_text("image_name,country,city,confidence,reasoning\na,法国,未知,0.7,仅国家\n", "utf-8")
        save_results([dict(image_name=n, country="法国", city="里昂") for n in "ab"], self.output)
        report = evaluate(csv, self.output)
        self.assertIn("缺失预测 1", report)
        self.assertIn("N/A (0/0)", report)
        self.assertIn("N/A (n=0)", report)

    def test_refusals(self):
        # e 只能判断国家。两级都答未知，国家拒答过度，城市拒答合理。
        labels = dict(a="不可定位", b="仅国家", c="城市级", d="城市级", e="仅国家",
                      f="不可定位", g="城市级", h="待定", i="", j="城市级", k="不可定位")
        truth = self.folder / "答案.csv"
        truth.write_text("image_name,country,city,可定位性\n" + "".join(
            f"{name},法国,里昂,{label}\n" for name, label in labels.items()), "utf-8")
        rows = [dict(image_name=name, country="法国" if name in "bdj" else "未知",
                     city="里昂" if name == "j" else "未知", confidence=.5,
                     reasoning="技术失败" if name == "f" else "依据")
                for name in labels if name != "g"]
        rows[-1].update(country="", city="")
        save_results(rows, self.output)
        report = evaluate(self.output, truth)
        self.assertIn("有效标注与预测 6 张", report)
        self.assertIn("国家拒答 3 张　合理 1　过度 2　合理拒答比例 33.33% (1/3)", report)
        self.assertIn("城市拒答 5 张　合理 3　过度 2　合理拒答比例 60.00% (3/5)", report)
        self.assertIn("e · 国家未命中 · 国家过度拒答、城市合理拒答", report)
        self.assertIn("Localizability Rate       9.09% (1/11)", report)
        truth.write_text("image_name,country,city,可定位性\nj,法国,里昂,城市级\n", "utf-8")
        self.assertEqual(evaluate(self.output, truth).count("合理拒答比例 N/A (0/0)"), 2)

    def test_scene_metrics(self):
        truth = self.folder / "答案.csv"
        truth.write_text("image_name,country,city,分组,来源场景,scene_type\n"
                         "a,法国,里昂,通用,城市,街景\nb,法国,,通用,城市,街景\n"
                         "c,法国,里昂,反诈专项,城市,监控\nd,法国,里昂,,,室内\n"
                         "e,法国,里昂,通用,自然,山地\n", "utf-8")
        csv = self.folder / "预测.csv"
        csv.write_text("image_name,country,city,confidence,reasoning\n"
                       "c,英国,里昂,0.6,国家错误\nb,法国,未知,0.5,仅国家\n"
                       "a,法国,里昂,0.9,正确\ne,未知,未知,0,技术失败\n", "utf-8")
        report = evaluate(csv, truth)
        self.assertIn("城市 · 2 张　国家 100.00% (2/2)　城市 100.00% (1/1)", report)
        for scene in ("反诈专项", "室内", "自然"):
            self.assertIn(f"{scene} · 1 张　国家 0.00% (0/1)　城市 0.00% (0/1)", report)
        self.assertNotIn("监控", report)
        self.assertNotIn("街景", report)

    def test_evidence_summary(self):
        truth = self.folder / "答案.csv"
        truth.write_text("image_name,country,city,可定位性\na,法国,里昂,\nb,法国,里昂,待定\n", "utf-8")
        row = dict(country="法国", city="里昂", confidence=.8, reasoning="依据",
                   evidence_details=json.dumps([{"id": 1}, {"id": 2}, {"id": 3}]),
                   evidence_review=json.dumps({1: "支持", 2: "矛盾", 3: "待核验", 4: "支持"}))
        save_results([dict(row, image_name="a"), dict(row, image_name="多余"),
                      dict(row, image_name="b", evidence_details='[{"id":1},{"id":2}]',
                           evidence_review='{"1":"无法确认"}')], self.output)
        report = evaluate(self.output, truth)
        self.assertIn("首轮证据审核 · 已核验 3/5 条　支持 1　矛盾 1　无法确认 1　支持率 33.33% (1/3)", report)
        self.assertIn("可定位性 · 暂无", report)
        self.assertNotIn("合理拒答比例", report)
        save_results([dict(row, image_name="a", evidence_details='[{}]')], self.output)
        with self.assertRaisesRegex(ValueError, "证据缺少有效编号"):
            evaluate(self.output, truth)

    def test_stream_and_review(self):
        events = []
        text = reply("里昂").content
        chunks = [ChatGenerationChunk(message=AIMessageChunk(content=part))
                  for part in (text[:100], text[100:])]
        with patch.object(ChatOpenAI, "_stream", return_value=iter(chunks)):
            row = predict_batch({"a": self.image}, self.output,
                                notify=lambda *args: events.append(args))[0]
        self.assertIn(("接收定位依据", "模拟依据"), events)
        self.assertEqual(events[-1][0], "已保存")
        self.assertEqual(row["review_status"], "自动完成")
        for field, value in [("city", "未知"), ("confidence", .4), ("warnings", "异常"),
                             ("evidence_details", "[]"), ("reasoning", "车牌 29-X1 123.45")]:
            flagged = dict(row, **{field: value})
            route_review(flagged)
            self.assertEqual(flagged["review_status"], "待审核")
            flagged["review_status"] = "确认首轮"
            route_review(flagged)
            self.assertEqual(flagged["review_status"], "确认首轮")

    @patch.object(ChatOpenAI, "invoke")
    def test_local_folder(self, invoke):
        invoke.side_effect = [reply("里昂", "第一区", "测试街道"), reply("里昂", "未知", "N/A")]
        sub = self.folder / "子目录"
        sub.mkdir()
        shutil.copy(self.image, sub / "second.jpg")
        (sub / "答案.xlsx").touch()
        app = copy_workbench(self.folder)
        ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()
        ui.text_input[0].set_value(str(self.folder)).run()
        next(b for b in ui.button if b.label == "读取图片").click().run()
        ui.radio(key="run_mode").set_value("单模型定位").run()
        self.assertEqual(ui.selectbox[0].options, ["second.jpg", self.image.name])
        ui.button(key="pick1").click().run()
        self.assertEqual(ui.selectbox[0].value, self.image.name)
        ui.button(key="preview_name-prev").click().run()
        self.assertEqual(ui.selectbox[0].value, "second.jpg")
        invoke.assert_not_called()
        next(b for b in ui.button if b.label == "开始定位").click().run()
        invoke.assert_not_called()
        next(b for b in ui.button if b.label == "确认调用").click().run()
        self.assertFalse(ui.exception or ui.error)
        self.assertEqual(invoke.call_count, 2)
        self.assertEqual(ui.session_state["sources"][self.image.name], self.image)
        table = "".join(el.proto.body for el in ui.get("html") if 'class="ledger"' in el.proto.body)
        self.assertIn("可能位于第一区 · 测试街道", table)
        self.assertEqual(table.count("可能位于"), 1)
        next(b for b in ui.button if b.label == "人工复核（可选）").click().run()
        self.assertEqual(ui.selectbox(key="scope").value, "全部")
        self.assertEqual(len(next(s for s in ui.selectbox if s.label == "审核队列").options), 2)
        self.assertTrue(any("可能位于第一区 · 测试街道" in el.proto.body for el in ui.get("html")))
        (sub / "second.jpg").write_bytes(b"changed")
        ui.run()
        self.assertIn("内容已改变", ui.warning[0].value)
        self.assertNotIn("save-opinion", [b.key for b in ui.button])
        self.assertEqual(invoke.call_count, 2)

    @patch.object(ChatOpenAI, "invoke")
    def test_result_navigation_and_offline_matching(self, invoke):
        # 十张临时图片覆盖两页，只有第九张拒答城市。
        project = self.folder / "project"
        project.mkdir()
        source = project / "data" / "images"
        source.mkdir(parents=True)
        files = {}
        for i in range(10):
            path = source / f"image-{i}.jpg"
            shutil.copy(self.image, path)
            files[path.name] = path
        answer = source.parent / "answers.xlsx"
        save_results([dict(image_name=name, country="法国", city="里昂") for name in files], answer)
        invoke.side_effect = [reply("里昂")] * 8 + [reply("未知"), reply("里昂")]
        run = create_run(project / "runs", files)
        continue_run(run)
        invoke.reset_mock()
        ui = chinese_ui(AppTest.from_file(copy_workbench(project), default_timeout=15)).run()

        def click(label):
            next(b for b in ui.button if b.label == label).click().run()
            self.assertFalse(ui.error or ui.exception)

        click("打开结果")
        self.assertEqual(len([b for b in ui.button if b.label == "查看依据"]), 5)
        path = run / "results.xlsx"
        saved = path.read_bytes()
        click("导出 Excel")
        self.assertIn("下载 Excel", [b.label for b in ui.get("download_button")])
        next(r for r in ui.radio if r.label == "选择导出内容").set_value("标准五列 · 提交结果").run()
        self.assertIn("下载 Excel", [b.label for b in ui.get("download_button")])
        click("取消")
        click("下一页")
        ui.button(key="inspect-8").click().run()
        self.assertEqual(ui.selectbox[0].value, 8)
        self.assertFalse(any(r.label == "选择处理方式" for r in ui.radio))
        self.assertNotIn("save-opinion", [b.key for b in ui.button])
        click("返回结果列表")
        self.assertEqual(len([b for b in ui.button if b.label == "查看依据"]), 5)
        self.assertIn("inspect-8", [b.key for b in ui.button])
        click("评估准确率")
        self.assertEqual(ui.code[0].value, evaluate(path, answer))
        click("移除匹配")
        self.assertFalse(ui.code)
        click("使用匹配的答案表")
        self.assertEqual(ui.code[0].value, evaluate(path, answer))
        cases = next(d.value for d in ui.dataframe if "核查提示" in d.value)
        self.assertEqual(cases["图片"].tolist(), ["image-8.jpg"])
        click("查看证据")
        self.assertEqual(ui.selectbox[0].value, 8)
        files["image-8.jpg"].write_bytes(b"changed")
        click("返回结果评估")
        self.assertFalse(ui.code)
        self.assertTrue(any("图片摘要" in w.value for w in ui.warning))
        self.assertEqual(path.read_bytes(), saved)
        invoke.assert_not_called()

    @patch.object(ChatOpenAI, "invoke")
    def test_restore_and_count_four_outcomes(self, invoke):
        # 与原图一起导入双表工作簿即可恢复，不发起预测或自动读取答案。
        source = self.folder / "photos"
        source.mkdir(parents=True)
        for i in range(4):
            shutil.copy(self.image, source / f"{i}.png")
        files = {p.name: p for p in list_images(source)}
        invoke.return_value = reply("里昂")
        rows = predict_batch(files, self.output)
        rows[1].update(city="未知")
        rows[2].update(country="未知", city="未知")
        rows[3].update(country="未知", city="未知", reasoning="技术失败 · 超时", confidence=0.)
        save_results(rows, self.output)
        original = self.output.read_bytes()
        invoke.reset_mock()
        ui = chinese_ui(AppTest.from_file(copy_workbench(self.folder), default_timeout=15)).run()
        ui.text_input[0].set_value(str(source)).run()
        next(b for b in ui.button if b.label == "读取图片").click().run()
        ui.file_uploader[0].upload("原始.xlsx", original,
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
        self.assertNotIn("开始定位", [b.label for b in ui.button])
        next(b for b in ui.button if b.label == "恢复本地记录").click().run()
        self.assertFalse(ui.exception or ui.error)
        cards = [b.label for b in ui.button]
        for label in ("已定位到城市", "仅定位到国家", "证据不足", "技术失败"):
            self.assertIn(label + " 1", cards)
        self.assertIn("人工复核（可选）", cards)
        self.assertIn("未定位到城市 2", cards)
        self.assertNotEqual(ui.session_state["path"], self.output)
        self.assertEqual(self.output.read_bytes(), original)
        next(b for b in ui.button if b.label == "人工复核（可选）").click().run()
        self.assertIn("待抽查 · 3", ui.selectbox(key="scope").options)
        next(b for b in ui.button if b.label == "返回结果列表").click().run()
        ui.button(key="to-report").click().run()
        self.assertFalse(ui.error or ui.exception or ui.code)
        mismatch = b"image_name,country,city\nother.png,France,Lyon\n"
        ui.file_uploader[0].upload("mismatch.csv", mismatch, "text/csv").run()
        self.assertIn("不匹配", ui.error[0].value)
        self.assertFalse(ui.code)
        invoke.assert_not_called()

    @patch.object(ChatOpenAI, "invoke")
    def test_standalone_report_without_run(self, invoke):
        ui = chinese_ui(AppTest.from_file(copy_workbench(self.folder), default_timeout=15)).run()
        self.assertNotIn("返回本批结果", [b.label for b in ui.button])
        self.assertNotIn("人工复核（可选）", [b.label for b in ui.button])
        self.assertEqual(ui.button(key="nav3").label, "评估已有预测文件")
        self.assertFalse(ui.button(key="nav3").disabled)
        ui.button(key="nav3").click().run()
        prediction = "image_name,country,city,confidence,reasoning\na.jpg,法国,巴黎,0.9,模拟依据\n"
        truth = "image_name,country,city,scene_type\na.jpg,法国,巴黎,照片\nb.jpg,法国,里昂,截图\n"
        ui.file_uploader[0].upload("预测.csv", prediction.encode(), "text/csv").run()
        self.assertFalse(ui.code)
        ui.file_uploader[1].upload("答案.csv", truth.encode(), "text/csv").run()
        self.assertFalse(ui.exception or ui.error)
        self.assertIn("缺失预测 1", ui.code[0].value)
        self.assertIn("50.00% (1/2)", ui.code[0].value)
        scenes = next(d.value for d in ui.dataframe if "场景" in d.value)
        self.assertEqual(scenes["场景"].tolist(), ["照片", "截图"])
        self.assertNotIn("查看证据", [b.label for b in ui.button])
        self.assertFalse((self.folder / "runs").exists())
        invoke.assert_not_called()

    @patch.object(ChatOpenAI, "invoke")
    def test_resume_from_workbook(self, invoke):
        # 第三张被认证错误打断。第二张保存过技术失败，不应被续跑覆盖。
        invoke.side_effect = [reply("里昂"), IndexError("空响应"), ConfigurationError("中断"), reply("巴黎")]
        root = self.folder / "runs"
        folder = create_run(root, {"a.jpg": self.image, "b.jpg": self.image.read_bytes(), "c.jpg": self.image})
        with self.assertRaises(ConfigurationError):
            continue_run(folder)
        first = read_run(folder)
        self.assertEqual((first.plan["completed"], first.plan["status"]), (2, "已中断"))
        self.assertTrue(first.rows[1]["reasoning"].startswith("技术失败"))
        self.assertFalse(is_running(folder))
        # 模拟写完工作簿、更新清单前退出，结果行优先。
        progress = folder / "progress.json"
        first.plan["completed"] = 1
        progress.write_text(json.dumps(first.plan), "utf-8")
        app = copy_workbench(self.folder)
        ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()
        for label in ("历史运行", "继续运行", "确认调用"):
            self.assertEqual(invoke.call_count, 3)
            next(b for b in ui.button if b.label == label).click().run()
            self.assertFalse(ui.exception or ui.error)
        done = read_run(folder)
        self.assertEqual(done.rows[:2], first.rows)
        self.assertEqual((done.plan["completed"], done.plan["status"]), (3, "已完成"))
        self.assertEqual(done.rows[2]["city"], "巴黎")
        self.assertEqual(continue_run(folder), done.rows)
        self.assertEqual(invoke.call_count, 4)

    @patch.object(ChatOpenAI, "invoke")
    def test_pause_and_resume_guards(self, invoke):
        invoke.return_value = reply("里昂")
        folder = create_run(self.folder / "runs", {"upload.jpg": self.image.read_bytes(), "b.jpg": self.image})

        def pause(label, value=None):
            if label == "已保存":
                (folder / ".pause").touch()

        self.assertEqual(len(continue_run(folder, pause)), 1)
        self.assertEqual(read_run(folder).plan["status"], "已暂停")
        with run_lock(folder):
            self.assertTrue(is_running(folder))
            with self.assertRaises(BlockingIOError):
                continue_run(folder)
        with patch.dict(os.environ, VLM_MODEL="other"):
            with self.assertRaisesRegex(ConfigurationError, "模型或提示词"):
                continue_run(folder)
        with patch("workbench.location.vlm.model_settings", return_value=(read_run(folder).plan["model"], "other")):
            with self.assertRaisesRegex(ConfigurationError, "模型或提示词"):
                continue_run(folder)
        data = self.image.read_bytes()
        self.image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "内容已改变"):
            continue_run(folder)
        self.assertEqual(invoke.call_count, 1)
        self.image.write_bytes(data)
        self.assertEqual(len(continue_run(folder)), 2)
        self.assertEqual(invoke.call_count, 2)

    @patch.object(ChatOpenAI, "invoke")
    def test_selected_model_resume(self, invoke):
        sources = {self.image.name: self.image}
        with patch.dict(os.environ, VLM_MODEL_B="example-locator"):
            folder = create_run(self.folder / "runs", sources, single_model="example-locator")
        with self.assertRaisesRegex(ConfigurationError, "已移出配置"):
            continue_run(folder)
        with self.assertRaisesRegex(ValueError, "已配置"):
            create_run(self.folder / "runs", sources, single_model="unknown-model")
        invoke.assert_not_called()
        invoke.return_value = reply("里昂")
        with patch.dict(os.environ, VLM_MODEL="other", VLM_MODEL_B="example-locator"):
            self.assertEqual(continue_run(folder)[0]["model"], "example-locator")
        invoke.assert_called_once()

    @patch.object(ChatOpenAI, "invoke")
    def test_resume_before_first_result(self, invoke):
        # 上传文件不依赖原浏览器会话，未保存过结果也可以恢复。
        folder = create_run(self.folder / "runs", {"原图.jpg": self.image.read_bytes()})
        self.image.unlink()
        with patch.dict(os.environ, DASHSCOPE_API_KEY=""):
            with self.assertRaises(ConfigurationError):
                continue_run(folder)
        self.assertFalse((folder / "results.xlsx").exists())
        self.assertEqual(read_run(folder).remaining, 1)
        invoke.return_value = reply("里昂")
        self.assertEqual(continue_run(folder)[0]["city"], "里昂")
        self.assertEqual(invoke.call_count, 1)

    @patch("workbench.location.vlm.ChatOpenAI")
    def test_prompt_versions(self, _client):
        project = Path(__file__).resolve().parents[1]
        current = Locator()
        self.assertEqual(current.prompt, (project / "prompt.txt").read_text("utf-8"))
        self.assertEqual(current.prompt, (project / "workbench" / "prompts" / "v6.txt").read_text("utf-8"))
        self.assertEqual(current.version, "d7e64233008f")
        self.assertEqual(version_label(current.version), "V6")
        self.assertEqual(version_label(prompt_version(current.prompt + "自定义修改")), "自定义")

        # 固定历史运行中的摘要，避免归档被覆盖后仍通过测试。
        for label, version in [("V1", "fd36b6c453ec"), ("V2", "5126d6008e81"),
                               ("V3", "57d53f192d74"), ("V4", "348603de2257"),
                               ("V5", "49e993792daf")]:
            with self.subTest(label=label):
                archived = (project / "workbench" / "prompts" / f"{label.lower()}.txt").read_text("utf-8")
                self.assertEqual(prompt_version(archived), version)
                restored = Locator(recorded_version=version)
                self.assertEqual(restored.prompt, archived)
                self.assertEqual(version_label(restored.version), label)

    @patch.object(ChatOpenAI, "invoke")
    @patch.dict(os.environ, JUDGE_MODEL="gpt-6.2-sol", JUDGE_REASONING_EFFORT="medium")
    def test_legacy_gpt_api_resume_and_retry_keep_original_rules(self, invoke):
        invoke.return_value = reply("里昂")
        saved = dict(translation_model="gpt-6.2-sol", translation_backend="api",
                     translation_effort="medium", translation_version="4b0d0752335c")
        with patch("workbench.common.run_history.translation_config", return_value=saved):
            folder = create_run(self.folder / "runs", {self.image.name: self.image})
        with patch.dict(os.environ, GPT_BACKEND="codex"):
            continue_run(folder)
            run = read_run(folder)
            row, = run.rows
            retry(row, self.image.read_bytes(), {"brightness": 1.1}, "增强对比", output=run.path)
        for key, value in saved.items():
            self.assertEqual(row[key], value)
            self.assertEqual(row["retry_" + key], value)

    @patch.object(ChatOpenAI, "invoke")
    def test_v5_restore_and_retry_stay_separate_from_v6(self, invoke):
        from workbench.location.fusion import read_candidates

        invoke.return_value = reply("里昂")
        sources = {self.image.name: self.image}
        model, _ = model_settings()
        old = (Path(__file__).resolve().parents[1] / "workbench" / "prompts" / "v5.txt").read_text("utf-8")
        from workbench.location import translate
        # 模拟迁移前保存的 V5 百炼批次，校验旧版摘要和增强通道。
        with patch("workbench.location.vlm.model_settings", return_value=(model, old)), patch(
                "predict.translation_config", return_value=translate.legacy_config(V5_VERSION, "qwen-plus")):
            predict_batch(sources, self.output)
        original = self.output.read_bytes()
        root = self.folder / "runs"
        history = read_run(create_run(root, sources, rows=restore(self.output)))
        current = read_run(create_run(root, sources))
        self.assertEqual(history.plan["prompt_version"], V5_VERSION)
        self.assertEqual(history.plan["translation"]["translation_version"], "a5177da540d1")
        self.assertEqual(current.plan["prompt_version"], V6_VERSION)
        self.assertEqual(current.plan["translation"], translation_config(V6_VERSION))
        self.assertNotEqual(current.plan["translation"]["translation_version"], "c49ba70b2c1c")
        with self.assertRaisesRegex(ValueError, "版本不符"):
            read_candidates(self.output, "a", model, V6_VERSION, sources)
        row, = history.rows
        retry(row, self.image.read_bytes(), {"brightness": 1.1}, "检查旧版本", output=history.path)
        self.assertEqual(row["retry_prompt_version"], V5_VERSION)
        self.assertEqual(row["retry_translation_version"], "a5177da540d1")
        self.assertEqual(row["retry_translation_status"], "无需翻译")
        self.assertEqual(self.output.read_bytes(), original)

    @patch.object(ChatOpenAI, "invoke")
    def test_legacy_history(self, invoke):
        invoke.return_value = reply("未知")
        project = self.folder / "project"
        runs = project / "runs"
        samples = project / "data" / "images"
        samples.mkdir(parents=True)
        shutil.copy(self.image, samples)
        path = runs / "abc123" / "results.xlsx"
        rows = predict_batch({self.image.name: self.image}, path)
        v1 = Path(__file__).resolve().parents[1] / "workbench" / "prompts" / "v1.txt"
        rows[0]["prompt_version"] = prompt_version(v1.read_text("utf-8"))
        save_results(rows, path)
        original = path.read_bytes()
        shutil.copytree(path.parent, runs / "V1")
        (runs / "broken").mkdir()
        (runs / "broken" / "results.xlsx").write_bytes(b"broken")
        records, errors = list_runs(runs)
        self.assertEqual((len(records), len(errors)), (1, 1))
        self.assertEqual(version_label(records[0].plan["prompt_version"]), "V1")
        app = copy_workbench(project)
        invoke.reset_mock()

        def reopen(label):
            ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()
            for name in ("历史运行", label):
                next(b for b in ui.button if b.label == name).click().run()
                self.assertFalse(ui.exception or ui.error)
            return ui

        with patch.dict(os.environ, DASHSCOPE_API_KEY=""):
            ui = reopen("人工复核")
            stale = reopen("人工复核")
            self.assertTrue(ui.session_state["sources"][self.image.name].samefile(samples / self.image.name))
            self.assertEqual(ui.session_state["path"].name, "review.xlsx")
            next(r for r in ui.radio if r.label == "选择处理方式").set_value("未知").run()
            ui.button(key="save-opinion").click().run()
            self.assertFalse(ui.exception or ui.error)
            next(r for r in stale.radio if r.label == "选择处理方式").set_value("确认首轮").run()
            stale.button(key="save-opinion").click().run()
            self.assertIn("其他窗口更新", stale.error[0].value)
            self.assertEqual(reopen("查看结果").session_state["rows"][0]["review_status"], "未知")
        invoke.assert_not_called()
        ui = reopen("人工复核")
        ui.slider[0].set_value(1.2).run()
        ui.text_input[0].set_value("亮度不足").run()
        next(b for b in ui.button if b.label == "使用当前图片重新识别").click().run()
        invoke.assert_not_called()
        next(b for b in ui.button if b.label == "确认调用").click().run()
        self.assertFalse(ui.exception or ui.error)
        self.assertEqual(invoke.call_args.args[0][0]["content"][1]["text"], v1.read_text("utf-8"))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual((runs / "V1" / "results.xlsx").read_bytes(), original)

    @patch.object(ChatOpenAI, "invoke")
    def test_blind_first_and_resume(self, invoke):
        # 两张有效拒答、一张完整预测、一张故障。原始地名、文件名、证据均不得提前显示。
        invoke.side_effect = [reply("未知"), reply("里昂", "第一区"), reply("未知")]
        for name in ("里昂.jpg", "房间.jpg"):
            shutil.copy(self.image, self.folder / name)
        (self.folder / "损坏.jpg").write_bytes(b"bad")
        app = copy_workbench(self.folder)
        ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()

        def click(label):
            next(b for b in ui.button if b.label == label).click().run()
            self.assertFalse(ui.exception, ui.exception)

        def check_hidden(progress):
            self.assertFalse(ui.error or ui.file_uploader or ui.code or ui.selectbox or ui.get("download_button"))
            self.assertEqual(ui.session_state["scope"], "拒答盲审")
            self.assertEqual([r.label for r in ui.radio], ["只看这张图，能确定到哪一级？"])
            for key in ("nav1", "history-link", "settings-link"):
                self.assertTrue(ui.button(key=key).disabled)
            self.assertFalse({"查看依据", "人工复核（可选）", "评估准确率", "导出 Excel"} &
                             {b.label for b in ui.button})
            visible = " ".join(el.value for kind in ("caption", "text", "markdown") for el in ui.get(kind))
            visible += "".join(el.proto.body for el in ui.get("html"))
            self.assertIn(progress, visible)
            for clue in ("法国", "里昂", "测试区域", "模拟依据", ".jpg", ".JPG", "置信度", "可能位于", "第一区"):
                self.assertNotIn(clue, visible)

        ui.text_input[0].set_value(str(self.folder)).run()
        click("读取图片")
        ui.button(key="settings-link").click().run()
        ui.radio(key="run_mode").set_value("单模型定位").run()
        ui.checkbox(key="blind_first").check().run()
        next(b for b in ui.button if b.label == "返回").click().run()
        click("开始定位")
        invoke.assert_not_called()
        click("确认调用")
        check_hidden("已提交 0 / 2")
        path = ui.session_state["path"]
        original = restore(path)
        click("放大查看")
        check_hidden("已提交 0 / 2")
        click("还原大小")
        ui.main.radio[-1].set_value("城市级").run()
        ui.text_input[0].set_value("法国")
        ui.text_input[1].set_value("未知")
        click("提交并继续")
        self.assertIn("城市", ui.error[0].value)
        self.assertEqual(restore(path), original)
        ui.text_input[1].set_value("里昂")
        click("提交并继续")
        check_hidden("已提交 1 / 2")
        self.assertIsNone(ui.main.radio[-1].value)
        click("退出盲审")
        self.assertFalse(ui.get("download_button") or ui.selectbox)
        for label in ("查看结果", "人工复核"):
            self.assertTrue(next(b for b in ui.button if b.label == label).disabled)
        ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()
        click("历史运行")
        click("继续盲审")
        check_hidden("已提交 1 / 2")
        ui.main.radio[-1].set_value("待定").run()
        click("提交并查看结果")
        records = restore(path)
        self.assertCountEqual([r["blind_level"] for r in records], ["城市级", "待定", None, None])
        for before, after in zip(original, records):
            for k in before:
                if not k.startswith("blind_"):
                    self.assertEqual(before[k], after[k], k)
        truth = "image_name,country,city\n" + "".join(f"{r['image_name']},法国,里昂\n" for r in records)
        ui.file_uploader[0].upload("答案.csv", truth.encode(), "text/csv").run()
        self.assertFalse(ui.exception or ui.error)
        self.assertIn("有效 1 张　待复核 1 张", ui.code[0].value)
        self.assertIn("城市拒答 1 张　合理 0　过度 1", ui.code[0].value)
        self.assertEqual(len(ui.dataframe[0].value), 2)
        self.assertEqual(invoke.call_count, 3)

    @patch.object(ChatOpenAI, "invoke")
    def test_blind_no_refusals(self, invoke):
        invoke.return_value = reply("里昂")
        app = copy_workbench(self.folder)
        ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()
        ui.text_input[0].set_value(str(self.folder)).run()
        next(b for b in ui.button if b.label == "读取图片").click().run()
        ui.button(key="settings-link").click().run()
        ui.radio(key="run_mode").set_value("单模型定位").run()
        ui.checkbox(key="blind_first").check().run()
        next(b for b in ui.button if b.label == "返回").click().run()
        next(b for b in ui.button if b.label == "开始定位").click().run()
        invoke.assert_not_called()
        next(b for b in ui.button if b.label == "确认调用").click().run()
        self.assertFalse(ui.exception or ui.error)
        self.assertIn("没有首轮有效拒答", ui.info[0].value)
        for label in ("返回结果列表", "人工复核（可选）"):
            next(b for b in ui.button if b.label == label).click().run()
        self.assertFalse(ui.exception or ui.error)
        self.assertEqual(ui.selectbox(key="scope").value, "全部")
        self.assertTrue(any(s.label == "审核队列" for s in ui.selectbox))
        invoke.assert_called_once()

    @patch.object(ChatOpenAI, "invoke")
    def test_blind_sample_and_auto_match(self, invoke):
        invoke.return_value = reply("未知")
        project = self.folder / "project"
        source = project / "data" / "images"
        source.mkdir(parents=True)
        path = source / self.image.name
        shutil.copy(self.image, path)
        save_results([dict(image_name=path.name, country="法国", city="里昂")], source.parent / "answers.xlsx")
        folder = create_run(project / "runs", {path.name: path})
        continue_run(folder)
        app = copy_workbench(project)
        ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()
        for label in ("历史运行", "拒答盲审"):
            next(b for b in ui.button if b.label == label).click().run()
        self.assertFalse(ui.file_uploader or ui.get("download_button") or ui.selectbox)
        ui.main.radio[-1].set_value("仅国家").run()
        ui.text_input[0].set_value("France")
        next(b for b in ui.button if b.label == "提交并查看结果").click().run()
        self.assertFalse(ui.exception or ui.error or ui.file_uploader)
        self.assertIn("城市合理拒答", ui.code[0].value)
        for label in ("返回结果列表", "人工复核（可选）"):
            next(b for b in ui.button if b.label == label).click().run()
        self.assertEqual(ui.selectbox(key="scope").value, "待处理")
        self.assertFalse(any("盲审" in opt for opt in ui.selectbox(key="scope").options))
        next(r for r in ui.radio if r.label == "选择处理方式").set_value("确认首轮").run()
        ui.button(key="save-opinion").click().run()
        self.assertEqual(restore(folder / "results.xlsx")[0]["review_status"], "确认首轮")
        self.assertEqual(restore(folder / "results.xlsx")[0]["blind_country"], "France")
        self.assertEqual(invoke.call_count, 1)

    @patch.object(ChatOpenAI, "invoke")
    def test_optional_review_after_full_refusal(self, invoke):
        # 证据不足时「同意无法定位」已涵盖未知。退出不写入，撤回只清除人工意见。
        refusal = reply("未知")
        refusal.content = json.dumps(dict(country="未知", city="未知", confidence=.1,
                                          reasoning="山体不具唯一性", evidence=[]))
        invoke.return_value = refusal
        folder = create_run(self.folder / "runs", {self.image.name: self.image})
        continue_run(folder)
        invoke.reset_mock()
        path = folder / "results.xlsx"
        before = path.read_bytes()
        ui = chinese_ui(AppTest.from_file(copy_workbench(self.folder), default_timeout=15)).run()

        def click(label):
            next(b for b in ui.button if b.label == label).click().run()
            self.assertFalse(ui.exception or ui.error)

        click("打开结果")
        click("查看依据")
        click("人工复核（可选）")
        choices = next(r for r in ui.radio if r.label == "选择处理方式")
        self.assertEqual(choices.options, ["同意无法定位", "修改地点", "稍后再看"])
        self.assertFalse(any("证据或框缺失" in c.value for c in ui.caption))
        choices.set_value("修正").run()
        ui.text_input[0].set_value("法国").run()
        click("退出复核")
        self.assertEqual(ui.session_state["page"], "定位详情")
        self.assertEqual(path.read_bytes(), before)
        click("人工复核（可选）")
        self.assertTrue(ui.button(key="save-opinion").disabled)
        next(r for r in ui.radio if r.label == "选择处理方式").set_value("确认首轮").run()
        click("保存意见")
        self.assertEqual(restore(path)[0]["review_status"], "确认首轮")
        self.assertEqual(ui.session_state["page"], "定位结果")
        click("人工复核（可选）")
        ui.selectbox(key="scope").set_value("已记录").run()
        click("撤回意见")
        self.assertEqual(restore(path), restore(BytesIO(before)))
        invoke.assert_not_called()

    @patch.object(ChatOpenAI, "invoke")
    def test_review(self, invoke):
        # 复制入口，确保模拟工作簿也只会保存到临时目录。
        invoke.side_effect = [reply("未知"), reply("巴黎", "未知", "示例街道")]
        app = copy_workbench(self.folder)
        ui = chinese_ui(AppTest.from_file(app, default_timeout=15)).run()

        def click(label):
            next(b for b in ui.button if b.label == label).click().run()
            self.assertFalse(ui.exception or ui.error)

        ui.radio(key="run_mode").set_value("单模型定位").run()
        next(r for r in ui.radio if r.label == "导入方式").set_value("选择图片").run()
        ui.file_uploader[0].upload(self.image.name, self.image.read_bytes(), "image/png").run()
        click("开始定位")
        invoke.assert_not_called()
        click("确认调用")
        self.assertTrue(any("首轮证据审核 · 已核验 0/1 条" in c.value for c in ui.caption))
        click("人工复核（可选）")
        self.assertTrue(ui.button(key="save-opinion").disabled)
        self.assertFalse(any("可能位于" in el.proto.body for el in ui.get("html")))
        question = "证据 1 是否与画面相符？"
        next(r for r in ui.radio if r.label == question).set_value("支持").run()
        self.assertTrue(any("已核验 1/1 条　支持 1" in c.value for c in ui.caption))
        self.assertFalse(restore(ui.session_state["path"])[0]["evidence_review"])
        ui.slider[0].set_value(1.2).run()
        ui.text_input[0].set_value("亮度不足").run()
        self.assertEqual(invoke.call_count, 1)
        click("使用当前图片重新识别")
        self.assertEqual(invoke.call_count, 1)
        click("确认调用")
        self.assertEqual([el.proto.body for el in ui.get("html") if "可能位于" in el.proto.body],
                         ['<small class="place-hint">可能位于示例街道</small>'])
        [r for r in ui.radio if r.label == question][1].set_value("矛盾").run()
        next(r for r in ui.radio if r.label == "选择处理方式").set_value("采纳增强").run()
        click("保存意见")
        self.assertEqual(ui.session_state["page"], "定位结果")
        self.assertFalse(any(s.label == "审核队列" for s in ui.selectbox))
        click("人工复核（可选）")
        self.assertIn("已记录 · 1", ui.selectbox(key="scope").options)
        self.assertEqual(invoke.call_count, 2)
        path = ui.session_state["path"]
        row = restore(BytesIO(path.read_bytes()))[0]
        self.assertEqual((row["city"], row["retry_city"], row["review_city"]), ("未知", "巴黎", "巴黎"))
        self.assertEqual(json.loads(row["enhancement"])["brightness"], 1.2)
        answer = self.folder / "答案.csv"
        answer.write_text(f"image_name,country,city,可定位性,来源场景\n{self.image.name},法国,巴黎,仅国家,城市\n", "utf-8")
        report = evaluate(path, answer)
        self.assertIn("错转对 1", report)
        self.assertIn("首轮证据审核 · 已核验 1/1 条　支持 1　矛盾 0", report)
        self.assertIn("城市拒答 1 张　合理 1", report)
        self.assertIn("城市 · 1 张　国家 100.00% (1/1)　城市 0.00% (0/1)", report)
        click("返回结果列表")
        click("评估准确率")
        next(u for u in ui.file_uploader if u.label == "标准答案").upload(
            answer.name, answer.read_bytes(), "text/csv").run()
        self.assertEqual(ui.code[0].value, report)
        self.assertEqual(invoke.call_count, 2)
