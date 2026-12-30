"""用本地假响应贯通两套 SDK、断点、复用、工作簿和命令行。拒绝任何外连。"""

import json
import os
import runpy
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from tests import mock_translation

import httpx2 as httpx
from openpyxl import Workbook, load_workbook
from PIL import Image

from evaluate import evaluate_report
from predict import FUSION_DETAILS, STANDARD, restore, retry, save_results, workbook_bytes
from workbench.evaluation.risk import screen
from workbench.common.token_usage import token_summary
from workbench.common.run_history import continue_run, create_run, preview_result_reuse, read_run
from workbench.location.vlm import ConfigurationError


def legacy_book(path):
    """用双表时代的固定列构造旧文件，避免依赖当前导出布局。"""
    rows = restore(path)
    book = Workbook()
    book.active.title = "标准结果"
    for sheet, keys in [(book.active, STANDARD), (book.create_sheet("完整记录"), FUSION_DETAILS)]:
        sheet.append(keys)
        for row in rows:
            sheet.append([row.get(key) for key in keys])
    return book


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("测试禁止联网")))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("测试禁止联网")))
        self.enterContext(patch.dict(os.environ, DASHSCOPE_API_KEY="dash-offline-only",
            DASHSCOPE_BASE_URL="https://example.invalid/v1", GEO_TRACE="0", OPENAI_API_KEY="gpt-offline-only",
            VLM_MODEL_A="qwen3.6-plus", VLM_MODEL_B="kimi-k2.6", JUDGE_MODEL="gpt-6.2-sol",
            JUDGE_REASONING_EFFORT="medium", GPT_BACKEND="api"))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.translator = mock_translation(self, self.root)
        (self.root / "inputs").mkdir()
        self.path = self.root / "inputs" / "原图.jpg"
        Image.new("RGB", (120, 80), "gray").save(self.path)
        self.sources = {self.path.name: self.path}
        self.calls = []
        self.models = []
        self.missing_usage = set()
        self.invalid = []
        self.risk = ("none", "无")
        self.block = None
        self.enterContext(patch.object(httpx.Client, "send", side_effect=self.respond))

    def respond(self, request, **kwargs):
        """HTTP 传输为本地模拟，覆盖真实 SDK 请求序列化和回复解析。"""
        body = json.loads(request.content)
        self.models.append(body["model"])
        self.assertNotIn(self.path.name, str(body))
        if request.url.host == "example.invalid":
            self.assertEqual(request.headers["authorization"], "Bearer dash-offline-only")
            stage = "B" if body["model"] == os.environ["VLM_MODEL_B"] else "A"
            self.calls.append(stage)
            if self.block == stage:
                return httpx.Response(403, json={"error": {"message": "机密"}}, request=request)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            if body["model"].startswith("kimi-"):
                self.assertNotIn("temperature", body)
            self.assertNotIn("独立预测", str(body))
            data = dict(country="法国", city="里昂" if stage == "A" else "巴黎", confidence=0.74,
                        reasoning="独立预测 " + stage, evidence=[dict(description="路牌", bbox=[0, 0, 500, 500])])
            text = "bad" if stage in self.invalid else json.dumps(data)
            reply = dict(id="mock", created=1, object="chat.completion", model=body["model"],
                         choices=[dict(index=0, finish_reason="stop", message=dict(role="assistant", content=text))],
                         usage=dict(prompt_tokens=1000, completion_tokens=100, total_tokens=1100))
        else:
            self.assertEqual(request.url.host, "api.openai.com")
            self.assertEqual(request.headers["authorization"], "Bearer gpt-offline-only")
            self.assertEqual(request.url.path, "/v1/responses")
            self.assertEqual(body["model"], os.environ["JUDGE_MODEL"])
            if os.environ["JUDGE_REASONING_EFFORT"]:
                self.assertEqual(body["reasoning"]["effort"], os.environ["JUDGE_REASONING_EFFORT"])
            else:
                self.assertNotIn("reasoning", body)
            stage = body["text"]["format"]["name"]
            self.calls.append(stage)
            if self.block == stage:
                return httpx.Response(429, json={"error": {"message": "机密"}}, request=request)
            content = body["input"][0]["content"]
            refs = ["E1", "E2"]
            if stage == "visual":
                self.assertNotIn("独立预测", str(content))
                self.assertEqual(sum(part["type"] == "input_image" for part in content), 3)
                data = dict(scene="街景", observations=[dict(ref=r, observation="小字") for r in refs])
            else:
                self.assertIn("独立预测", str(content))
                self.assertNotIn("qwen", str(content))
                self.assertNotIn("0.74", str(content))
                data = dict(candidate="A", level="城市级", selected=refs, confidence=0.8, reasoning="路牌有依据",
                            supplement_country=None, country_clue=None,
                            district_ref=None, locality_ref=None, risk_code=self.risk[0], risk_reason=self.risk[1],
                            reviews=[dict(ref=r, quote=None, verdict="支持", reason="文字") for r in refs])
            text = "{}" if stage in self.invalid else json.dumps(data)
            reply = dict(id="resp_mock", created_at=1, object="response", status="completed", model=body["model"],
                         output=[dict(id="msg", role="assistant", status="completed", type="message",
                                      content=[dict(type="output_text", text=text, annotations=[])])],
                         usage=dict(input_tokens=100, output_tokens=10, total_tokens=110))
        if stage in self.missing_usage:
            reply.pop("usage")
        return httpx.Response(200, request=request, json=reply)

    def new_run(self, **kw):
        return create_run(self.root, self.sources, fusion=True, **kw)

    def test_kimi_strength_separates_old_results_but_allows_unchanged_a(self):
        from workbench.evaluation.calibration import signature_for
        from workbench.location.fusion import model_label
        from workbench.location.vlm import KIMI_PRO, KIMI_HIGH

        self.enterContext(patch.dict(os.environ, VLM_MODEL_B=KIMI_PRO))
        original = self.new_run()
        # 重现旧批次只记录模型 ID、未指定 Kimi 推理强度的清单。
        manifest = original / "progress.json"
        plan = json.loads(manifest.read_text())
        plan["fusion"]["b"] = KIMI_PRO
        plan["model"] = model_label(plan["fusion"])
        manifest.write_text(json.dumps(plan))
        old, = continue_run(original)
        self.assertEqual(json.loads(old["fusion_b"])["model"], KIMI_PRO)
        previous = read_run(original)
        content = previous.path.read_bytes()
        preview = preview_result_reuse(self.sources, previous)
        self.assertEqual((len(preview.matches), len(preview.mismatched)), (0, 1))
        with self.assertRaisesRegex(ValueError, "推理强度"):
            self.new_run(reuse_b=original)
        self.calls.clear()
        fresh = self.new_run(reuse_a=original)
        row, = continue_run(fresh)
        self.assertEqual(self.calls, ["B", "visual", "decision"])
        self.assertEqual(json.loads(row["fusion_b"])["model"], KIMI_HIGH)
        self.assertEqual(json.loads(row["fusion_b"])["model_returned"], KIMI_PRO)
        self.assertEqual(json.loads(row["fusion_audit"])["effort"], "medium")
        self.assertEqual(old["prompt_version"], row["prompt_version"])
        def signature(r):
            return signature_for(r["model"], r["prompt_version"], json.loads(r["fusion_audit"]), r)
        self.assertNotEqual(signature(old), signature(row))
        new_preview = preview_result_reuse(self.sources, read_run(fresh))
        self.assertEqual(new_preview.remaining, 0)
        self.assertEqual(previous.path.read_bytes(), content)

    def test_local_names_through_judge_translation_reuse_and_export(self):
        self.enterContext(patch("workbench.location.translate.CACHE", self.root / "names.sqlite3"))
        replies = dict(places=[dict(id=1, country=["法国"], city=["里昂", "里翁"])])
        request = self.enterContext(patch("workbench.location.translate._request", return_value=(json.dumps(replies), 90, 17)))
        raw = dict(country="France", city="Lyon", confidence=.75, reasoning="独立预测",
                   evidence_details=json.dumps([dict(id=1, description="路牌", bbox=[1, 1, 500, 500])]))
        locator = self.enterContext(patch("workbench.location.vlm.Locator.locate", return_value=raw))
        folder = self.new_run()
        events = []
        continue_run(folder, lambda stage, value=None: events.append(stage))
        self.assertLess(events.index("融合裁决"), events.index("地名翻译"))
        self.assertLess(events.index("地名翻译"), events.index("正在保存结果"))
        config = read_run(folder).plan["translation"]
        self.assertEqual((config["translation_backend"], config["translation_model"]), ("api", "gpt-6.2-sol"))
        request.assert_called_once_with(config, [dict(id=1, country="France", city="Lyon")])
        stage = json.loads((folder / "stages" / "00000.json").read_text())
        self.assertEqual(stage["decision"][0]["city"], "Lyon")
        row, = read_run(folder).rows
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (290, 37))
        self.assertEqual((row["city"], row["city_original"]), ("里昂", "Lyon"))
        for key in ("fusion_a", "fusion_b"):
            self.assertEqual(json.loads(row[key])["city_original"], "Lyon")
        book = load_workbook(folder / "results.xlsx")
        self.assertEqual([c.value for c in book.active[1][:9]],
                         STANDARD + ["country_original", "city_original", "country_aliases", "city_aliases"])
        self.assertEqual(book.active.max_column, len({c.value for c in book.active[1]}))
        book.close()
        standard = workbook_bytes([row], standard_only=True)
        book = load_workbook(BytesIO(standard))
        self.assertEqual([c.value for c in book.active[1]], STANDARD)
        self.assertEqual(book.active["C2"].value, "里昂")
        book.close()
        with self.assertRaisesRegex(ValueError, "五列"):
            restore(BytesIO(standard))
        answers = self.root / "labels.csv"
        answers.write_text("image_name,country,city\n原图.jpg,法国,里翁\n")
        report = evaluate_report(folder / "results.xlsx", answers)
        self.assertEqual(report.metrics["城市准确率"], "0.00% (0/1)")
        self.assertEqual(report.alias_metrics["城市准确率"], "100.00% (1/1)")
        self.assertIn("地名翻译 · gpt-6.2-sol　输入 90 Token　输出 17 Token", report.text)
        copy = self.new_run(reuse_a=folder, reuse_b=folder)
        snapshot = json.loads((copy / "candidates.json").read_text())
        for role in ("a", "b"):
            candidate = snapshot[role][self.path.name]
            self.assertEqual(candidate["city"], "Lyon")
            self.assertNotIn("city_aliases", candidate)
        continue_run(copy)
        saved, = read_run(copy).rows
        self.assertEqual((saved["city"], saved["input_tokens"], saved["translation_input_tokens"]), ("里昂", 200, 0))
        self.assertEqual(locator.call_count, 2)
        request.assert_called_once()

    def test_full_pipeline_and_export(self):
        folder = self.new_run(blind_first=True)
        row, = continue_run(folder)
        self.assertCountEqual(self.calls[:2], ["A", "B"])
        self.assertEqual(self.calls[2:], ["visual", "decision"])
        audit = json.loads(row["fusion_audit"])
        self.assertEqual((row["city"], audit["decision"]), ("里昂", "融合"))
        self.assertEqual([e["description"] for e in json.loads(row["evidence_details"])], ["文字", "文字"])
        self.assertEqual([e["observation"] for e in audit["observations"]["observations"]], ["小字", "小字"])
        self.translator.assert_called_once()
        self.assertCountEqual(self.translator.call_args.args[1],
                              [dict(id=1, country="法国", city="里昂"), dict(id=2, country="法国", city="巴黎")])
        for key in ("fusion_a", "fusion_b"):
            self.assertEqual(json.loads(json.loads(row[key])["evidence_details"])[0]["description"], "路牌")
            self.assertEqual((row[key+"_input_tokens"], row[key+"_output_tokens"]), (1000, 100))
        self.assertEqual((row["judge_input_tokens"], row["judge_output_tokens"]), (200, 20))
        self.assertNotIn("rates", audit)
        self.assertFalse(any("micro_usd" in c for c in audit["calls"]))
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (2200, 220))
        self.assertTrue(screen(row).disagreement)
        self.assertEqual(row["review_status"], "自动完成")
        self.assertEqual(row["risk_title"], "未标记")
        self.assertNotIn("blind_level", row)
        run = read_run(folder)
        loaded = run.rows[0]
        self.assertTrue(run.plan["blind_first"])
        self.assertFalse(any("cost" in k for k in loaded))
        self.assertEqual(loaded["fusion_audit"], row["fusion_audit"])
        self.assertEqual(list(loaded)[:5], STANDARD)
        with self.assertRaisesRegex(ValueError, "增强"):
            retry(loaded, b"any", {}, "")
        loaded["review_comment"] = "抽查"
        save_results(run.rows, run.path)
        self.assertEqual(restore(run.path)[0]["fusion_b"], row["fusion_b"])
        answers = self.root / "answers.csv"
        answers.write_text("image_name,country,city\n原图.jpg,法国,里昂\n","utf-8")
        report = evaluate_report(run.path, answers)
        self.assertIn("100.00%", report.text)
        self.assertIn("kimi-k2.6　输入 1,000 Token　输出 100 Token", report.text)
        self.assertIn("gpt-6.2-sol　输入 200 Token　输出 20 Token", report.text)
        self.assertEqual([r["城市准确率"] for r in report.fusion], ["100.00% (1/1)", "0.00% (0/1)", "100.00% (1/1)"])
        for file in folder.rglob("*.json"):
            self.assertNotIn("offline-only", file.read_text())
            self.assertNotIn("data:image", file.read_text())
        continue_run(folder)
        self.assertEqual(len(self.calls), 4)

    def test_flagged_export_and_older_workbook(self):
        self.risk = ("city", "路牌无法区分相邻城市")
        folder = self.new_run()
        row, = continue_run(folder)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(row["review_status"], "待审核")
        path = folder / "results.xlsx"
        saved, = restore(path)
        self.assertEqual((saved["risk_title"], saved["risk_reason"]), ("城市依据不足", self.risk[1]))
        book = load_workbook(path)
        self.assertEqual(book.sheetnames, ["定位结果"])
        self.assertEqual([c.value for c in book.active[1][:5]], STANDARD)
        book.close()
        book = legacy_book(path)
        sheet = book["完整记录"]
        names = [c.value for c in sheet[1]]
        self.assertEqual(names[-2:], ["risk_title", "risk_reason"])
        sheet.delete_cols(len(names) - 1, 2)
        cell = sheet.cell(2, names.index("fusion_audit") + 1)
        old = json.loads(cell.value)
        for key in ("risk_code", "risk_reason"):
            old.pop(key)
        cell.value = json.dumps(old)
        book.save(path)
        book.close()
        legacy, = restore(path)
        self.assertFalse(screen(legacy).assessable)
        self.assertTrue(screen(legacy).disagreement)
        self.assertEqual(len(self.calls), 4)

    def test_reuse_across_names_and_preserve_human_notes(self):
        original = self.new_run()
        continue_run(original)
        run = read_run(original)
        run.rows[0].update(review_city="私人意见", blind_city="盲审答案")
        save_results(run.rows, run.path)
        self.sources = {"换名.jpg": self.path.read_bytes()}
        copied = self.new_run(reuse_a=original, reuse_b=run.path)
        self.assertNotIn("私人意见", (copied / "candidates.json").read_text())
        self.assertNotIn("盲审答案", (copied / "candidates.json").read_text())
        self.calls.clear()
        with patch.dict(os.environ, DASHSCOPE_API_KEY=""):
            row, = continue_run(copied)
        self.assertEqual(self.calls, ["visual", "decision"])
        self.assertEqual(row["input_tokens"], 200)
        self.assertTrue(json.loads(row["fusion_a"])["reused"])
        self.sources = {self.path.name: b"another"}
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.new_run(reuse_a=original)

    def test_reuse_single_then_only_run_judge(self):
        with patch.dict(os.environ, VLM_MODEL="qwen3.6-plus"):
            source = create_run(self.root, self.sources)
            continue_run(source)
        self.assertEqual(self.calls, ["A"])
        copied = self.new_run(reuse_a=source)
        row, = continue_run(copied)
        self.assertEqual(self.calls, ["A", "B", "visual", "decision"])
        self.assertEqual(row["input_tokens"], 1200)
        both = self.new_run(reuse_a=source, reuse_b=copied)
        result, = continue_run(both)
        self.assertEqual(self.calls[4:], ["visual", "decision"])
        self.assertEqual((result["fusion_a_input_tokens"], result["fusion_b_output_tokens"]), (0, 0))
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (200, 20))

    def test_full_reuse_renamed_image_survives_interruption(self):
        original = self.new_run()
        continue_run(original)
        added = self.root / "新增.jpg"
        Image.new("RGB", (120, 80), "navy").save(added)
        self.sources = {added.name: added, "换名.jpg": self.path.read_bytes()}
        preview = preview_result_reuse(self.sources, read_run(original))
        self.assertEqual(preview.matches, {"换名.jpg": self.path.name})
        self.assertEqual(preview.remaining, 1)
        copied = self.new_run(reuse_results=preview)
        self.calls.clear()
        self.block = "decision"
        with self.assertRaises(ConfigurationError):
            continue_run(copied)
        saved, = read_run(copied).rows
        self.assertEqual(saved["image_name"], "换名.jpg")
        self.assertEqual(json.loads(saved["fusion_audit"])["carried_from"], original.name)
        self.block = None
        rows = continue_run(copied)
        self.assertEqual([r["image_name"] for r in rows], list(self.sources))
        self.assertCountEqual(self.calls, ["A", "B", "visual", "decision", "decision"])

    def test_full_reuse_checks_settings_and_refreshes_before_start(self):
        original = self.new_run()
        continue_run(original)
        run = read_run(original)
        preview = preview_result_reuse(self.sources, run)
        with self.assertRaises(ValueError):
            self.new_run(reuse_results=preview, reuse_b=original)
        for changed in (patch("workbench.location.judge.VERSION", "other"), patch.dict(os.environ, JUDGE_REASONING_EFFORT="low")):
            with changed:
                mismatch = preview_result_reuse(self.sources, run)
                self.assertEqual(mismatch.mismatched, (self.path.name,))
                self.assertFalse(mismatch.matches)
                with self.assertRaises(ValueError):
                    self.new_run(reuse_results=preview)
        with patch.dict(self.sources, {self.path.name: b"changed"}), self.assertRaises(ValueError):
            self.new_run(reuse_results=preview)
        run.rows[0]["review_comment"] = "预览后补充的意见"
        save_results(run.rows, run.path)
        with self.assertRaises(ValueError):
            self.new_run(reuse_results=preview)
        self.assertEqual(len(self.calls), 4)

    def test_full_reuse_rejects_degraded_and_failed_results(self):
        for self.invalid in (["A"], ["A", "B"], ["visual"]):
            with self.subTest(invalid=self.invalid):
                original = self.new_run()
                continue_run(original)
                preview = preview_result_reuse(self.sources, read_run(original))
                self.assertEqual(preview.unusable, (self.path.name,))
                self.assertFalse(preview.matches)
                with self.assertRaises(ValueError):
                    self.new_run(reuse_results=preview)

    def test_pause_and_aggregate_tokens_across_images(self):
        self.sources["另一个文件.jpg"] = self.path.read_bytes()
        folder = self.new_run()

        def pause_after_first(stage, value=None):
            if stage == "已保存":
                (folder / ".pause").touch()

        self.assertEqual(len(continue_run(folder, pause_after_first)), 1)
        self.assertEqual(read_run(folder).plan["status"], "已暂停")
        self.assertEqual(len(self.calls), 4)
        rows = continue_run(folder)
        self.assertEqual([r["image_name"] for r in rows], list(self.sources))
        self.assertEqual(len(self.calls), 8)
        self.assertEqual([(r["输入 Token"], r["输出 Token"]) for r in token_summary(rows)],
                         [("2,000", "200"), ("2,000", "200"), ("400", "40")])

    def test_resume_marks_partial_usage(self):
        folder = self.new_run()
        self.assertNotIn("budget_usd", read_run(folder).plan["fusion"])
        self.block = "decision"
        with self.assertRaises(ConfigurationError) as err:
            continue_run(folder)
        self.assertNotIn("机密", str(err.exception))
        self.assertEqual(read_run(folder).remaining, 1)
        self.assertEqual(len(self.calls), 4)
        with patch("workbench.location.judge.VERSION", "new-version"):
            with self.assertRaisesRegex(ConfigurationError, "不能跨版本续跑"):
                continue_run(folder)
        self.assertEqual(len(self.calls), 4)
        with patch.dict(os.environ, JUDGE_REASONING_EFFORT="low"):
            with self.assertRaisesRegex(ConfigurationError, "推理强度"):
                continue_run(folder)
        self.block = None
        row, = continue_run(folder)
        self.assertEqual(self.calls[2:], ["visual", "decision", "decision"])
        self.assertIsNone(row["judge_input_tokens"])
        self.assertEqual(token_summary([row])[-1]["输入 Token"], "200（部分）")
        self.assertEqual(row["format_retries"], 0)

    def test_model_slots_and_custom_names(self):
        with patch.dict(os.environ, VLM_MODEL="single-only", VLM_MODEL_A="first-vlm", VLM_MODEL_B="second-vlm",
                        JUDGE_MODEL="custom-judge", JUDGE_REASONING_EFFORT=""):
            continue_run(create_run(self.root, self.sources))
            row, = continue_run(self.new_run())
        self.assertEqual(self.models[0], "single-only")
        self.assertCountEqual(self.models[1:3], ["first-vlm", "second-vlm"])
        self.assertEqual(self.models[3:], ["custom-judge", "custom-judge"])
        self.assertEqual([r["模型"] for r in token_summary([row])], ["first-vlm", "second-vlm", "custom-judge"])

    def test_missing_first_observation_usage(self):
        self.missing_usage.add("visual")
        folder = self.new_run()
        continue_run(folder)
        row, = read_run(folder).rows
        self.assertIsNone(row["judge_input_tokens"])
        self.assertIsNone(row["output_tokens"])
        self.assertEqual(token_summary([row])[-1]["输出 Token"], "10（部分）")
        self.assertEqual(row["fusion_a_output_tokens"], 100)

    def test_missing_usage_is_distinct_from_zero(self):
        self.missing_usage.update(["visual", "decision", "B"])
        folder = self.new_run()
        continue_run(folder)
        row, = read_run(folder).rows
        self.assertIsNone(row["judge_input_tokens"])
        self.assertEqual(token_summary([row])[-1]["输入 Token"], "未返回")
        self.assertEqual(token_summary([row])[1]["输出 Token"], "未返回")
        self.assertEqual(row["city"], "里昂")

    def test_legacy_interrupted_batch_resumes_without_reservation(self):
        folder = self.new_run()
        self.block = "decision"
        with self.assertRaises(ConfigurationError):
            continue_run(folder)
        # 旧版清单和阶段文件可能包含已经停用的费用设置与临时估算。
        manifest = folder / "progress.json"
        old = json.loads(manifest.read_text())
        old["fusion"]["rates"] = [2, 10]
        old["fusion"]["budget_usd"] = 0.01
        manifest.write_text(json.dumps(old))
        stage = folder / "stages" / "00000.json"
        saved = json.loads(stage.read_text())
        saved["calls"][-1].update(micro_usd=80960, estimated_only=True)
        stage.write_text(json.dumps(saved))
        self.block = None
        row, = continue_run(folder)
        self.assertEqual(self.calls[2:], ["visual", "decision", "decision"])
        self.assertNotIn("micro_usd", row["fusion_audit"])
        self.assertNotIn("rates", read_run(folder).plan["fusion"])
        self.assertNotIn("budget_usd", row["fusion_audit"])

    def test_bad_candidate_and_unreadable_image(self):
        self.invalid = ["A"]
        row, = continue_run(self.new_run())
        self.assertEqual((self.calls.count("A"), self.calls.count("B"), len(self.calls)), (2, 1, 3))
        self.assertEqual((row["city"], row["review_status"], row["judge_input_tokens"]), ("巴黎", "待审核", 0))
        self.assertEqual(row["fusion_a_input_tokens"], 2000)
        self.assertEqual(token_summary([row])[-1]["输入 Token"], "0（未调用）")
        self.assertIn("降级", row["fusion_audit"])
        self.invalid.append("B")
        row, = continue_run(self.new_run())
        self.assertTrue(row["reasoning"].startswith("技术失败"))
        self.sources = {"bad.jpg": b"bad"}
        self.calls.clear()
        row, = continue_run(self.new_run())
        self.assertTrue(row["reasoning"].startswith("技术失败"))
        self.assertEqual(self.calls, [])

    def test_invalid_judge_counted_once_and_no_result_leak(self):
        self.invalid = ["visual"]
        row, = continue_run(self.new_run())
        self.assertEqual(self.calls[2:], ["visual", "visual"])
        self.assertEqual(row["format_retries"], 1)
        self.assertEqual((row["judge_input_tokens"], row["judge_output_tokens"]), (200, 20))
        self.assertTrue(row["reasoning"].startswith("技术失败"))
        self.assertEqual(json.loads(row["fusion_audit"])["decision"], "技术失败")

    def test_missing_secret_and_interruption_at_candidate(self):
        folder = self.new_run()
        for key in ("OPENAI_API_KEY", "DASHSCOPE_API_KEY"):
            with patch.dict(os.environ, {key: ""}):
                with self.assertRaisesRegex(ConfigurationError, key):
                    continue_run(folder)
        self.assertFalse(self.calls)
        self.block = "B"
        with self.assertRaises(ConfigurationError):
            continue_run(folder)
        self.block = None
        continue_run(folder)
        self.assertEqual(self.calls.count("A"), 1)
        self.assertEqual(self.calls.count("B"), 2)

    def test_reject_damaged_archive_and_inconsistent_tokens(self):
        folder = self.new_run()
        row, = continue_run(folder)
        for change in (dict(fusion_a="[]"), dict(fusion_audit="{"), dict(judge_input_tokens=0), dict(fusion_b_output_tokens=45)):
            with self.subTest(change=change):
                save_results([dict(row, **change)], folder / "results.xlsx")
                with self.assertRaisesRegex(ValueError, "融合记录"):
                    read_run(folder)
        self.assertEqual(len(self.calls), 4)

    def test_legacy_fusion_export(self):
        folder = self.new_run()
        expected = token_summary(continue_run(folder))
        path = folder / "old.xlsx"
        book = legacy_book(folder / "results.xlsx")
        sheet = book["完整记录"]
        names = [c.value for c in sheet[1]]
        sheet.delete_cols(names.index("risk_title") + 1, 2)
        for key in ("token_details", "retry_token_details"):
            sheet.cell(1, names.index(key) + 1).value = key.replace("token_details", "cost")
        for key in ("fusion_a", "fusion_b", "fusion_audit"):
            cell = sheet.cell(2, names.index(key) + 1)
            record = json.loads(cell.value)
            if key == "fusion_audit":
                record["rates"] = [2, 10]
                for call in record["calls"]:
                    call["micro_usd"] = 300
            else:
                record.pop("token_details")
                record["cost"] = None
            cell.value = json.dumps(record, ensure_ascii=False)
        sheet.delete_cols(names.index("fusion_a_input_tokens") + 1, 4)
        sheet.cell(1, sheet.max_column + 1, "judge_cost_usd")
        sheet.cell(2, sheet.max_column, 0.0006)
        book.save(path)
        book.close()
        original = path.read_bytes()
        rows = restore(path)
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(token_summary(rows), expected)
        self.assertEqual(rows[0]["fusion_b_input_tokens"], 1000)
        upgraded = folder / "updated.xlsx"
        save_results(rows, upgraded)
        converted = restore(upgraded)
        self.assertEqual(token_summary(converted), expected)
        for key in ("cost", "micro_usd", "rates"):
            self.assertNotIn(key, json.dumps(converted))

    def test_command_line_resume(self):
        output = self.root / "test.xlsx"
        script = str(Path(__file__).resolve().parents[1] / "predict.py")
        args = [script, "--fusion", "--input_dir", str(self.path.parent), "--output", str(output)]
        with patch.object(sys, "argv", args):
            runpy.run_path(script, run_name="__main__")
        self.assertEqual(restore(output)[0]["city"], "里昂")
        with patch.object(sys, "argv", [*args, "--resume", "--overwrite"]):
            runpy.run_path(script, run_name="__main__")
        self.assertEqual(len(self.calls), 4)
