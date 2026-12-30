"""离线检查格式重试、失败诊断和工作簿隔离。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from openai import APIConnectionError
from httpx import Request
from PIL import Image

from predict import predict_batch, restore, retry
from tests import mock_translation
from workbench.common.token_usage import token_summary
from workbench.location.vlm import ChatOpenAI, parse_result


def answer(**changes):
    fields = dict(country="法国", city="里昂", confidence=0.9, reasoning="测试依据",
                  evidence=[dict(description="路牌", bbox=[20, 40, 200, 300])])
    return json.dumps({**fields, **changes}, ensure_ascii=False)


class FormatRetryTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mock_translation(self, self.folder)
        self.enterContext(patch.dict(os.environ, DASHSCOPE_API_KEY="offline-key", GEO_TRACE="0",
                                     DASHSCOPE_BASE_URL="https://example.invalid/v1"))
        self.invoke = self.enterContext(patch.object(ChatOpenAI, "invoke"))
        self.image = self.folder / "sample.jpg"
        Image.new("RGB", (80, 60)).save(self.image)
        self.output = self.folder / "results.xlsx"

    def predict(self, *texts):
        self.invoke.side_effect = [
            SimpleNamespace(content=text, usage_metadata=dict(input_tokens=10, output_tokens=i),
                            response_metadata={}) for i, text in enumerate(texts, 1)]
        predict_batch({self.image.name: self.image}, self.output)
        self.assertEqual(self.invoke.call_count, len(texts))
        logs = [json.loads(p.read_text("utf-8")) for p in self.folder.glob("diagnostics/*.json")]
        self.assertNotIn("offline-key", str(logs))
        self.assertNotIn("data:image/", str(logs))
        with ZipFile(self.output) as book:
            for entry in book.namelist():
                self.assertNotIn(b"PRIVATE_VALUE", book.read(entry))
        return restore(self.output)[0], sorted(logs, key=lambda item: item["attempt"])

    def test_recovers_once(self):
        invalid = '{"reasoning":"PRIVATE_VALUE",\n  }'
        row, logs = self.predict(invalid, answer())
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (20, 3))
        self.assertEqual((row["format_retries"], row["network_retries"], row["retry_status"]), (1, 0, "未执行"))
        self.assertEqual((row["city"], row["review_status"]), ("里昂", "自动完成"))
        self.assertEqual([(d["attempt"], d["raw_response"]) for d in logs], [(1, invalid)])
        self.assertRegex(logs[0]["error"], r"2\s*行.*3\s*列")
        self.assertNotIn("PRIVATE_VALUE", logs[0]["error"])

    def test_partial_usage_by_direction(self):
        self.invoke.side_effect = [
            SimpleNamespace(content="bad", usage_metadata=dict(input_tokens=12), response_metadata={}),
            SimpleNamespace(content=answer(), usage_metadata=dict(input_tokens=15, output_tokens=8),
                            response_metadata={"cost": 1})]
        predict_batch({self.image.name: self.image}, self.output)
        row, = restore(self.output)
        self.assertNotIn("cost", row)
        self.assertEqual(row["input_tokens"], 27)
        self.assertIsNone(row["output_tokens"])
        summary, = token_summary([row])
        self.assertEqual((summary["输入 Token"], summary["输出 Token"]), ("27", "8（部分）"))

    def test_failed_enhancement_counted_once_before_and_after_success(self):
        row, _ = self.predict(answer())
        self.invoke.side_effect = [
            SimpleNamespace(content=text, usage_metadata=dict(input_tokens=10, output_tokens=1),
                            response_metadata={}) for text in ("bad", "bad", answer())]
        for expected in ("30", "40"):
            retry(row, self.image.read_bytes(), {"brightness": 1.2}, "偏暗", output=self.output)
            self.assertEqual(token_summary([row])[0]["输入 Token"], expected)

    def test_stops_after_two_invalid_responses(self):
        texts = [answer(confidence=2), answer(confidence="PRIVATE_VALUE")]
        row, logs = self.predict(*texts)
        self.assertEqual((row["format_retries"], row["review_status"]), (1, "待审核"))
        self.assertRegex(row["reasoning"], r"^技术失败.*confidence")
        self.assertEqual([(d["attempt"], d["raw_response"]) for d in logs], list(enumerate(texts, 1)))
        for log in logs:
            self.assertIn("confidence", log["error"])
            self.assertNotIn("PRIVATE_VALUE", log["error"])

    def test_missing_field_names_only(self):
        raw = json.loads(answer(reasoning="PRIVATE_VALUE"))
        del raw["city"]
        with self.assertRaisesRegex(ValueError, "city") as error:
            parse_result(json.dumps(raw))
        self.assertNotIn("PRIVATE_VALUE", str(error.exception))

    def test_private_content_blocks_and_enhancement(self):
        hidden = dict(type="reasoning", text="PRIVATE_VALUE")
        row, logs = self.predict([hidden, dict(type="text", text="bad JSON")], answer())
        self.assertEqual(logs[0]["raw_response"], "bad JSON")
        self.assertNotIn("PRIVATE_VALUE", str(logs))
        self.invoke.side_effect = [SimpleNamespace(content=text, usage_metadata={}, response_metadata={})
                                   for text in ("{}", answer())]
        retry(row, self.image.read_bytes(), {"brightness": 1.2}, "偏暗", output=self.output)
        self.assertEqual((row["retry_status"], row["retry_format_retries"]), ("成功", 1))
        self.assertEqual(len(list(self.folder.glob("diagnostics/*增强*.json"))), 1)
        if os.name == "posix":
            for path in [self.folder / "diagnostics", *self.folder.glob("diagnostics/*.json")]:
                self.assertEqual(path.stat().st_mode & 0o077, 0)

    @patch("workbench.location.vlm.time.sleep")
    def test_shared_network_budget(self, sleep):
        network_error = APIConnectionError(request=Request("POST", "https://example.invalid"))
        bad = SimpleNamespace(content="{}", usage_metadata={}, response_metadata={})
        self.invoke.side_effect = [network_error, bad, network_error, network_error]
        row = predict_batch({"a.jpg": self.image}, self.output)[0]
        self.assertEqual((self.invoke.call_count, sleep.call_count), (4, 2))
        self.assertEqual((row["format_retries"], row["network_retries"]), (1, 2))
        self.assertIn("技术失败 · 接口调用失败", row["reasoning"])

    def test_abstention_and_bad_box_need_no_retry(self):
        for text in (answer(country="未知", city="未知", confidence=0.1, evidence=[]),
                     answer(evidence=[dict(description="路牌", bbox=[0, 0, 1400, 200])])):
            with self.subTest(text=text):
                self.invoke.reset_mock()
                row, logs = self.predict(text)
                self.assertEqual((row["format_retries"], row["review_status"], logs), (0, "待审核", []))
                self.assertFalse(row["reasoning"].startswith("技术失败"))
