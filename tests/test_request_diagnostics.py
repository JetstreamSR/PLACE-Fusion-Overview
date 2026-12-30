"""模拟定位接口错误，不读取真实图片或发送请求。"""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx2 as httpx
import openai
from PIL import Image

from predict import run_once
from workbench.common.run_history import continue_run, create_run
from tests import mock_translation
from workbench.location.vlm import ChatOpenAI, ConfigurationError, Locator


PRIVATE = "sk-PRIVATE /home/private/photo.png data:image/jpeg;base64,SECRET_PROMPT"


class RequestDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "results.xlsx"
        self.path = self.root / "PRIVATE_NAME.png"
        Image.new("RGB", (80, 60), "gray").save(self.path)
        self.enterContext(patch.dict(os.environ, DASHSCOPE_API_KEY="sk-PRIVATE", GEO_TRACE="0",
            DASHSCOPE_BASE_URL="https://example.invalid/v1", VLM_MODEL="qwen3.6-plus",
            VLM_MODEL_A="qwen3.6-plus", VLM_MODEL_B="kimi-k2.6", JUDGE_MODEL="mock"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        self.sleep = self.enterContext(patch("workbench.location.vlm.time.sleep"))
        mock_translation(self, self.root)
        self.request = httpx.Request("POST", "https://example.invalid/PRIVATE")

    def logs(self, folder=None):
        records = []
        for path in (folder or self.root).glob("diagnostics/*.json"):
            raw = path.read_text("utf-8")
            self.assertNotRegex(raw + path.name, r"PRIVATE|SECRET_PROMPT|/home/|data:image|example\.invalid")
            record = json.loads(raw)
            self.assertEqual(record["image_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
            if "category" in record:
                self.assertNotIn("raw_response", record)
            records.append(record)
        return sorted(records, key=lambda log: log["attempt"])

    def test_timeouts(self):
        with patch("workbench.location.vlm.ChatOpenAI") as client:
            for name in ("qwen3.6-plus", "Qwen-VL", "kimi-k2.6", "other"):
                Locator(model=name)
                self.assertEqual(client.call_args.kwargs["timeout"], 240)
                self.assertEqual(client.call_args.kwargs["max_retries"], 0)

    def test_400_from_both_locators(self):
        def respond(request, **kwargs):
            model = json.loads(request.content)["model"]
            code = "DataInspectionFailed" if model.startswith("qwen") else "invalid_image_size"
            return httpx.Response(400, request=request, headers={"x-request-id": "PRIVATE"},
                                  json={"error": dict(message=PRIVATE, code=code, type=PRIVATE, param=PRIVATE)})

        folder = create_run(self.root, {self.path.name: self.path}, fusion=True, gpt_backend="api")
        with patch.object(httpx.Client, "send", side_effect=respond) as send, patch("workbench.location.judge.Judge") as judge:
            row, = continue_run(folder)
        self.assertEqual(send.call_count, 2)
        judge.return_value.request.assert_not_called()
        logs = self.logs(folder)
        self.assertCountEqual([(r["model"], r["status_code"], r["category"], r["attempt"]) for r in logs],
                              [("qwen3.6-plus", 400, "content_filter", 1), ("kimi-k2.6", 400, "image_size", 1)])
        self.assertIn("内容审核", json.loads(row["fusion_a"])["reasoning"])
        self.assertIn("图片尺寸", json.loads(row["fusion_b"])["reasoning"])
        self.assertNotIn("PRIVATE", row["fusion_a"] + row["fusion_b"])

    def test_request_number_and_format_retry_are_independent(self):
        timeout = openai.APITimeoutError(request=self.request)
        invalid = SimpleNamespace(content="{}", usage_metadata={}, response_metadata={})
        limit = openai.RateLimitError(PRIVATE, response=httpx.Response(429, request=self.request), body=None)
        with patch.object(ChatOpenAI, "invoke", side_effect=[timeout, invalid, limit, timeout]) as invoke:
            result = run_once(Locator(), self.path, output=self.output)
        self.assertEqual((invoke.call_count, self.sleep.call_count), (4, 2))
        self.assertEqual((result["format_retries"], result["network_retries"]), (1, 2))
        self.assertIn("超时", result["reasoning"])
        logs = self.logs()
        self.assertEqual([(r["attempt"], r["raw_response"]) for r in logs if "raw_response" in r], [(1, "{}")])
        self.assertEqual([(r["attempt"], r["status_code"], r["category"]) for r in logs if "category" in r],
                         [(1, None, "timeout"), (3, 429, "rate_limit"), (4, None, "timeout")])

    def test_unrecognized_400_and_unsafe_model(self):
        error = openai.BadRequestError(PRIVATE, response=httpx.Response(400, request=self.request),
                                       body={"error": dict(message=[PRIVATE], code=PRIVATE, type=PRIVATE)})
        with patch.object(ChatOpenAI, "invoke", side_effect=error):
            result = run_once(Locator(model="x/PRIVATE"), self.path, output=self.output)
        self.assertEqual(result["network_retries"], 0)
        self.assertNotIn("PRIVATE", result["reasoning"])
        record, = self.logs()
        self.assertEqual(record["category"], "bad_request")
        self.assertIn("未识别", record["error"])

    def test_known_400_reasons_and_malformed_response(self):
        for marker, expected in (("context_length_exceeded", "上下文长度"), ("InvalidParameter", "参数"),
                                 ("failed to decode image", "解码失败")):
            error = openai.BadRequestError(PRIVATE, response=httpx.Response(400, request=self.request),
                                           body={"message": marker + PRIVATE})
            with patch.object(ChatOpenAI, "invoke", side_effect=error):
                result = run_once(Locator(), self.path, output=self.output)
            self.assertIn(expected, result["reasoning"])
        with patch.object(ChatOpenAI, "invoke", side_effect=IndexError(PRIVATE)):
            run_once(Locator(), self.path, output=self.output)
        self.assertCountEqual([r["category"] for r in self.logs()],
                              ["context_length", "parameter", "invalid_image", "invalid_response"])
        self.sleep.assert_not_called()

    def test_auth_error_is_saved_before_stopping(self):
        error = openai.AuthenticationError(PRIVATE, response=httpx.Response(401, request=self.request), body=None)
        with patch.object(ChatOpenAI, "invoke", side_effect=error), self.assertRaises(ConfigurationError) as raised:
            run_once(Locator(), self.path, output=self.output)
        self.assertNotIn("PRIVATE", str(raised.exception))
        record, = self.logs()
        self.assertEqual(record["status_code"], 401)
        self.sleep.assert_not_called()

    def test_diagnostic_write_failure_does_not_mask_recovery(self):
        valid = SimpleNamespace(content=json.dumps(dict(country="未知", city="未知", confidence=.1,
                                                       reasoning="线索有限")), usage_metadata={}, response_metadata={})
        with patch.object(ChatOpenAI, "invoke", side_effect=[TimeoutError(PRIVATE), valid]), \
                patch("predict.save_diagnostic", side_effect=OSError(PRIVATE)):
            result = run_once(Locator(), self.path, output=self.output)
        self.assertEqual(result["reasoning"], "线索有限")
        self.assertEqual(result["network_retries"], 1)
        self.assertIn("未能写入", result["warnings"])
        self.assertNotIn("PRIVATE", result["warnings"])
