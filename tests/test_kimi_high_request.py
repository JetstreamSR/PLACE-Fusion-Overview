"""在 HTTP 发送前截获实际请求，检查定位模型的推理强度。"""

import json
import os
import unittest
from unittest.mock import patch

import httpx2 as httpx
from PIL import Image

from workbench.location.vlm import Locator


class KimiHighRequestTest(unittest.TestCase):
    def test_only_kimi_k31_pro_sends_high_effort(self):
        self.enterContext(patch.dict(os.environ, DASHSCOPE_API_KEY="offline", GEO_TRACE="0",
                                     DASHSCOPE_BASE_URL="https://example.invalid/v1"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        image = Image.new("RGB", (80, 60), "gray")

        def respond(request, **kwargs):
            text = json.dumps(dict(country="未知", city="未知", confidence=0.1, reasoning="线索不足"))
            reply = dict(id="offline", model=json.loads(request.content)["model"], created=1,
                         object="chat.completion", usage=dict(prompt_tokens=5, completion_tokens=3, total_tokens=8),
                         choices=[dict(index=0, finish_reason="stop", message=dict(content=text, role="assistant"))])
            return httpx.Response(200, request=request, json=reply)

        for model, old in (("kimi-k3.1-pro", False), ("kimi-k3.1-pro", True),
                           ("kimi-k2.6", False), ("qwen4-max", False)):
            with self.subTest(model=model, old=old), patch.object(httpx.Client, "send", side_effect=respond) as send:
                locator = Locator(model=model, recorded_model=model if old else None)
                locator.locate(image, {})
                send.assert_called_once()
                request = send.call_args.args[0]
                self.assertEqual(request.url.path, "/v1/chat/completions")
                self.assertEqual(request.extensions["timeout"]["read"], 240)
                body = json.loads(request.content)
                self.assertEqual(body["model"], model)
                self.assertEqual(body["messages"][0]["content"][1]["text"], locator.prompt)
                if model == "kimi-k3.1-pro" and not old:
                    self.assertEqual(body["reasoning_effort"], "high")
                else:
                    self.assertNotIn("reasoning_effort", body)
                if model.startswith("kimi-"):
                    self.assertNotIn("temperature", body)
                else:
                    self.assertEqual(body["temperature"], 0)
