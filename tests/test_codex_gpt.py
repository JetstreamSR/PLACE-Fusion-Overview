"""离线模拟 Codex 进程，核对实际传给 CLI 的文件、参数和异常处理。"""

import json
import os
import subprocess
import unittest
from unittest.mock import patch

from PIL import Image

from workbench.common import codex_gpt
from workbench.location import judge
from workbench.location.vlm import ConfigurationError


class CodexTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="private", CODEX_API_KEY="private",
                                     DASHSCOPE_API_KEY="private", CODEX_MODEL="", CODEX_REASONING_EFFORT=""))
        self.enterContext(patch("workbench.common.codex_gpt._executable", return_value="codex"))
        self.run = self.enterContext(patch("workbench.common.codex_gpt.subprocess.run"))
        self.api = self.enterContext(patch("workbench.location.judge.openai.OpenAI", side_effect=AssertionError("禁止回退")))
        self.status = subprocess.CompletedProcess([], 0, b"", b"Logged in using ChatGPT\n")

    def test_chatgpt_login_required(self):
        for result in (subprocess.CompletedProcess([], 0, b"Logged in using an API key: private", b""),
                       subprocess.CompletedProcess([], 1, b"", b"private"), subprocess.TimeoutExpired([], 10)):
            self.run.side_effect = [result]
            with self.assertRaises(ConfigurationError) as caught:
                judge.Judge(**judge.gpt_settings("codex"))
            self.assertNotIn("private", str(caught.exception))
            self.assertEqual(self.run.call_args.args[0], ["codex", "login", "status"])
        self.api.assert_not_called()

    def test_independent_images_schema_and_usage(self):
        image = Image.new("RGB", (96, 48), "red")
        image.paste("blue", (48, 0, 96, 48))
        image.getexif()[270] = "private"
        candidate = dict(evidence_details=json.dumps([dict(id=1, bbox=[500, 0, 1000, 1000])]))
        content, _ = judge.visual_request(image, candidate, {})
        reply = json.dumps(dict(scene="色块", observations=[dict(ref="E1", observation="蓝色")]))

        def simulate(args, **kwargs):
            self.assertNotIn("private", kwargs["env"].values())
            if args[1] == "login":
                self.assertEqual(kwargs["timeout"], 10)
                return self.status
            self.assertEqual(args[1], "exec")
            self.assertEqual(kwargs["timeout"], 240)
            self.assertEqual(args[args.index("--model") + 1], "gpt-6.3-astra")
            self.assertEqual(args[args.index("--sandbox") + 1], "read-only")
            for option in ('model_reasoning_effort="ultra"', 'forced_login_method="chatgpt"',
                           '--ephemeral', '--ignore-user-config', 'web_search="disabled"'):
                self.assertIn(option, args)
            prompt = kwargs["input"].decode()
            self.assertLess(prompt.index("第 1 张图"), prompt.index("E1\n\n【第 2 张图】"))
            self.assertNotIn("private", prompt)
            folder = kwargs["cwd"]
            names = [args[i+1] for i, arg in enumerate(args) if arg == "--image"]
            self.assertEqual(names, ["image-1.jpg", "image-2.jpg"])
            for name, channel in zip(names, (0, 2)):
                with Image.open(folder / name) as attached:
                    self.assertFalse(attached.getexif())
                    self.assertGreater(attached.getpixel((1, 1))[channel], 220)
            schema = folder / args[args.index("--output-schema") + 1]
            self.assertEqual(json.loads(schema.read_text()), judge.Visual.model_json_schema())
            (folder / args[args.index("--output-last-message") + 1]).write_text(reply, "utf-8")
            event = dict(type="turn.completed", usage=dict(input_tokens=40, output_tokens=8))
            return subprocess.CompletedProcess(args, 0, json.dumps(event).encode(), b"")

        self.run.side_effect = simulate
        client = judge.Judge(**judge.gpt_settings("codex"))
        text, stats = client.request("visual", content, 4096)
        self.assertEqual(text, reply)
        self.assertEqual(stats, dict(input_tokens=40, output_tokens=8, model=None))
        self.assertFalse(self.run.call_args.kwargs["cwd"].exists())
        self.api.assert_not_called()

    def test_failures_stay_on_cli_and_hide_terminal_output(self):
        for failure, reason in [(subprocess.TimeoutExpired([], 240), "超时"),
                                (subprocess.CompletedProcess([], 1, b"", b"quota private"), "用量"),
                                (subprocess.CompletedProcess([], 1, b"", b"not supported private"), "参数")]:
            self.run.side_effect = [self.status, failure]
            client = judge.Judge(**judge.gpt_settings("codex"))
            with self.assertRaisesRegex(ConfigurationError, reason) as caught:
                client.request("visual", [], 4096)
            self.assertNotIn("private", str(caught.exception))
            self.assertFalse(self.run.call_args.kwargs["cwd"].exists())
        self.api.assert_not_called()
