"""评审的校验反馈与断点续跑。API 和 CLI 均使用本地替身。"""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from workbench.location import fusion
from workbench.location import judge
from predict import restore, save_results
from tests.test_judge import answer, decision
from workbench.location.vlm import ConfigurationError, V6_VERSION


VISUAL = json.dumps(dict(scene="街景", observations=[
    dict(ref="E1", observation="路牌 Lyon"), dict(ref="E2", observation="塔楼")]))
USAGE = dict(input_tokens=10, output_tokens=5, model="offline")


class JudgeRetryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        self.path = Path(self.enterContext(TemporaryDirectory())) / "stage.json"
        self.image = Image.new("RGB", (100, 80), "white")
        self.image.paste("red", (0, 0, 50, 80))
        self.current = dict(name="sample.jpg", sha256="a" * 64, timestamp="2026-12-28",
                            prompt_version=V6_VERSION, calls=[],
                            a=dict(answer("法国", "里昂", [[0, 0, 500, 500]]), reused=True),
                            b=dict(answer("瑞士", "未知", [[500, 0, 1000, 1000]]), reused=True))

    def review(self, client):
        return fusion._review(client, self.image, self.current, self.path, lambda _: None)

    def test_both_stages_only_receive_their_own_rule(self):
        bad = json.loads(decision())
        bad["reviews"][0].update(verdict="已纠正", quote="PRIVATE", reason="PRIVATE")
        replies = [json.dumps(dict(scene="PRIVATE", observations=[])), VISUAL, json.dumps(bad), decision()]
        with patch("workbench.common.codex_gpt.check_login", return_value="offline"), patch(
                "workbench.common.codex_gpt.structured", side_effect=[(r, USAGE) for r in replies]) as cli:
            result, audit = self.review(judge.Judge("test", "ultra", "codex"))
        self.assertEqual(result["city"], "里昂")
        contents = [c.args[4] for c in cli.call_args_list]
        self.assertEqual(len(contents), 4)
        for i, base in ((0, judge.VISUAL), (2, judge.FUSION)):
            self.assertEqual(contents[i][0]["text"], base)
            self.assertEqual(contents[i][1:], contents[i + 1][1:])
            self.assertIn("E1", contents[i + 1][0]["text"])
        self.assertNotIn("法国", str(contents[:2]))
        self.assertIn("证据编号遗漏", contents[1][0]["text"])
        self.assertIn("quote", contents[3][0]["text"])
        self.assertNotIn("证据编号遗漏", contents[3][0]["text"])
        self.assertNotIn("PRIVATE", str(contents) + self.path.read_text())
        config = dict(a="a", b="b", backend="codex", judge="test", effort="ultra", version=judge.VERSION)
        row = fusion._finish(self.current, result, audit, config, 12)
        self.assertEqual((row["format_retries"], row["input_tokens"], row["output_tokens"]), (2, 40, 20))
        path = self.path.with_suffix(".xlsx")
        save_results([row], path)
        saved = json.loads(restore(path)[0]["fusion_audit"])["calls"]
        self.assertEqual([c["validation_code"] for c in saved if c.get("invalid")], ["refs", "quote_source"])
        self.assertIn("同框", saved[2]["validation_error"])

    def test_distinguishes_quote_failures_without_weakening_checks(self):
        _, mapping = judge.visual_request(self.image, self.current["a"], self.current["b"])
        for quote, code in ((None, "quote_short"), ("PRIVATE", "quote_source"), ("Lyon", "quote_reason")):
            response = json.loads(decision())
            response["reviews"][0].update(verdict="已纠正", quote=quote, reason="地名")
            with self.subTest(code=code), self.assertRaises(judge.ReviewError) as caught:
                judge.parse_decision(json.dumps(response), mapping, self.current["a"], self.current["b"],
                                     visual=json.loads(VISUAL))
            self.assertEqual((caught.exception.code, caught.exception.field), (code, "E1"))
            self.assertNotIn("PRIVATE", str(caught.exception))

    def test_risk_feedback_distinguishes_country_only_and_refusal(self):
        for level, code in (("仅国家", "risk_city"), ("不可定位", "risk_refusal")):
            with self.subTest(level=level), self.assertRaises(judge.ReviewError) as error:
                judge.parse_decision(decision(level=level, risk_code="city", risk_reason="PRIVATE"),
                                     {}, self.current["a"], self.current["b"])
            self.assertEqual((error.exception.code, error.exception.field), (code, "risk_code"))
            self.assertIn(level, str(error.exception))
            self.assertNotIn("PRIVATE", str(error.exception))
        self.assertIn("只有城市级", str(judge.saved_error({"validation_code": "risk_level"})))

    def test_api_diagnoses_both_failures_without_leaking_raw_text(self):
        with patch("workbench.location.judge.openai.OpenAI") as api, patch.dict(os.environ, OPENAI_API_KEY="offline"):
            create = api.return_value.responses.create
            create.side_effect = [SimpleNamespace(status="completed", output_text=reply)
                                  for reply in (VISUAL, decision(PRIVATE="PRIVATE"), decision(confidence=2))]
            client = judge.Judge("test", "medium", "api")
            result, audit = self.review(client)
            self.assertEqual(audit["decision"], "技术失败")
            self.assertIn("融合裁决两次返回均未通过校验", result["reasoning"])
            self.assertIn("confidence", result["reasoning"])
            self.assertIn("未定义字段", str(create.call_args.kwargs["input"]))
            self.assertNotIn("PRIVATE", str(create.call_args_list) + self.path.read_text())
            self.current = json.loads(self.path.read_text())
            self.assertEqual(self.review(client), (result, audit))
            self.assertEqual(create.call_count, 3)

    def test_resume_keeps_anonymous_crops_and_uses_only_trusted_rules(self):
        client = Mock()
        client.request.side_effect = [('{"scene":"PRIVATE"}', USAGE), ConfigurationError("暂停")]
        with self.assertRaises(ConfigurationError):
            self.review(client)
        self.current = json.loads(self.path.read_text())
        self.assertTrue(self.current["calls"][-1]["pending"])
        self.current["calls"][0]["validation_error"] = "PRIVATE"
        client.request.side_effect = [(VISUAL, USAGE), (decision(), USAGE)]
        with patch("workbench.location.judge.SystemRandom.shuffle", side_effect=AssertionError("不能重排")):
            self.review(client)
        retried = client.request.call_args_list[2].args[1]
        self.assertNotIn("pending", self.current["calls"][2])
        self.assertEqual(retried, client.request.call_args_list[1].args[1])
        self.assertNotIn("PRIVATE", str(retried))
        self.assertIn("observations · 缺少必填字段", retried[0]["text"])

    def test_old_checkpoint_and_unexpected_errors_do_not_leak(self):
        self.current["calls"].append(dict(stage="visual", invalid=True))
        client = Mock()
        client.request.return_value = ("PRIVATE", USAGE)
        with patch("workbench.location.judge.parse_visual", side_effect=ValueError("PRIVATE")):
            result, _ = self.review(client)
        client.request.assert_called_once()
        self.assertNotIn("PRIVATE", result["reasoning"] + self.path.read_text())
        self.assertIn("核对字段", client.request.call_args.args[1][0]["text"])
        self.assertEqual(self.current["calls"][-1]["validation_code"], "invalid")
