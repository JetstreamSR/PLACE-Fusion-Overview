"""模型请求仅使用模拟客户端，核对实际发送的材料及回复校验。"""

import base64
import json
import os
import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from workbench.evaluation import audit_model as audit
from workbench.location.vlm import ConfigurationError


def jpeg(part):
    data = base64.b64decode(part["image_url"].split(",")[1], validate=True)
    return Image.open(BytesIO(data))


class AuditModelTest(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(patch.object(audit, "ResponsesClient"))
        self.request = self.client.return_value.structured
        self.usage = dict(input_tokens=123, output_tokens=25)
        self.config = dict(model="test", effort="medium", backend="api", version=audit.VERSION)
        self.boxes = [dict(id=47, description="一面路牌", bbox=[0, 0, 500, 1000], reasoning="私有推断"),
                      dict(id=24, description="红色门窗", bbox=[500, 500, 1000, 1000], city="标准答案")]
        image = Image.new("RGB", (200, 100), "white")
        exif = Image.Exif()
        exif[270] = "private-filename-0001.jpg"
        output = BytesIO()
        image.save(output, "JPEG", exif=exif)
        self.data = output.getvalue()

    def respond(self, **result):
        self.request.return_value = json.dumps(result), dict(self.usage, model="test")

    def test_config_defaults_and_overrides(self):
        with patch.dict(os.environ, dict(JUDGE_MODEL="judge", CODEX_MODEL="cli",
                                         AI_REVIEW_MODEL="", CODEX_REVIEW_MODEL="")):
            self.assertEqual(audit.settings("api")["model"], "judge")
            self.assertEqual(audit.settings("codex")["model"], "cli")
            os.environ.update(AI_REVIEW_MODEL="other", CODEX_REVIEW_MODEL="other-cli")
            self.assertEqual(audit.settings("api")["model"], "other")
            self.assertEqual(audit.settings("codex")["model"], "other-cli")
        self.client.assert_not_called()

    def test_blind_image_only(self):
        self.respond(level="仅国家", country="中国", city=None, reason="有国名")
        vote, usage = audit.blind(self.config, self.data)
        self.assertEqual(vote, dict(level="仅国家", country="中国", city="", reason="有国名"))
        self.assertEqual(usage, self.usage)
        stage, schema, content, _ = self.request.call_args.args
        self.assertEqual(stage, "audit_blind")
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(len(content), 1)
        self.assertEqual(set(content[0]), {"type", "detail", "image_url"})
        image = jpeg(content[0])
        self.assertEqual(image.size, (200, 100))
        self.assertFalse(image.getexif())

    def test_blind_levels_must_match_names(self):
        for level, country, city in [("城市级", "中国", None), ("仅国家", "中国", "上海"),
                                     ("仅国家", "未知", None), ("不可定位", "中国", None),
                                     ("待定", None, "上海"), ("其他", None, None)]:
            with self.subTest(level=level, country=country):
                self.respond(level=level, country=country, city=city, reason="原始回复")
                with self.assertRaises(audit.AuditError) as caught:
                    audit.blind(self.config, self.data)
                self.assertFalse(caught.exception.stop)
                self.assertEqual(caught.exception.usage, self.usage)
                self.assertNotIn("原始回复", str(caught.exception))

    def test_only_anonymous_crops_and_descriptions(self):
        self.respond(votes=[dict(ref="E2", label="矛盾", reason="蓝色门窗"),
                            dict(ref="E1", label="支持", reason="路牌可见")])
        votes, usage = audit.evidence(dict(self.config, backend="codex"), self.data, self.boxes)
        self.assertEqual(votes, {"24": dict(label="矛盾", reason="蓝色门窗"),
                                 "47": dict(label="支持", reason="路牌可见")})
        self.assertEqual(usage, self.usage)
        self.assertEqual(self.client.call_args.args[-1], "codex")
        self.request.assert_called_once()
        content = self.request.call_args.args[2]
        self.assertEqual([p["type"] for p in content], ["input_text", "input_image"] * 2)
        self.assertEqual([json.loads(p["text"]) for p in content[::2]],
                         [dict(ref="E1", description="一面路牌"), dict(ref="E2", description="红色门窗")])
        self.assertEqual([jpeg(p).size for p in content[1::2]], [(100, 100), (100, 50)])
        self.assertTrue(all(not jpeg(p).getexif() for p in content[1::2]))

    def test_wrong_or_missing_refs_do_not_return_partial_votes(self):
        for refs in (["E2"], ["E2", "E2"], ["E1", "E3"], ["E1", "E1", "E2"]):
            self.respond(votes=[dict(ref=ref, label="无法确认", reason="过暗") for ref in refs])
            with self.assertRaises(audit.AuditError) as caught:
                audit.evidence(self.config, self.data, self.boxes)
            self.assertFalse(caught.exception.stop)
            self.assertEqual(caught.exception.usage, self.usage)

    def test_bad_input_never_calls_client(self):
        for bad in (dict(bbox=None), dict(id=47), dict(description=" ")):
            with self.assertRaises(audit.AuditError):
                audit.evidence(self.config, self.data, [self.boxes[0], dict(self.boxes[1], **bad)])
        with self.assertRaises(audit.AuditError) as caught:
            audit.blind(self.config, b"not an image")
        self.assertEqual(caught.exception.usage, dict(input_tokens=0, output_tokens=0))
        self.client.assert_not_called()

    def test_bad_reply_and_service_failure(self):
        self.request.return_value = '{"level":', dict(input_tokens=23)
        with self.assertRaises(audit.AuditError) as caught:
            audit.blind(self.config, self.data)
        self.assertFalse(caught.exception.stop)
        self.assertEqual(caught.exception.usage, dict(input_tokens=23, output_tokens=None))
        self.request.side_effect = ConfigurationError("审核服务暂不可用。")
        with self.assertRaises(audit.AuditError) as caught:
            audit.blind(self.config, self.data)
        self.assertTrue(caught.exception.stop)
        self.assertEqual(caught.exception.usage, dict(input_tokens=None, output_tokens=None))
