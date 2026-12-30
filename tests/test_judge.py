"""评审的输入隔离、证据对应和计费信息。SDK 全程使用替身。"""

import base64
import json
import os
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from workbench.location import judge
from workbench.location.vlm import ConfigurationError, parse_result, prompt_version


def answer(country, city, boxes):
    evidence = [dict(description=f"候选描述{country}{i}", bbox=box) for i, box in enumerate(boxes)]
    row = parse_result(json.dumps(dict(country=country, city=city, confidence=0.872,
                                       reasoning="现场路牌", evidence=evidence)))
    return dict(row, model="private-model", image_name="private.jpg", blind_city="人工地名")


def decision(**changes):
    data = dict(candidate="A", level="城市级", confidence=0.8, reasoning="文字地点与道路环境相符",
                risk_code="none", risk_reason="无", supplement_country=None, country_clue=None,
                district_ref=None, locality_ref=None,
                selected=["E1"], reviews=[dict(ref="E1", quote=None, verdict="支持", reason="文字清楚"),
                                          dict(ref="E2", quote=None, verdict="矛盾", reason="指向其他区域")])
    return json.dumps({**data, **changes})


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止联网")))
        self.image = Image.new("RGB", (160, 80), "gray")
        self.a = answer("法国", "里昂", [[0, 0, 500, 500]])
        self.b = answer("瑞士", "未知", [[500, 0, 1000, 1000]])
        self.mapping = {"E1": {"source": "A", "id": 1}, "E2": {"source": "B", "id": 1}}

    def test_judge_archive_and_visual_version(self):
        original = (judge.PROMPTS / "judge_fusion_v1.txt").read_text("utf-8")
        self.assertEqual(prompt_version("judge-v1\n" + judge.VISUAL + "\n" + original), "a5aa7274330a")
        v5 = (judge.PROMPTS / "judge_fusion_v5.txt").read_text("utf-8")
        self.assertEqual(prompt_version("judge-v2\n" + judge.VISUAL + "\n" + v5), "5b1235aadbbe")
        v6 = (judge.PROMPTS / "judge_fusion_v6.txt").read_text("utf-8")
        self.assertEqual(prompt_version("judge-v2\n" + judge.VISUAL + "\n" + v6), "a518d2c426ad")
        v7 = (judge.PROMPTS / "judge_fusion_v7.txt").read_text("utf-8")
        self.assertEqual(prompt_version("judge-v2\n" + judge.VISUAL + "\n" + v7), "46b30a93e3d7")
        v8 = (judge.PROMPTS / "judge_fusion_v8.txt").read_text("utf-8")
        self.assertEqual(prompt_version("judge-v2\n" + judge.VISUAL + "\n" + v8), "d01c9e6f0ff6")
        self.assertLess(len(v8), len(v7))
        self.assertEqual(judge.VERSION, "e2b4e29622f6")

    def test_blind_crops_and_candidate_isolation(self):
        full = [0, 0, 1000, 1000]
        candidate = answer("日本", "东京", [full, full, full])
        content, mapping = judge.visual_request(self.image, candidate, candidate)
        self.assertEqual(len(mapping), 6)
        self.assertEqual(sum(item["type"] == "input_image" for item in content), 7)
        content, mapping = judge.visual_request(self.image, self.a, self.b)
        texts = " ".join(item["text"] for item in content if item["type"] == "input_text")
        for private in ["private", "里昂", "法国", "瑞士", "0.872", "候选描述", "现场路牌", "人工地名"]:
            self.assertNotIn(private, texts)
        for ref, crop in zip(content[2::2], content[3::2]):
            origin = mapping[ref["text"]]
            with Image.open(BytesIO(base64.b64decode(crop["image_url"].split(",")[1]))) as decoded:
                self.assertEqual(decoded.size, (80, 40) if origin["source"] == "A" else (80, 80))
                self.assertFalse(decoded.getexif())
        visual = dict(scene="建筑", observations=[dict(ref=r, observation="区域") for r in mapping])
        observations = judge.parse_visual(json.dumps(visual), mapping)
        content = judge.decision_request(self.image, self.a, self.b, mapping, observations)
        payload = content[-1]["text"]
        for private in ["private", "0.872", "人工地名"]:
            self.assertNotIn(private, payload)
        data = json.loads(payload)
        self.assertEqual(data["visual"], visual)
        for source in ["A", "B"]:
            self.assertEqual(mapping[data["candidates"][source]["evidence"][0]["ref"]]["source"], source)

    def test_only_checked_original_evidence(self):
        data = json.loads(decision())
        data["reviews"][1]["verdict"] = "支持"
        data["reviews"][1]["reason"] = "框内可见站名"
        data["selected"] = ["E2", "E1"]
        result, audit = judge.parse_decision(json.dumps(data), self.mapping, self.a, self.b)
        self.assertEqual((result["country"], result["city"], audit["decision"]), ("法国", "里昂", "融合"))
        evidence = json.loads(result["evidence_details"])
        self.assertEqual(evidence[0]["bbox"], [500, 0, 1000, 1000])
        self.assertEqual([item["id"] for item in evidence], [1, 2])
        self.assertEqual([item["description"] for item in evidence], ["框内可见站名", "文字清楚"])
        self.assertEqual(json.loads(self.b["evidence_details"])[0]["description"], "候选描述瑞士0")
        legacy, _ = judge.parse_decision(json.dumps(data), self.mapping, self.a, self.b, verified_text=False)
        self.assertEqual(json.loads(legacy["evidence_details"])[0]["description"], "候选描述瑞士0")
        self.assertEqual(audit["reviews"][1]["source"], "B")
        self.assertEqual((audit["risk_code"], audit["risk_reason"]), ("none", "无"))

    def test_corrected_text_can_support_only_a_grounded_country(self):
        a, b = [dict(row, country="未知", city="未知") for row in (self.a, self.b)]
        visual = dict(scene="餐厅", observations=[dict(ref="E1", observation="蓝字 Việt Nam News"),
                                                   dict(ref="E2", observation="木椅")])
        data = json.loads(decision(level="仅国家", candidate="补充", supplement_country="Việt Nam",
                                   country_clue="E1", risk_code="mobile", risk_reason="报纸可携带"))
        data["reviews"][0].update(verdict="已纠正", quote="Việt Nam News", reason="报头为 Việt Nam News")
        def parse(**changes):
            return judge.parse_decision(json.dumps({**data, **changes}), self.mapping, a, b, visual=visual)
        result, audit = parse()
        self.assertEqual((result["country"], result["city"]), ("Việt Nam", "未知"))
        self.assertEqual((audit["candidate"], audit["country_clue"], audit["risk_code"]), ("补充", "E1", "mobile"))
        self.assertEqual(audit["reviews"][0]["quote"], "Việt Nam News")
        item, = json.loads(result["evidence_details"])
        original, = json.loads(a["evidence_details"])
        self.assertEqual(item["bbox"], original["bbox"])
        self.assertEqual(item["description"], "报头为 Việt Nam News")
        self.assertNotEqual(original["description"], item["description"])
        for changes in (dict(level="城市级"), dict(supplement_country="France"), dict(country_clue="E2"),
                        dict(selected=[]), dict(country_clue=None), dict(locality_ref="E1")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse(**changes)
        with self.assertRaises(ValueError):
            judge.parse_decision(json.dumps(data), self.mapping, self.a, b, visual=visual)
        visual["observations"].reverse()
        visual["observations"][1]["observation"] = "蓝色报头，字迹不清"
        with self.assertRaises(ValueError):
            parse()

    def test_only_selected_detail_and_mobile_risk_survive(self):
        a = dict(self.a, geo_district="区甲", geo_locality="镇乙")
        body = judge.decision_request(self.image, a, self.b, self.mapping, {})[-1]["text"]
        self.assertEqual(json.loads(body)["candidates"]["A"]["district"], "区甲")
        text = decision(district_ref="E1", risk_code="mobile", risk_reason="主要依靠成组船只")
        result, audit = judge.parse_decision(text, self.mapping, a, self.b)
        self.assertEqual((result["geo_district"], result["geo_locality"]), ("区甲", "未知"))
        self.assertEqual((audit["district_ref"], audit["risk_code"]), ("E1", "mobile"))
        for changes in (dict(district_ref="E2"), dict(locality_ref="M1"),
                        dict(level="仅国家", district_ref="E1")):
            with self.assertRaises(ValueError):
                judge.parse_decision(decision(**changes), self.mapping, a, self.b)
        with self.assertRaises(ValueError):
            judge.parse_decision(text, self.mapping, self.a, self.b)

    def test_sole_country_clue_on_refusal_requires_same_box(self):
        b = dict(self.b, country="未知")
        text = json.loads(decision(level="不可定位", candidate="无", selected=[], confidence=.1,
                                   country_clue="E1"))
        text["reviews"][0].update(quote="France", reason="可读 France")
        visual = dict(observations=[dict(ref="E1", observation="小字 France")])
        result, audit = judge.parse_decision(json.dumps(text), self.mapping, self.a, b, visual=visual)
        self.assertEqual((result["country"], audit["country_clue"]), ("未知", "E1"))
        with self.assertRaises(ValueError):
            judge.parse_decision(json.dumps(text), self.mapping, self.a, b)
        with self.assertRaises(ValueError):
            judge.parse_decision(json.dumps(text), self.mapping, self.a, self.b, visual=visual)

    def test_new_fields_are_required_but_nullable_on_wire(self):
        for model in (judge.Decision, judge.Review):
            schema = model.model_json_schema()
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["required"]), set(schema["properties"]))

    def test_structured_risk_belongs_to_decision_only(self):
        text = decision(risk_code="city", risk_reason="道路标识未能区分城市")
        result, audit = judge.parse_decision(text, self.mapping, self.a, self.b)
        self.assertEqual((audit["risk_code"], audit["risk_reason"]), ("city", "道路标识未能区分城市"))
        self.assertNotIn("risk_code", result)
        schema = judge.Decision.model_json_schema()
        for key in ("risk_code", "risk_reason"):
            self.assertIn(key, schema["required"])
            self.assertNotIn(key, judge.Visual.model_json_schema()["properties"])

    def test_country_only_and_abstention(self):
        result, audit = judge.parse_decision(decision(level="仅国家"), self.mapping, self.a, self.b)
        self.assertEqual((result["country"], result["city"], audit["decision"]), ("法国", "未知", "仅国家"))
        text = decision(level="不可定位", candidate="无", selected=[], confidence=0.1)
        result, audit = judge.parse_decision(text, self.mapping, self.a, self.b)
        self.assertEqual((result["country"], result["city"], audit["decision"]), ("未知", "未知", "拒答"))

    def test_no_boxes(self):
        a, b = answer("法国", "里昂", [None]), answer("未知", "未知", [])
        content, mapping = judge.visual_request(self.image, a, b)
        self.assertEqual(len(content), 2)
        self.assertEqual(list(mapping), ["M1"])
        judge.parse_visual(json.dumps(dict(scene="空白", observations=[])), mapping)
        review = dict(ref="M1", quote=None, verdict="支持", reason="地名")
        with self.assertRaises(ValueError):
            judge.parse_decision(decision(reviews=[review], selected=["M1"]), mapping, a, b)
        review["verdict"] = "无法确认"
        text = decision(reviews=[review], candidate="无", level="不可定位", selected=[], confidence=0.1)
        self.assertEqual(judge.parse_decision(text, mapping, a, b)[1]["decision"], "拒答")

    def test_invalid_verdicts_and_untrusted_extra_fields(self):
        obs = dict(ref="E1", observation="路牌")
        with self.assertRaises(ValueError):
            judge.parse_visual(json.dumps(dict(scene="街道", observations=[obs, obs])), self.mapping)
        for changes in (dict(country="私人内容"), dict(candidate="B"), dict(selected=["E2"]),
                        dict(selected=["E1", "E1"]), dict(selected=[]), dict(reviews=[]),
                        dict(level="不可定位"), dict(confidence=3), dict(risk_code="uncertain"),
                        dict(risk_reason=" "), dict(risk_code="mobile", risk_reason="无"),
                        dict(level="仅国家", risk_code="city", risk_reason="城市依据不足"),
                        dict(level="不可定位", selected=[], candidate="无", risk_code="overlay", risk_reason="只有字幕")):
            with self.subTest(changes=changes), self.assertRaises(ValueError) as error:
                judge.parse_decision(decision(**changes), self.mapping, self.a, self.b)
            self.assertNotIn("私人内容", str(error.exception))

    @patch("workbench.location.judge.openai.OpenAI")
    def test_sdk_settings_usage_and_errors(self, client):
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            with self.assertRaises(ConfigurationError):
                judge.Judge("gpt-6.2-sol", "medium")
        client.assert_not_called()
        with patch.dict(os.environ, OPENAI_API_KEY="fake"):
            model = judge.Judge("gpt-6.2-sol", "medium")
        create = client.return_value.responses.create
        create.return_value = SimpleNamespace(status="completed", output_text="ok", model="test",
                                              usage=SimpleNamespace(input_tokens=11, output_tokens=7))
        text, usage = model.request("visual", [], 2000)
        self.assertEqual((text, usage), ("ok", dict(input_tokens=11, output_tokens=7, model="test")))
        request = create.call_args.kwargs
        self.assertFalse(request["store"])
        self.assertTrue(request["text"]["format"]["strict"])
        self.assertEqual(client.call_args.kwargs["max_retries"], 0)
        self.assertEqual(client.call_args.kwargs["timeout"], 240)
        self.assertNotIn("tools", request)
        create.return_value.status = "incomplete"
        self.assertEqual(model.request("decision", [], 1000), ("", usage))
        create.side_effect = judge.openai.OpenAIError("PRIVATE")
        with self.assertRaises(ConfigurationError) as error:
            model.request("decision", [], 1000)
        self.assertNotIn("PRIVATE", str(error.exception))
