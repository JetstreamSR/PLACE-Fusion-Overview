"""只用本地假响应测试译名、缓存、请求最小化与错误隔离。"""

import json
import os
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2 as httpx

from workbench.location import translate
from workbench.location.vlm import ConfigurationError, V5_VERSION, V6_VERSION


def response(*places):
    return json.dumps(dict(places=places)), 100, 20


class TranslationTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("测试禁止联网")))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("测试禁止联网")))
        self.enterContext(patch.dict(os.environ, DASHSCOPE_API_KEY="offline", OPENAI_API_KEY="offline",
                                     DASHSCOPE_BASE_URL="https://example.invalid/v1", GPT_BACKEND="api",
                                     JUDGE_MODEL="gpt-6.2-sol", JUDGE_REASONING_EFFORT="medium",
                                     CODEX_MODEL="gpt-6.3-astra", CODEX_REASONING_EFFORT="ultra",
                                     CODEX_TRANSLATION_EFFORT="medium"))
        self.enterContext(patch("workbench.common.codex_gpt._executable", return_value="codex"))
        self.cli = self.enterContext(patch("workbench.common.codex_gpt.subprocess.run", side_effect=AssertionError("禁止真实调用")))
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())) / "translations.sqlite3"
        self.notify = Mock()

    def run_rows(self, *rows, version=None, config=None):
        translate.translate_rows(rows, notify=self.notify, cache_path=self.cache, version=version, config=config)

    @patch("workbench.location.translate._request")
    def test_no_request_for_unknown_or_failure(self, request):
        rows = [dict(country="未知", city="未知", geo_locality="N/A"), dict(country="未知", city="未知"),
                dict(country="未知", city="未知", reasoning="技术失败")]
        with patch.dict(os.environ, DASHSCOPE_API_KEY=""):
            self.run_rows(*rows)
        request.assert_not_called()
        self.notify.assert_not_called()
        self.assertFalse(self.cache.exists())
        for row in rows:
            self.assertEqual((row["translation_model"], row["translation_version"]), translate.settings())
            self.assertEqual(row["translation_status"], "无需翻译")
            self.assertEqual((row["translation_input_tokens"], row["translation_output_tokens"]), (0, 0))
        self.assertEqual(rows[0]["geo_locality"], "未知")
        self.assertEqual(rows[0]["geo_locality_original"], "N/A")

    @patch("workbench.location.translate._request")
    def test_chinese_input_checked_once_with_known_levels_only(self, request):
        source = dict(country="缅甸", city="阿玛拉普拉", geo_district="阿玛拉普拉县")
        row = dict(source, geo_locality="未知", fusion_a=json.dumps(source))
        request.return_value = response(dict(id=1, country=["缅甸"], city=["阿玛拉布拉", "阿玛拉普拉"],
                                             geo_district=["阿玛拉普拉县"], geo_locality=["错误补全"]))
        self.run_rows(row)
        self.run_rows(row, version=V6_VERSION)
        request.assert_called_once_with(translate.config(), [dict(id=1, **source)])
        self.assertEqual(translate.settings(), translate.settings(V6_VERSION))
        for item in (row, json.loads(row["fusion_a"])):
            self.assertEqual((item["city"], item["city_original"]), ("阿玛拉布拉", "阿玛拉普拉"))
            self.assertEqual(json.loads(item["city_aliases"]), ["阿玛拉普拉"])
            self.assertEqual(json.loads(item["country_aliases"]), [])
            self.assertEqual(item["geo_locality"], "未知")
            self.assertEqual(item["translation_status"], "成功")
        self.assertEqual(row["translation_input_tokens"], 0)
        self.assertFalse(row["translation_warning"])

    @patch("workbench.location.translate._request")
    def test_simplified_labels_and_aliases_keep_raw_names(self, request):
        source = dict(country="中國", city="廣州", geo_district="越秀區", geo_locality="東山街道")
        row = dict(source, fusion_a=json.dumps(source))
        request.return_value = response(dict(id=1, country=["中国", "中國"], city=["廣州", "广州", "廣州市"],
                                             geo_district=["越秀區"], geo_locality=["東山街道"]))
        self.run_rows(row)
        self.run_rows(row)
        request.assert_called_once_with(translate.config(), [dict(id=1, **source)])
        for item in (row, json.loads(row["fusion_a"])):
            self.assertEqual([item[k] for k in source], ["中国", "广州", "越秀区", "东山街道"])
            self.assertEqual([item[k + "_original"] for k in source], list(source.values()))
            self.assertEqual(json.loads(item["country_aliases"]), [])
            self.assertEqual(json.loads(item["city_aliases"]), ["广州市"])
            self.assertEqual(item["translation_status"], "成功")

    @patch("workbench.location.translate._request")
    def test_traditional_level_conflicts_and_unknowns_preserve_originals(self, request):
        source = dict(country="印度尼西亞", city="巴淡島", geo_locality="無法判斷")
        other = dict(country="Indonesia", city="Batam")
        request.return_value = response(dict(id=1, country=["印度尼西亚"], city=["巴淡"]),
                                        dict(id=2, country=["印度尼西亞"], city=["巴淡島", "巴淡"]))
        self.run_rows(source, other)
        self.assertNotIn("geo_locality", request.call_args.args[1][0])
        self.assertEqual((source["geo_locality"], source["geo_locality_original"]), ("未知", "無法判斷"))
        for row, city in ((source, "巴淡島"), (other, "Batam")):
            self.assertEqual((row["city"], row["translation_status"]), (city, "部分失败"))
            self.assertEqual(row["country"], "印度尼西亚")

    @patch("workbench.location.translate._request")
    def test_v5_preserves_skip_rule_prompt_and_separate_cache(self, request):
        chinese = dict(country="中国", city="上海")
        self.run_rows(chinese, version=V5_VERSION)
        request.assert_not_called()
        self.assertEqual(chinese["translation_status"], "无需翻译")
        source = dict(country="Thailand", city="Kanchanaburi")
        request.side_effect = [response(dict(id=1, country=["泰国"], city=["北碧府"])),
                               response(dict(id=1, country=["泰国"], city=["北碧"]))]
        old, new, resumed = dict(source), dict(source), dict(source)
        self.run_rows(old, version=V5_VERSION)
        request.assert_called_once_with(translate.config(V5_VERSION), [dict(id=1, **source)], prompt=translate.V5_PROMPT)
        self.run_rows(new, version=V6_VERSION)
        self.run_rows(resumed, version=V5_VERSION)
        self.assertEqual(request.call_count, 2)
        self.assertNotEqual(old["translation_version"], new["translation_version"])
        self.assertEqual((old["city"], new["city"], resumed["city"]), ("北碧府", "北碧", "北碧府"))
        self.assertEqual(resumed["translation_input_tokens"], 0)

    @patch("workbench.location.translate._request")
    def test_ambiguous_level_or_name_preserves_original_without_promoting_alias(self, request):
        cases = [("Thailand", "Kanchanaburi", "泰国", ["北碧府", "北碧"]),
                 ("Indonesia", "Batam", "印度尼西亚", ["巴淡岛", "巴淡"]),
                 ("印尼", "巴淡岛", "印尼", ["巴淡"]),
                 ("中国", "新疆维吾尔自治区", "中国", ["新疆"]),
                 ("中国", "杭州", "中国", ["浙江省"]),
                 ("France", "Paris", "法国", [])]
        rows = [dict(country=country, city=city) for country, city, _, _ in cases]
        request.return_value = response(*(dict(id=i, country=[name], city=names)
                                          for i, (_, _, name, names) in enumerate(cases, 1)))
        self.run_rows(*rows)
        for row, (_, city, _, _) in zip(rows, cases):
            self.assertEqual((row["city"], row["city_original"]), (city, city))
            self.assertEqual(json.loads(row["city_aliases"]), [])
            self.assertEqual(row["translation_status"], "部分失败")
            self.assertIn("城市", row["translation_warning"])
        self.run_rows(*rows)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(len(request.call_args.args[1]), len(rows))

    @patch("workbench.location.translate._request")
    def test_legitimate_city_endings_and_suspicious_alternates(self, request):
        rows = [dict(country="中国", city="秦皇岛"), dict(country="日本", city="広島"),
                dict(country="越南", city="奠边府"), dict(country="Indonesia", city="Batam")]
        request.return_value = response(dict(id=1, country=["中国"], city=["秦皇岛"]),
                                        dict(id=2, country=["日本"], city=["广岛"]),
                                        dict(id=3, country=["越南"], city=["奠边府"]),
                                        dict(id=4, country=["印度尼西亚"], city=["巴淡", "巴淡岛", "巴淡市"]))
        self.run_rows(*rows)
        self.assertEqual([r["city"] for r in rows], ["秦皇岛", "广岛", "奠边府", "巴淡"])
        self.assertEqual(json.loads(rows[-1]["city_aliases"]), ["巴淡市"])
        self.assertTrue(all(not r["translation_warning"] for r in rows))

    @patch("workbench.location.translate._request")
    def test_chinese_country_change_requires_evidence_of_alias(self, request):
        a, b = dict(country="法国", city="未知"), dict(country="印尼", city="未知")
        request.return_value = response(dict(id=1, country=["德国"]), dict(id=2, country=["印度尼西亚", "印尼"]))
        self.run_rows(a, b)
        self.assertEqual(a["country"], "法国")
        self.assertIn("国家", a["translation_warning"])
        self.assertEqual(b["country"], "印度尼西亚")
        self.assertFalse(b["translation_warning"])

    @patch("workbench.location.translate._request")
    def test_candidates_share_translations_keep_raw_names_and_private_fields(self, request):
        source = dict(country="ประเทศไทย", city="ภูเก็ต", geo_district="เมืองภูเก็ต", geo_locality="ตลาดใหญ่")
        reused = dict(source, city_original=source["city"], city="旧译名", reused=True)
        row = dict(source, image_name="私密.jpg", reasoning="内容", fusion_a=json.dumps(reused),
                   fusion_b=json.dumps(dict(country="Thailand", city="未知")), input_tokens=42)
        request.return_value = response(
            dict(id=2, country=["泰国"], city=["曼谷"]),
            dict(id=1, country=["泰国", "泰王国"], city=["普吉", "普吉", " 布吉 ", "普吉市", "越界"],
                 geo_district=["普吉府治县"], geo_locality=["达叻艾区"]))
        self.run_rows(row, dict(source))
        request.assert_called_once_with(translate.config(), [dict(id=1, **source), dict(id=2, country="Thailand")])
        self.notify.assert_called_once_with("地名翻译")
        for item in (row, json.loads(row["fusion_a"])):
            self.assertEqual([item[k + "_original"] for k in translate.FIELDS], list(source.values()))
            self.assertEqual([item[k] for k in translate.FIELDS], ["泰国", "普吉", "普吉府治县", "达叻艾区"])
            self.assertEqual(json.loads(item["city_aliases"]), ["布吉", "普吉市"])
            self.assertEqual(json.loads(item["country_aliases"]), ["泰王国"])
            self.assertEqual(item["translation_status"], "成功")
        self.assertTrue(json.loads(row["fusion_a"])["reused"])
        self.assertEqual(json.loads(row["fusion_b"])["city"], "未知")
        self.assertEqual((row["translation_input_tokens"], row["translation_output_tokens"]), (100, 20))
        self.assertEqual(row["input_tokens"], 42)

    @patch("workbench.location.translate._request")
    def test_persistent_cache_includes_context_model_and_version(self, request):
        request.return_value = response(dict(id=1, country=["法国"], city=["巴黎"]))
        row = dict(country="France", city="Paris")
        self.run_rows(row)
        self.run_rows(row)
        self.assertEqual(row["translation_input_tokens"], 0)
        self.assertEqual(row["city_original"], "Paris")
        request.assert_called_once()
        self.run_rows(dict(country="Canada", city="Paris"), dict(country="France", city="Paris", geo_district="X"))
        self.assertEqual(len(request.call_args.args[1]), 2)
        with patch.dict(os.environ, JUDGE_MODEL="test-model"):
            self.run_rows(row)
        with patch.object(translate, "PROMPT", "本地新版本"):
            self.run_rows(row)
        self.assertEqual(request.call_count, 4)
        db = sqlite3.connect(self.cache)
        with db:
            db.execute("UPDATE translations SET names = '[]'")
        db.close()
        self.run_rows(row)
        self.assertEqual(request.call_count, 5)

    @patch("workbench.location.translate._request")
    def test_isolate_malformed_partial_and_duplicate_items(self, request):
        request.return_value = response(dict(id=2, country=["越南"], city=["未知", "河内"]),
                                        dict(id=1, country=["泰国"]), dict(id=1, country=["中国"]),
                                        dict(id=3, city=["东京"], country=["日本"]))
        a = dict(country="Thailand", city="未知")
        b = dict(country="Việt Nam", city="Hà Nội")
        c = dict(country="日本", city="東京")
        self.run_rows(a, b, c)
        self.assertEqual((a["country"], a["translation_status"]), ("Thailand", "失败"))
        self.assertEqual((b["country"], b["city"], b["translation_status"]), ("越南", "Hà Nội", "部分失败"))
        self.assertEqual((c["country"], c["city"]), ("日本", "东京"))
        self.assertTrue(a["translation_warning"] and b["translation_warning"])
        self.run_rows(a, b, c)
        self.assertEqual(len(request.call_args.args[1]), 2)

    @patch("workbench.location.translate._request")
    def test_failure_does_not_change_location_or_leak_response(self, request):
        request.side_effect = [TimeoutError("私密内容"), ("私密内容", 11, None)]
        row = dict(country="Vietnam", city="Hanoi", reasoning="模拟", confidence=.8)
        self.run_rows(row)
        self.assertIsNone(row["translation_input_tokens"])
        self.run_rows(row)
        self.assertEqual((row["translation_input_tokens"], row["translation_output_tokens"]), (11, None))
        self.assertEqual((row["country"], row["city"], row["confidence"]), ("Vietnam", "Hanoi", .8))
        self.assertEqual(row["translation_status"], "失败")
        self.assertNotIn("私密内容", str(row))

    @patch("workbench.location.translate._request")
    def test_chunking_counts_each_request_once(self, request):
        rows = [dict(country="France", city=f"City{i}") for i in range(17)]
        request.side_effect = [TimeoutError(), response(dict(id=1, country=["法国"], city=["里昂"]))]
        self.run_rows(*rows)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(rows[-1]["city"], "里昂")
        self.assertEqual([r["translation_input_tokens"] for r in rows], [None] + [0] * 15 + [100])

    @patch("workbench.location.translate._request")
    def test_prior_gpt_versions_do_not_share_new_cache_or_conversion(self, request):
        request.return_value = response(dict(id=1, country=["法國"]))
        for channel in ("api", "codex"):
            previous = translate.config(backend=channel, previous=True)
            current = translate.config(backend=channel)
            self.assertNotEqual(previous["translation_version"], current["translation_version"])
            for version, name in [(previous, "法國"), (current, "法国")] * 2:
                row = dict(country="France")
                self.run_rows(row, config=version)
                self.assertEqual(row["country"], name)
        self.assertEqual(request.call_count, 4)

    def test_cli_translation_strength_does_not_change_judge_or_api(self):
        api = translate.config(backend="api")
        self.assertEqual(translate.config(backend="codex")["translation_effort"], "medium")
        self.assertEqual(translate.judge.gpt_settings("codex")["effort"], "ultra")
        with patch.dict(os.environ, CODEX_TRANSLATION_EFFORT="high"):
            self.assertEqual(translate.config(backend="codex")["translation_effort"], "high")
            self.assertEqual(translate.config(backend="api"), api)
            self.assertEqual(translate.judge.gpt_settings("codex", analysis=True)["effort"], "ultra")
        with patch.dict(os.environ, CODEX_TRANSLATION_EFFORT="  "):
            self.assertEqual(translate.config(backend="codex")["translation_effort"], "ultra")

    @patch("workbench.location.translate._request")
    def test_cache_isolates_backend_effort_and_legacy(self, request):
        request.return_value = response(dict(id=1, country=["法国"]))
        api = translate.config()
        model = api["translation_model"]
        legacy = translate.legacy_config(V6_VERSION, model)
        with patch.dict(os.environ, CODEX_MODEL=model, CODEX_REASONING_EFFORT="medium"):
            cli = translate.config(backend="codex")
        with patch.dict(os.environ, JUDGE_REASONING_EFFORT=""):
            low = translate.config()
            self.assertIsNone(low["translation_effort"])
        for option in (api, cli, low, legacy, api, cli, low, legacy):
            self.run_rows(dict(country="France"), config=option)
        self.assertEqual(request.call_count, 4)
        for invalid in (dict(legacy, translation_version=api["translation_version"]),
                        dict(api, translation_backend="codex"), dict(cli, translation_effort="ultra")):
            with self.assertRaises(ConfigurationError):
                self.run_rows(dict(country="France"), config=invalid)
        self.assertEqual(request.call_count, 4)

    @patch("workbench.location.translate._request")
    def test_landmarks_use_new_template_and_do_not_hit_old_cache(self, request):
        from predict import check_translation, review_reasons
        from workbench.ui.places import translation_display, place_card

        source = dict(country="Myanmar", city="Amarapura", geo_locality="U Bein Bridge",
                      confidence=.94, reasoning="桥体", evidence_details="[]")
        old = translate.config(V6_VERSION, "codex", match_version="ff7f59d4a5e8")
        self.assertEqual(old["translation_version"], "ff7f59d4a5e8")
        self.assertEqual(check_translation(dict(prompt_version=V6_VERSION, translation=old)), old)
        item = dict(id=1, country=["缅甸"], city=["阿马拉布拉"])
        request.side_effect = [response(dict(item, geo_locality=["乌本大桥"])),
                               response(dict(item, geo_locality=["乌本桥"]))]
        row = dict(source)
        self.run_rows(row, config=old)
        self.assertEqual(request.call_args.kwargs["prompt"], translate.V6_PROMPT)
        self.run_rows(row, version=V6_VERSION)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args.args[1][0]["geo_locality"], "U Bein Bridge")
        self.assertEqual(row["translation_status"], "成功")
        self.assertEqual(row["geo_district"], "未知")
        self.assertEqual(row["geo_locality"], "乌本桥")
        self.assertIn("原名 · U Bein Bridge", place_card(row))
        self.assertNotIn("地名翻译不完整", review_reasons(row))
        self.assertEqual(translation_display(row), ("成功", ""))

    @patch("workbench.location.translate._request")
    def test_unconfirmed_landmark_separate_from_city_or_service_failure(self, request):
        from predict import review_reasons
        from workbench.ui.places import translation_display

        row = dict(country="中国", city="上海市", geo_locality="东方明珠广播电视塔",
                   confidence=.90, reasoning="塔", evidence_details="[]")
        request.side_effect = [response(dict(id=1, country=["中国"], city=["上海市"], geo_locality=[])),
                               response(dict(id=1, country=["中国"], city=[], geo_locality=[])),
                               TimeoutError()]
        self.run_rows(row)
        self.assertEqual(row["geo_locality"], "东方明珠广播电视塔")
        self.assertEqual(translation_display(row), ("具体地点保留原名", ""))
        self.assertNotIn("地名翻译不完整", review_reasons(row))
        self.run_rows(row)
        self.assertEqual(translation_display(row)[0], "部分失败")
        self.assertIn("城市", translation_display(row)[1])
        self.assertIn("地名翻译不完整", review_reasons(row))
        self.run_rows(row)
        self.assertEqual(translation_display(row)[0], "失败")
        self.assertIn("地名翻译不完整", review_reasons(row))

    def test_old_final_and_candidate_notices_stay_separate(self):
        from workbench.ui.places import translation_display
        warning = "预测的乡镇或街道译名或层级未确认，已保留原文，请核对。候选 A的城市未能翻译，已保留原名。"
        row = dict(translation_status="部分失败", translation_warning=warning)
        self.assertEqual(translation_display(row), ("具体地点保留原名", ""))
        self.assertEqual(translation_display(row, role="候选 A"), ("部分失败", "城市未能翻译，已保留原名。"))
        self.assertEqual(row["translation_warning"], warning)
        self.assertEqual(row["translation_status"], "部分失败")

    @patch("workbench.location.translate._request")
    def test_fresh_repeat_is_isolated_and_stops_on_configuration_error(self, request):
        request.side_effect = [response(dict(id=1, country=["法国"], city=["里昂"])),
                               response(dict(id=1, country=["法国"], city=["里昂市"])),
                               ConfigurationError("通道无法使用")]
        row = dict(country="France", city="Lyon")
        self.run_rows(row)
        translate.translate_rows([row], cache_path=self.cache, fresh=True)
        self.assertEqual(row["city"], "里昂市")
        self.run_rows(row)
        self.assertEqual(row["city"], "里昂")
        with self.assertRaisesRegex(ConfigurationError, "通道"):
            translate.translate_rows([dict(row, geo_locality=str(i)) for i in range(17)], fresh=True)
        self.assertEqual(request.call_count, 3)

    def test_text_only_api(self):
        def respond(request, **kwargs):
            self.assertEqual(request.extensions["timeout"]["read"], 240)
            body = json.loads(request.content)
            self.assertEqual(request.url.host, "api.openai.com")
            self.assertEqual(request.url.path, "/v1/responses")
            self.assertEqual(body["model"], "gpt-6.2-sol")
            self.assertEqual(body["reasoning"]["effort"], "medium")
            self.assertFalse(body["store"])
            self.assertTrue(body["text"]["format"]["strict"])
            schema = body["text"]["format"]["schema"]
            self.assertEqual(set(schema["$defs"]["Place"]["required"]), {"id", *translate.FIELDS})
            self.assertIn(translate.PROMPT.strip(), body["instructions"])
            content, = body["input"][0]["content"]
            self.assertEqual(content["type"], "input_text")
            self.assertEqual(json.loads(content["text"]), {"places": [{"id": 1, "country": "Thailand"}]})
            self.assertNotIn("私密", str(body))
            text = response(dict(id=1, country=["泰国"], city=[], geo_district=[], geo_locality=[]))[0]
            reply = dict(id="offline", model="gpt-6.2-sol", object="response", status="completed",
                         output=[dict(type="message", role="assistant", content=[dict(type="output_text", text=text)])],
                         usage=dict(input_tokens=5, output_tokens=3, total_tokens=8))
            return httpx.Response(200, request=request, json=reply)

        row = dict(country="Thailand", city="未知", evidence_details="私密", image_name="私密", reasoning="私密")
        with patch.object(httpx.Client, "send", side_effect=respond), patch.dict(os.environ, DASHSCOPE_API_KEY=""):
            self.run_rows(row)
        self.assertEqual((row["country"], row["city"]), ("泰国", "未知"))
        self.assertEqual((row["translation_input_tokens"], row["translation_output_tokens"]), (5, 3))
        self.assertEqual((row["translation_backend"], row["translation_effort"]), ("api", "medium"))

    @patch("workbench.location.judge.openai.OpenAI", side_effect=AssertionError("禁止回退"))
    def test_text_only_cli_and_failure(self, api):
        def simulate(args, **kwargs):
            self.assertNotIn("--image", args)
            self.assertIn('model_reasoning_effort="medium"', args)
            self.assertEqual(args[args.index("--model") + 1], "gpt-6.3-astra")
            prompt = kwargs["input"].decode()
            self.assertNotIn("私密", prompt)
            self.assertNotIn("图片", prompt)
            self.assertIn("Thailand", prompt)
            folder = kwargs["cwd"]
            self.assertEqual(json.loads((folder / "schema.json").read_text()), translate.SCHEMA)
            text = response(dict(id=1, country=["泰国"], city=[], geo_district=[], geo_locality=[]))[0]
            (folder / "result.json").write_text(text)
            event = dict(type="turn.completed", usage=dict(input_tokens=31, output_tokens=9))
            return subprocess.CompletedProcess(args, 0, json.dumps(event).encode(), b"")

        self.cli.side_effect = simulate
        row = dict(country="Thailand", image_name="私密", reasoning="私密")
        selected = translate.config(backend="codex")
        with patch("workbench.common.codex_gpt.check_login", return_value="codex"):
            self.run_rows(row, config=selected)
            self.assertEqual((row["country"], row["translation_backend"]), ("泰国", "codex"))
            self.assertEqual((row["translation_input_tokens"], row["translation_output_tokens"]), (31, 9))
            self.cli.side_effect = subprocess.TimeoutExpired([], 240)
            bad = dict(country="France")
            self.run_rows(bad, config=selected)
            self.assertEqual((bad["country"], bad["translation_status"]), ("France", "失败"))
            self.assertTrue(bad["translation_warning"])
            self.run_rows(row, config=selected)
            self.assertEqual(self.cli.call_count, 2)
        api.assert_not_called()

    def test_legacy_text_only_api(self):
        def respond(request, **kwargs):
            self.assertEqual(request.extensions["timeout"]["read"], 240)
            body = json.loads(request.content)
            self.assertEqual(request.url.host, "example.invalid")
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(body["messages"][0]["content"], translate.V6_PROMPT)
            self.assertEqual(json.loads(body["messages"][1]["content"]),
                             {"places": [{"id": 1, "country": "Thailand"}]})
            self.assertNotIn("私密", str(body))
            text = response(dict(id=1, country=["泰国"]))[0]
            reply = dict(id="offline", model="qwen-plus", created=1, object="chat.completion",
                         choices=[dict(index=0, finish_reason="stop", message=dict(content=text, role="assistant"))],
                         usage=dict(prompt_tokens=5, completion_tokens=3, total_tokens=8))
            return httpx.Response(200, request=request, json=reply)

        row = dict(country="Thailand", city="未知", evidence_details="私密", image_name="私密", reasoning="私密")
        with patch.object(httpx.Client, "send", side_effect=respond):
            self.run_rows(row, config=translate.legacy_config(V6_VERSION, "qwen-plus"))
        self.assertEqual(row["country"], "泰国")
        self.assertEqual((row["translation_input_tokens"], row["translation_output_tokens"]), (5, 3))
