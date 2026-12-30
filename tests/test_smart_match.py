"""仅模拟 GPT 的结构化回复，不启动 CLI，不读取真实批次。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from workbench.location import judge
from workbench.evaluation import smart_match as match
from workbench.evaluation.place_text import match_location


CITY = ("德国", "München", "德国", "慕尼黑")
COUNTRY = ("Deutschland", "", "德国", "慕尼黑")
OTHER = ("奥地利", "Vienna", "德国", "慕尼黑")


def item(i, country="相同", city="相同", reason="同一城市的德语和中文名称。"):
    return dict(id=i, country=country, city=city, reason=reason)


def response(*items, inp=60, out=10):
    return SimpleNamespace(status="completed", model="test", output_text=json.dumps({"matches": items}),
                           usage=SimpleNamespace(input_tokens=inp, output_tokens=out))


class SmartMatchTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch("workbench.common.codex_gpt.subprocess.run", side_effect=AssertionError("禁止 CLI")))
        self.enterContext(patch.dict(os.environ, JUDGE_MODEL="judge-C", JUDGE_REASONING_EFFORT="medium",
            ERROR_ANALYSIS_MODEL="different", GPT_BACKEND="api", OPENAI_API_KEY="mock",
            CODEX_MODEL="astra-C", CODEX_REASONING_EFFORT="ultra", CODEX_TRANSLATION_EFFORT="low"))
        self.sdk = self.enterContext(patch("workbench.location.judge.openai.OpenAI"))
        self.send = self.sdk.return_value.responses.create
        self.send.return_value = response(item(1))
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())) / "cache"
        self.config = match.settings()

    def resolve(self, *pairs, config=None):
        return match.resolve(pairs, config or self.config, cache_dir=self.cache)

    def test_refresh_ignores_full_cache_and_keeps_old_verdicts_on_partial_failure(self):
        self.send.return_value = response(item(1), item(2, "不同", "不同", "两国不同。"))
        previous, _ = self.resolve(CITY, OTHER)
        self.assertEqual(len(previous), 2)
        self.send.return_value = response(item(1, reason="新的判定。"))
        _, partial = match.resolve([CITY, OTHER], self.config, cache_dir=self.cache, refresh=True)
        self.assertEqual((partial["requested"], partial["cached"], partial["failed"]), (2, 0, 1))
        self.assertEqual(self.resolve(CITY, OTHER)[0], previous)
        self.send.return_value = response(item(1, reason="新的判定。"), item(2, "不同", "不同", "两国不同。"))
        updated, usage = match.resolve([CITY, OTHER], self.config, cache_dir=self.cache, refresh=True)
        self.assertEqual(usage["failed"], 0)
        self.assertEqual(updated[CITY]["reason"], "新的判定。")
        self.assertEqual(self.resolve(CITY, OTHER)[0], updated)
        self.assertEqual(self.send.call_count, 3)

    def test_originals_and_aliases_help_check_the_primary_names_without_other_fields(self):
        row = dict(country="缅甸", city="阿马拉布拉", country_original="Myanmar",
                   city_original="Amarapura", country_aliases='["缅甸联邦共和国"]',
                   city_aliases='["阿玛拉布拉","阿玛拉普拉"]', image_name="private.jpg",
                   geo_district="其他字段", reasoning="说明", review_comment="备注")
        answer = dict(country="缅甸", city="阿玛拉布拉", scene_type="照片", source="来源")
        local = match_location(row, answer)
        self.assertEqual(local.city, "别名匹配")
        self.assertFalse(local.city_ok)
        decisions, usage = self.resolve(local.pair, local.pair)
        self.assertEqual(usage["requested"], 1)
        text = self.send.call_args.kwargs["input"][0]["content"][0]["text"]
        self.assertEqual(json.loads(text), {"pairs": [dict(
            id=1, pred_country="缅甸", pred_city="阿马拉布拉", truth_country="缅甸",
            truth_city="阿玛拉布拉", country_original="Myanmar", city_original="Amarapura",
            country_aliases=["缅甸联邦共和国"], city_aliases=["阿玛拉布拉", "阿玛拉普拉"])]})
        self.assertTrue(match_location(row, answer, smart={"decisions": decisions}).city_ok)
        self.assertEqual(self.resolve(local.pair)[1]["cached"], 1)
        for change in (dict(city_original="另一个原名"), dict(city_aliases='["另一个译名"]')):
            other = match_location(dict(row, **change), answer, smart={"decisions": decisions})
            self.assertFalse(other.city_ok)
            self.assertEqual(self.resolve(other.pair)[1]["cached"], 0)

    def test_country_only_does_not_send_or_credit_city_hints(self):
        row = dict(country="泰王国", country_original="Thailand", city="未知",
                   city_original="Bangkok", city_aliases='["曼谷"]')
        answer = dict(country="泰国", city="曼谷")
        pair = match_location(row, answer).pair
        self.assertEqual(pair, ("泰王国", "", "泰国", "", "Thailand", "", (), ()))
        self.assertFalse(self.resolve(pair)[0])
        self.send.return_value = response(item(1, city="不确定", reason="该国全称。"))
        decisions, _ = self.resolve(pair)
        result = match_location(row, answer, smart={"decisions": decisions})
        self.assertTrue(result.country_ok)
        self.assertFalse(result.city_ok)
        self.assertIsNone(match_location(dict(row, country="日本", city="曼谷"), answer).pair)
        self.assertIsNone(match_location(dict(row, country="泰国", city="曼谷府"), answer).pair)

    def test_malformed_auxiliary_names_are_ignored(self):
        row = dict(country="泰国", country_original="泰国", city="甲", city_original="甲\n乙",
                   country_aliases='["泰國","未知"]', city_aliases='["乙","丙","丁"]')
        pair = match_location(row, dict(country="泰国", city="乙")).pair
        self.assertEqual(pair, ("泰国", "甲", "泰国", "乙"))
        self.assertEqual(self.resolve(pair + ("", "", (), ("乙", "丙", "丁")))[1]["requested"], 0)
        self.sdk.assert_not_called()

    def test_anonymous_batch_reordered_deduplicated_cached_and_text_only(self):
        self.send.return_value = response(item(2, city="不确定", reason="国家名称相同，城市缺失。"), item(1))
        results, usage = self.resolve(CITY, COUNTRY, CITY)
        self.assertEqual(results[CITY]["city"], "相同")
        self.assertEqual(results[COUNTRY]["city"], "不确定")
        self.assertEqual(set(results[CITY]), {"country", "city", "reason"})
        self.assertEqual(usage, dict(cached=0, requested=2, failed=0, input_tokens=60, output_tokens=10))
        kwargs = self.send.call_args.kwargs
        self.assertEqual(kwargs["model"], "judge-C")
        self.assertEqual(kwargs["reasoning"]["effort"], "medium")
        self.assertFalse(kwargs["store"])
        self.assertTrue(kwargs["text"]["format"]["strict"])
        self.assertEqual(kwargs["text"]["format"]["schema"], match.SCHEMA)
        content, = kwargs["input"][0]["content"]
        self.assertEqual(content["type"], "input_text")
        self.assertEqual(json.loads(content["text"]), {"pairs": [
            dict(id=1, pred_country="德国", pred_city="München", truth_country="德国", truth_city="慕尼黑"),
            dict(id=2, pred_country="Deutschland", pred_city="", truth_country="德国", truth_city="慕尼黑")]})
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            cached, usage = self.resolve(COUNTRY, CITY)
        self.assertEqual(cached, results)
        self.assertEqual(usage, dict(cached=2, failed=0, requested=0, input_tokens=0, output_tokens=0))
        self.send.assert_called_once()

    def test_codex_matches_c_effort_and_never_falls_back_to_api(self):
        config = match.settings("codex")
        login = self.enterContext(patch("workbench.common.codex_gpt.check_login", return_value="offline"))
        cli = self.enterContext(patch("workbench.common.codex_gpt.structured", return_value=(
            response(item(1)).output_text, dict(input_tokens=50, output_tokens=14))))
        results, usage = self.resolve(CITY, config=config)
        self.assertEqual(cli.call_args.args[:3], ("offline", "astra-C", "ultra"))
        self.assertEqual(cli.call_args.args[4][0]["type"], "input_text")
        self.assertEqual((results[CITY]["city"], usage["output_tokens"]), ("相同", 14))
        login.side_effect = judge.ConfigurationError("private-login")
        results, usage = self.resolve(CITY, OTHER, config=config)
        self.assertEqual(list(results), [CITY])
        self.assertEqual((usage["failed"], usage["requested"], usage["cached"]), (1, 0, 1))
        self.assertNotIn("private-login", usage["warning"])
        self.sdk.assert_not_called()

    def test_no_request_with_no_pairs_or_missing_country(self):
        self.assertEqual(self.resolve()[1]["requested"], 0)
        results, usage = self.resolve(("未知", "慕尼黑", "德国", "慕尼黑"), ("法国", "", "", ""))
        self.assertFalse(results)
        self.assertEqual((usage["failed"], usage["requested"]), (2, 0))
        self.assertFalse(self.cache.exists())
        self.sdk.assert_not_called()

    def test_only_verified_ids_count_and_bad_replies_do_not_enter_cache(self):
        self.send.return_value = response(item(2), item(2), item(99), item(1))
        results, usage = self.resolve(CITY, COUNTRY, OTHER)
        self.assertEqual(list(results), [CITY])
        self.assertEqual(usage["failed"], 2)
        self.send.return_value = response(item(2, country="不同", city="不同", reason="两国不同。"))
        results, usage = self.resolve(CITY, COUNTRY, OTHER)
        self.assertEqual((usage["cached"], usage["requested"], usage["failed"]), (1, 2, 1))
        self.assertEqual(results[OTHER]["country"], "不同")
        self.assertNotIn(COUNTRY, results)

    def test_missing_city_and_invalid_payloads_are_never_accepted(self):
        for bad in (item(1), item(1, city="不确定", reason=" "), item(True, city="不确定"),
                    item("1", city="不确定"), item(1, city="不确定", reason="字" * 121),
                    dict(item(1, city="不确定"), extra="private"), item(1, city="猜测")):
            self.send.return_value = response(bad)
            results, usage = self.resolve(COUNTRY)
            self.assertFalse(results)
            self.assertEqual(usage["failed"], 1)
        self.send.return_value = response(item(1, country="不同", city="相同"))
        self.assertFalse(self.resolve(OTHER)[0])
        self.send.return_value.output_text = "private-unparseable"
        results, usage = self.resolve(CITY)
        self.assertFalse(results)
        self.assertNotIn("private", usage["warning"])
        self.assertFalse(self.cache.exists())

    def test_cache_isolated_by_model_effort_backend_version_and_all_names(self):
        self.resolve(CITY)
        for key, value in (("model", "other"), ("effort", "high"), ("backend", "codex"), ("version", "other")):
            self.assertNotEqual(match._key(self.config, CITY), match._key(dict(self.config, **{key: value}), CITY))
        for index in range(4):
            changed = list(CITY)
            changed[index] += "新"
            self.resolve(tuple(changed))
        path = self.cache / (match._key(self.config, CITY) + ".json")
        path.write_text("{")
        self.assertEqual(self.resolve(CITY)[1]["requested"], 1)
        self.assertEqual(self.send.call_count, 6)

    def test_partial_usage_and_failed_request_preserve_earlier_work(self):
        pairs = [("德国", str(i), "德国", "慕尼黑") for i in range(4)]
        with patch.object(match, "BATCH_SIZE", 1):
            self.send.side_effect = [response(item(1)), response(item(1), out=None)]
            results, usage = self.resolve(*pairs[:2])
            self.assertEqual(len(results), 2)
            self.assertEqual((usage["input_tokens"], usage["output_tokens"]), (120, None))
            self.assertIn("Token", usage["warning"])
            self.send.side_effect = judge.openai.OpenAIError("private-failure")
            results, usage = self.resolve(*pairs)
            self.assertEqual(list(results), pairs[:2])
            self.assertEqual((usage["cached"], usage["requested"], usage["failed"]), (2, 1, 2))
            self.assertIsNone(usage["input_tokens"])
            self.assertNotIn("private", usage["warning"])
            self.assertEqual(self.send.call_count, 3)
