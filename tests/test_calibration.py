"""用可手算的合成首轮预测验证拟合、复用与数据隔离。"""

import json
import math
import unittest
from copy import deepcopy

from workbench.evaluation.calibration import (
    apply, batch_metadata, check_profile, cross_fit, example, fit, half_fit_names, load_profile, place_key,
    profile_id, read_metadata, shift, signature_for, validate_profile
)


def row(i, **changes):
    result = dict(image_name=f"{i}.jpg", image_sha256=f"{i:064x}", model="A",
                  prompt_version="v4", country="泰国", city="曼谷", confidence=.8, reasoning="模拟依据")
    return {**result, **changes}


def answers(rows, hits=6):
    return {r["image_name"]: {"country": "Thailand" if i < hits else "Japan",
                              "city": "Bangkok", "SHA-256": r["image_sha256"]}
            for i, r in enumerate(rows)}


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.rows = [row(i) for i in range(10)]
        self.truth = answers(self.rows)
        self.profile = fit(self.rows, self.truth)

    def test_half_split_stable_across_order_names_and_predictions(self):
        for n in (20, 21, 47, 100, 150, 301):
            with self.subTest(n=n):
                rows = [row(i) for i in range(n)]
                chosen = half_fit_names(rows)
                self.assertEqual(len(chosen), n // 2)
                renamed = [dict(r, image_name="new-" + r["image_name"], confidence=.1, city="未知")
                           for r in reversed(rows)]
                self.assertEqual(half_fit_names(renamed), {"new-" + name for name in chosen})

    def test_half_split_checks_whole_batch_before_selecting_rows(self):
        with self.assertRaisesRegex(ValueError, "重复图片"):
            half_fit_names([*self.rows, row(9, image_name="copy.jpg")])
        with self.assertRaisesRegex(ValueError, "图片名重复"):
            half_fit_names([*self.rows, row(11, image_name="0.jpg")])
        with self.assertRaisesRegex(ValueError, "不一致"):
            half_fit_names([*self.rows, row(12, model="B")])
        with self.assertRaisesRegex(ValueError, "重复校准"):
            half_fit_names([*self.rows, *apply([row(20)], self.profile)])

    def test_cross_fit_uses_only_the_opposite_half_and_never_refits_adjusted_scores(self):
        rows = [row(i, review_comment="保留意见") for i in range(21)]
        truth = {**answers(rows[:10], 6), **answers(rows[10:], 3)}
        original = deepcopy(rows)
        result = cross_fit(rows, truth)
        self.assertEqual(rows, original)
        self.assertEqual(cross_fit(rows[::-1], truth), result[::-1])
        self.assertEqual(len({item["id"] for item in batch_metadata(result)}), 2)
        for i, (r, meta) in enumerate(zip(result, batch_metadata(result))):
            self.assertEqual(meta["fold"], 1 if i < 10 else 2)
            self.assertAlmostEqual(r["confidence"], 3 / 11 if i < 10 else .6)
            self.assertEqual((r["raw_confidence"], r["review_comment"]), (.8, "保留意见"))
        # 第一组答案改变，只能影响第二组的分数。
        changed = cross_fit(rows, {**truth, **answers(rows[:10], 4)})
        self.assertEqual([r["confidence"] for r in result[:10]], [r["confidence"] for r in changed[:10]])
        self.assertAlmostEqual(changed[-1]["confidence"], .4)
        with self.assertRaisesRegex(ValueError, "重复校准"):
            cross_fit(result, truth)
        with self.assertRaisesRegex(ValueError, "20 张"):
            cross_fit(rows[:19], truth)

    def test_cross_fit_preserves_skip_reasons_independently_per_direction(self):
        rows = [row(i) for i in range(24)]
        truth = {**answers(rows[:12], 8), **answers(rows[12:], 12)}
        rows[1].update(city="未知", country="未知", confidence=.1)
        rows[12].update(reasoning="技术失败 · 超时", confidence=0)
        rows[13].update(city="未知")
        result = cross_fit(rows, truth)
        meta = batch_metadata(result)
        self.assertEqual([meta[i]["status"] for i in (0, 1, 12, 13, 14)],
                         ["全部答对", "未报地点", "技术失败或无效预测", "有效样本不足 10 条", "已校准"])
        self.assertAlmostEqual(result[-1]["confidence"], 7/11)
        self.assertTrue(all(r["confidence"] == r["raw_confidence"] for r in result[:14]))
        skipped = cross_fit(rows, answers(rows, 24))
        self.assertTrue(all(m["status"] != "已校准" for m in batch_metadata(skipped)))

    def test_separate_offsets_for_national_and_joint_city_answer(self):
        country_rows = [row(i + 10, city="未知", confidence=.3) for i in range(10)]
        truth = {**self.truth, **answers(country_rows, 7)}
        profile = fit(self.rows + country_rows, truth)
        self.assertAlmostEqual(profile["groups"]["城市级"]["offset"], math.log(1.5 / 4))
        self.assertAlmostEqual(profile["groups"]["仅国家"]["offset"], math.log(49 / 9))
        test = [row(20), row(21, city="未知", confidence=.3)]
        before = deepcopy(test)
        city, country = apply(test, profile)
        self.assertAlmostEqual(city["confidence"], .6)
        self.assertAlmostEqual(country["confidence"], .7)
        self.assertEqual(test, before)
        self.assertEqual(city["raw_confidence"], .8)
        self.assertEqual(read_metadata(city)["status"], "已校准")
        self.assertEqual(read_metadata(country)["id"], profile_id(profile))
        self.assertEqual(place_key(truth["0.jpg"]), place_key(self.rows[0]))
        self.assertNotIn("Bangkok", json.dumps(profile))
        self.assertEqual(profile_id(profile), profile_id(fit(list(reversed(self.rows + country_rows)), truth)))

    def test_standard_score_equation_and_extreme_probabilities(self):
        for i, r in enumerate(self.rows):
            r["confidence"] = str(i / 9)
        group = fit(self.rows, self.truth)["groups"]["城市级"]
        shifted = [shift(r["confidence"], group["offset"]) for r in self.rows]
        self.assertAlmostEqual(sum(shifted), 6)
        self.assertTrue(0 < shifted[0] < shifted[-1] < 1)
        self.assertEqual(shifted, sorted(shifted))
        for value in (True, -1, 1.01, None, float("nan"), "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                shift(value, .2)

    def test_non_scoring_rows_and_interventions(self):
        for r in (row(0, country="未知", city="未知"), row(1, reasoning="技术失败 · 超时"),
                  row(2, fusion_audit=json.dumps({"decision": "降级至 A"}))):
            self.assertIsNone(example(r, self.truth["0.jpg"]))
        self.assertIsNone(example(row(0), dict(country="泰国", city="未知")))
        self.assertEqual(example(row(0, city="未知"), dict(country="泰国")), ("仅国家", True))
        test = row(23, review_country="日本", review_city="东京", retry_country="日本",
                   retry_confidence=.1, blind_level="不可定位")
        self.assertEqual(example(test, self.truth["0.jpg"]), ("城市级", True))
        self.assertEqual(apply([test], self.profile)[0]["retry_confidence"], .1)

    def test_skipped_rows_keep_raw_score_and_reason(self):
        test = [row(11, city="未知"), row(12, country="未知", city="未知", confidence=.1),
                row(13, reasoning="技术失败", confidence=0)]
        for old, new in zip(test, apply(test, self.profile)):
            self.assertEqual(old["confidence"], new["confidence"])
            self.assertIsNone(read_metadata(new)["offset"])
            self.assertNotEqual(read_metadata(new)["status"], "已校准")

    def test_insufficient_or_one_class_never_yields_a_finite_fit(self):
        for n, hits in ((9, 4), (10, 0), (10, 10)):
            subset = self.rows[:n]
            profile = fit(subset, answers(subset, hits))
            group = profile["groups"]["城市级"]
            self.assertEqual((group["n"], group["hits"]), (n, hits))
            self.assertIsNone(group["offset"])
            self.assertTrue(group["reason"])
            with self.assertRaises(ValueError):
                load_profile(json.dumps(profile).encode())

    def test_profile_is_bound_to_model_prompt_and_fusion_settings(self):
        config = dict(version="judge1", effort="medium")
        audit = json.dumps(dict(config, decision="融合"))
        rows = [dict(r, fusion_audit=audit, model="A + B → J") for r in self.rows]
        profile = fit(rows, self.truth)
        name = "A + B → J"
        check_profile(profile, signature_for(name, "v4", config), [])
        for wrong in (signature_for(name, "v4"), signature_for("B", "v4", config),
                      signature_for(name, "v3", config), signature_for(name, "v4", dict(config, effort="low")),
                      signature_for(name, "v4", dict(config, version="judge2"))):
            with self.assertRaises(ValueError):
                check_profile(profile, wrong, [])
        test = row(20, model=name, fusion_audit=json.dumps(dict(config, decision="降级至 B")))
        self.assertEqual(read_metadata(apply([test], profile)[0])["status"], "融合降级")

    def test_content_identity_and_no_recalibration(self):
        mismatched = deepcopy(self.truth)
        mismatched["0.jpg"]["SHA-256"] = "f" * 64
        for rows, truth in ((self.rows, mismatched), (self.rows[1:], self.truth),
                            ([row(1), *self.rows[1:]], self.truth), ([row(0, model="B"), *self.rows[1:]], self.truth)):
            with self.assertRaises(ValueError):
                fit(rows, truth)
        with self.assertRaisesRegex(ValueError, "重合"):
            apply([row(1, image_name="changed.jpg")], self.profile)
        output = apply([row(20)], self.profile)
        with self.assertRaisesRegex(ValueError, "重复校准"):
            apply(output, self.profile)
        with self.assertRaisesRegex(ValueError, "重复校准"):
            fit(output, answers(output))

    def test_profile_and_workbook_validation(self):
        restored = load_profile(json.dumps(self.profile).encode())
        self.assertEqual(restored, self.profile)
        for field, value in [("hits", 100), ("n", 0), ("offset", float("inf")), ("offset", True), ("offset", 90)]:
            profile = deepcopy(self.profile)
            profile["groups"]["城市级"][field] = value
            with self.assertRaises(ValueError):
                validate_profile(profile)
        with self.assertRaises(ValueError):
            load_profile(b"invalid")
        self.assertIsNone(read_metadata(row(14)))
        out, = apply([row(15)], restored)
        self.assertEqual(read_metadata({k: str(v) for k, v in out.items()}), read_metadata(out))
        for change in (dict(confidence=.91), dict(raw_confidence="nan"), dict(calibration="{}")):
            with self.assertRaises(ValueError):
                read_metadata(dict(out, **change))

    def test_oversized_metadata_is_rejected_before_inference(self):
        profile = dict(self.profile, places=[f"{i:032x}" for i in range(1000)],
                       images=[f"{i:064x}" for i in range(1000)])
        with self.assertRaisesRegex(ValueError, "Excel"):
            check_profile(profile, profile["signature"], [])
