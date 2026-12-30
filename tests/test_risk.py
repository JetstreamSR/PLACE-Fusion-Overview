"""仅用合成首轮记录验证风险筛查与复核分流。"""

import json
import unittest

from predict import review_reasons, route_review
from workbench.evaluation.risk import TITLES, screen


def prediction(country="泰国", city="曼谷"):
    return dict(country=country, city=city, confidence=0.95, reasoning="排除车辆与字幕，核实现场路牌",
                evidence_details=json.dumps([dict(id=1, description="路牌", bbox=[0, 0, 100, 100])]))


def record(code="none", reason="无", **changes):
    row = dict(prediction(), fusion_a=json.dumps(prediction()), fusion_b=json.dumps(prediction("Thailand", "Bangkok")),
               fusion_audit=json.dumps(dict(decision="融合", risk_code=code, risk_reason=reason)))
    return {**row, **changes}


class RiskTest(unittest.TestCase):
    def test_assessed_reason_and_manual_decision_are_independent(self):
        for code, title in TITLES.items():
            with self.subTest(code=code):
                row = record(code, "具体依据缺口")
                flags = screen(row)
                self.assertTrue(flags.assessable and flags.paired)
                self.assertFalse(flags.disagreement)
                self.assertEqual((flags.title, flags.reason), (title, "具体依据缺口"))
                self.assertEqual(review_reasons(row), [title])
                route_review(row)
                self.assertEqual(row["review_status"], "待审核")
                row.update(review_status="已修正", review_city="清迈", retry_city="清迈")
                route_review(row)
                self.assertEqual(row["review_status"], "已修正")
                self.assertEqual(screen(row), flags)

    def test_disagreement_and_keyword_mentions_do_not_flag(self):
        for city in ("清迈", "未知"):
            row = record(fusion_b=json.dumps(prediction(city=city)), warnings="候选地点或层级不一致")
            flags = screen(row)
            self.assertTrue(flags.paired and flags.disagreement and flags.assessable)
            self.assertFalse(flags.title or flags.reason)
            self.assertFalse(review_reasons(row))
            row["warnings"] += "、证据框异常"
            self.assertEqual(review_reasons(row), ["输出或图片警告"])

    def test_missing_box_and_confidence_trigger_quality_review_only(self):
        row = record(confidence=.3, evidence_details="[]")
        flags = screen(row)
        self.assertFalse(flags.title)
        self.assertEqual(flags.check, "证据或框缺失")
        self.assertEqual(review_reasons(row), ["置信度低于 0.70", flags.check])

    def test_unavailable_is_different_from_no_suspicion(self):
        for row in (prediction(), record(fusion_audit='{"decision":"融合"}'),
                    record(fusion_b=None), record(fusion_b='{"city":4}'), record(fusion_audit="bad"),
                    record(fusion_a=json.dumps(dict(prediction(), reasoning="技术失败"))),
                    record("mobile", "仅有车辆", country="未知", city="未知"),
                    record("city", "未核实城市", city="未知"), record(reasoning="技术失败")):
            with self.subTest(row=row):
                flags = screen(row)
                self.assertFalse(flags.assessable or flags.title or flags.reason)
                self.assertIsNone(flags.columns()["risk_title"])
        flags = screen(record("country", "多个国家都用这种路标", city="未知"))
        self.assertTrue(flags.assessable)
        self.assertEqual(flags.title, TITLES["country"])

    def test_secondary_translation_warnings_never_erase_the_manual_record(self):
        candidate = "候选 A的城市译名或层级未确认，已保留原文，请核对。候选 B的国家未能翻译，已保留原名。"
        for status, warning in [("成功", candidate),
                                ("部分失败", "预测的区县、乡镇或街道译名或层级未确认，已保留原文，请核对。" + candidate),
                                ("失败", "预测的乡镇或街道未能翻译，已保留原名。")]:
            row = record(translation_status=status, translation_warning=warning, review_status="待审核")
            route_review(row)
            self.assertEqual(row["review_status"], "自动完成")
            self.assertEqual(row["translation_warning"], warning)
            row.update(review_time="已记录", review_status="待审核", review_comment="保留")
            route_review(row)
            self.assertEqual((row["review_status"], row["review_comment"]), ("待审核", "保留"))
        for warning in ("预测的城市、区县译名或层级未确认，已保留原文，请核对。" + candidate,
                        "预测的国家未能翻译，已保留原名。", "候选记录格式异常，已跳过。", ""):
            row = record(translation_status="部分失败", translation_warning=warning)
            self.assertEqual(review_reasons(row), ["地名翻译不完整"])

    def test_clue_must_be_verified_against_a_real_country_prediction_and_its_box(self):
        unknown = dict(prediction("未知", "未知"), evidence_details="[]")
        review = dict(source="A", ref="E1", id=1, verdict="支持", reason="看清文字")
        audit = dict(decision="拒答", level="不可定位", candidate="无", country_clue="E1",
                     observations=dict(observations=[dict(ref="E1", observation="Thailand")]), reviews=[review])

        def refused(**changes):
            return record(**unknown, fusion_b=json.dumps(unknown), fusion_audit=json.dumps(dict(audit, **changes)))

        self.assertIn("经核验的国家线索", screen(refused()).over_refusal_reason)
        self.assertEqual(review_reasons(refused()), ["国家未知", "疑似过度拒答"])
        for fields in (dict(country_clue="无"), dict(country_clue="M1"), dict(observations={}),
                       dict(reviews=[dict(review, verdict="矛盾")]), dict(reviews=[dict(review, id=2)]),
                       dict(reviews=[dict(review, source="B")]), dict(reviews=[])):
            self.assertFalse(screen(refused(**fields)).over_refusal)
        no_box = dict(prediction(), evidence_details=json.dumps([dict(id=1, description="路牌")]))
        self.assertFalse(screen(dict(refused(), fusion_a=json.dumps(no_box))).over_refusal)
