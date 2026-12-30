"""只在内存中构造工作簿，验证译名计分与新增筛查。"""

import json
import unittest
from io import BytesIO

from openpyxl import Workbook

from evaluate import aliases, evaluate_report, screening_summary
from workbench.evaluation.risk import screen


def prediction(name="a", country="泰国", city="坎查纳布里", **extra):
    return dict(image_name=name, country=country, city=city, confidence=.8, reasoning="路牌", **extra)


def fused(a, b, decision="拒答", **final):
    return dict(**final, fusion_a=json.dumps(a), fusion_b=json.dumps(b),
                fusion_audit=json.dumps(dict(decision=decision, judge="离线示例", calls=[])))


def report(rows, labels):
    book = Workbook()
    sheet = book.active
    sheet.title = "定位结果"
    keys = list(dict.fromkeys(k for row in rows for k in row))
    sheet.append(keys)
    for row in rows:
        sheet.append([row.get(k) for k in keys])
    source = BytesIO()
    source.name = "test.xlsx"
    book.save(source)
    book.close()
    truth = BytesIO(("image_name,country,city\n" + labels).encode())
    truth.name = "test.csv"
    return evaluate_report(source, truth)


class NameMatchingTest(unittest.TestCase):
    def test_primary_metrics_stay_strict_and_aliases_are_exact(self):
        rows = [
            prediction(city_aliases='["北碧府城", "北碧"]'),
            prediction("b", country_original="ประเทศไทย", city_original="กาญจนบุรี"),
            prediction("c", "Thailand", "Bangkok"),
            prediction("d", "日本", "北碧", country_aliases='["泰国"]'),
            prediction("e", city_aliases='["北碧府城"]'),
            prediction("f", "未知", "未知", country_aliases='["泰国"]', city_aliases='["北碧"]'),
            prediction("g", city="未知", city_original="北碧"),
            prediction("h", country="泰王国", country_aliases='["泰国"]', city="北碧"),
        ]
        result = report(rows, "a,泰国,北碧\nb,ประเทศไทย,กาญจนบุรี\nc,泰国,曼谷市\nd,泰国,北碧\n"
                              "e,泰国,北碧\nf,泰国,北碧\ng,泰国,北碧\nh,泰国,北碧\n")
        self.assertEqual(len(result.metrics), 6)
        self.assertEqual(result.metrics["国家准确率"], "50.00% (4/8)")
        self.assertEqual(result.metrics["城市准确率"], "12.50% (1/8)")
        self.assertEqual(result.alias_metrics, {"国家准确率": "75.00% (6/8)", "城市准确率": "50.00% (4/8)"})
        self.assertEqual([row["城市匹配"] for row in result.matches],
                         ["别名匹配", "别名匹配", "直接匹配", "未匹配", "未匹配", "拒答", "拒答", "别名匹配"])
        self.assertIn("国家直接匹配 · 城市别名匹配", result.text)

    def test_only_structured_alternatives_are_accepted(self):
        for value in ('北碧', '"北碧"', '["未知", null]', '["甲","乙","北碧"]', '{"city":"北碧"}'):
            self.assertEqual(aliases(prediction(city_aliases=value), "city"), [])
        self.assertEqual(aliases(prediction(city_aliases='["北碧", " 北碧 "]'), "city"), ["北碧"])

    def test_all_schemes_share_the_same_denominators(self):
        a, b = prediction(city_aliases='["北碧"]'), prediction(city="北碧")
        result = report([fused(a, b, "采纳 A", **a)], "a,泰国,北碧\nb,泰国,北碧\n")
        self.assertEqual([row["城市准确率"] for row in result.fusion],
                         ["0.00% (0/2)", "50.00% (1/2)", "0.00% (0/2)"])
        self.assertTrue(all(row["城市准确率（含别名）"] == "50.00% (1/2)" for row in result.fusion))
        self.assertEqual(len(result.matches), 6)
        self.assertEqual([row["图片"] for row in result.matches], ["a"] * 3 + ["b"] * 3)
        self.assertEqual(sum(row["城市匹配"] == "缺失预测" for row in result.matches), 3)

    def test_five_columns_still_work_without_alias_metadata(self):
        result = report([prediction(city="北碧")], "a,泰国,北碧\n")
        self.assertEqual(result.alias_metrics["城市准确率"], result.metrics["城市准确率"])
        self.assertNotIn("辅助评估", result.text)


class ReviewSignalTest(unittest.TestCase):
    def test_real_refusal_when_candidates_agree_on_country_or_city(self):
        a, b = prediction(city_original="กาญจนบุรี"), prediction(city="北碧", city_original="กาญจนบุรี")
        unknown = prediction(country="未知", city="未知")
        row = fused(a, b, **unknown)
        flags = screen(row)
        self.assertFalse(flags.title or flags.assessable or flags.disagreement)
        self.assertEqual(flags.alerts, ["疑似过度拒答"])
        self.assertTrue(flags.columns()["risk_over_refusal"])
        for other in (fused(a, b, "降级至 A", **unknown), fused(a, b, **prediction(city="未知")),
                      fused(a, prediction(country="美国", city="纽约"), **unknown), fused(unknown, unknown, **unknown),
                      fused(a, dict(b, reasoning="技术失败"), **unknown), dict(row, reasoning="技术失败")):
            self.assertFalse(screen(other).over_refusal)
        partial = fused(a, b, "仅国家", **prediction(city="未知"))
        other_city = prediction(city="曼谷")
        for candidate in (other_city, prediction(city="未知")):
            self.assertTrue(screen(fused(a, candidate, **unknown)).over_refusal)
        self.assertIn("只保留国家", screen(partial).over_refusal_reason)
        differing = fused(a, other_city, "仅国家", **prediction(city="未知"))
        self.assertFalse(screen(differing).over_refusal)
        self.assertEqual(screening_summary([row, partial, differing])["疑似过度拒答"], (2, 3))

    def test_large_boxes_use_only_final_evidence_and_strict_threshold(self):
        def evidence(*boxes):
            return json.dumps([dict(id=i, bbox=box) for i, box in enumerate(boxes, 1)])

        candidate = prediction(evidence_details=evidence([0, 0, 1000, 1000]))
        row = fused(candidate, candidate, "融合", **prediction(evidence_details=evidence([0, 0, 900, 1000])))
        too_big = dict(row, evidence_details=evidence([0, 0, 1, 1], [99, 0, 1000, 1000]))
        broken = dict(row, evidence_details=evidence([0, 0, 1001, 1000]))
        self.assertFalse(screen(row).large_box)
        self.assertEqual(screen(too_big).alerts, ["证据框过大"])
        self.assertEqual(screen(broken).alerts, ["证据或框缺失"])
        self.assertEqual(screening_summary([row, too_big, broken])["证据框过大"], (1, 2))
