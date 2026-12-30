"""只使用内存中的预测和答案，验证无答案筛查、双表匹配和错例排序。"""

import json
import unittest
from io import BytesIO

from openpyxl import Workbook

from evaluate import evaluate_report, read_prediction_rows, screening_summary, screening_text


def csv_file(text):
    file = BytesIO(text.encode())
    file.name = "test.csv"
    return file


def workbook(rows, details):
    book = Workbook()
    for sheet, records, columns in (
        (book.active, rows, ["image_name", "country", "city", "confidence", "reasoning"]),
        (book.create_sheet("完整记录"), details, list(details[0])),
    ):
        sheet.append(columns)
        for row in records:
            sheet.append([row.get(key) for key in columns])
    file = BytesIO()
    file.name = "test.xlsx"
    book.save(file)
    book.close()
    return file


def prediction(name, country="泰国", city="曼谷", confidence=.6, reasoning="示例"):
    return dict(image_name=name, country=country, city=city, confidence=confidence, reasoning=reasoning)


def fused(name, code="none", reason="无", *, b="Bangkok", **kwargs):
    audit = dict(judge="测试评审", calls=[])
    if code:
        audit.update(risk_code=code, risk_reason=reason)
    return dict(prediction(name, **kwargs),
                fusion_a=json.dumps(prediction("a")),
                fusion_b=json.dumps(prediction("b", "Thailand", b)),
                fusion_audit=json.dumps(audit))


class RiskReportTest(unittest.TestCase):
    def test_mixed_denominators_without_truth(self):
        rows = [
            fused("同义"),
            fused("疑点", "mobile", "只有车牌", b="清迈", city="未知"),
            fused("拒答", country="未知", city="未知"),
            fused("旧批次", code=""),
            dict(fused("降级"), fusion_b=json.dumps(prediction("b", reasoning="技术失败"))),
            prediction("单模型"),
            prediction("故障", "未知", "未知", reasoning="技术失败 · 未响应"),
            prediction("仅有城市", "未知"),
            prediction("空白", city=""),
        ]
        self.assertEqual(screening_summary(rows), {
            "完整定位率": (4, 9), "部分或完全拒答": (2, 6),
            "候选分歧率": (1, 4), "疑似过度推断占比": (1, 2),
        })
        text = screening_text(rows)
        self.assertIn("疑点 · 依赖可移动线索 · 只有车牌", text)
        self.assertIn("技术失败 1 张", text)
        self.assertIn("50.00% (1/2)", text)
        self.assertNotIn("准确率", text)
        self.assertNotIn("合理拒答", text)

    def test_five_columns_are_not_negative_evidence(self):
        source = csv_file("image_name,country,city,confidence,reasoning\na,泰国,曼谷,0.8,示例\n")
        rows = read_prediction_rows(source)
        self.assertEqual(rows[0]["image_name"], "a")
        self.assertEqual(screening_summary(rows)["候选分歧率"], (0, 0))
        self.assertIn("疑似过度推断占比　N/A", screening_text(rows))
        self.assertEqual(screening_summary([fused("无风险")])["疑似过度推断占比"], (0, 1))
        self.assertTrue(all(pair == (0, 0) for pair in screening_summary([]).values()))

    def test_match_by_name_and_rank_only_wrong_complete_locations(self):
        rows = [
            fused("低", confidence=.1), fused("高", confidence=.95),
            fused("正确", "city", "城市级线索不足"),
            fused("缺城市标签", confidence=.98), fused("只报国家", city="未知"),
        ]
        source = workbook(rows, rows[::-1])
        answers = csv_file("image_name,country,city\n低,泰国,清迈\n高,日本,东京\n正确,Thailand,Bangkok\n"
                           "缺城市标签,日本,\n只报国家,泰国,清迈\n缺预测,泰国,曼谷\n")
        restored = read_prediction_rows(source)
        self.assertEqual([row["image_name"] for row in restored], [row["image_name"] for row in rows])
        report = evaluate_report(source, answers)
        self.assertEqual(report.screening, screening_summary(rows))
        self.assertIn(screening_text(rows), report.text)
        self.assertEqual(report.wrong_ranked, [
            {"图片": "高", "置信度": .95, "首轮": "泰国/曼谷", "参考": "日本/东京"},
            {"图片": "低", "置信度": .1, "首轮": "泰国/曼谷", "参考": "泰国/清迈"},
        ])
        self.assertEqual(report.metrics["完整定位率"], "66.67% (4/6)")
        self.assertEqual(report.screening["完整定位率"], (4, 5))
        self.assertIn("正确 · 城市依据不足 · 城市级线索不足", report.text)
        self.assertLess(report.text.index("高 · 95.00%"), report.text.index("低 · 10.00%"))

    def test_do_not_join_mismatched_records(self):
        row = fused("a")
        for changed in (dict(row, city="清迈"), dict(row, image_name="b")):
            with self.assertRaisesRegex(ValueError, "不一致"):
                read_prediction_rows(workbook([row], [changed]))
        with self.assertRaisesRegex(ValueError, "重复"):
            read_prediction_rows(workbook([row], [row, row]))

    def test_refusal_report_explains_each_level_and_excludes_downgrades(self):
        def incomplete(name, decision, **fields):
            return dict(fused(name, city="未知", **fields), fusion_audit=json.dumps(dict(decision=decision)))
        rows = [incomplete("只报国家", "仅国家"), incomplete("全拒", "拒答", country="未知", b="清迈"),
                incomplete("城市有分歧", "仅国家", b="清迈"), incomplete("故障", "降级至 A")]
        self.assertEqual(screening_summary(rows)["疑似过度拒答"], (2, 3))
        text = screening_text(rows)
        self.assertIn("只报国家 · 两路候选给出同一国家和城市，融合只保留国家", text)
        self.assertIn("全拒 · 两路候选给出同一国家，融合后未能定位", text)
