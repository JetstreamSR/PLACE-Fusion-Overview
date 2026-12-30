"""仅用临时工作簿测试盲审筛选、存档和离线计分。"""

import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

from evaluate import blind_verdict, evaluate, is_refusal
from predict import DETAILS, STANDARD, restore, save_results


def prediction(name, country="未知", city="未知", reasoning="依据"):
    return dict(image_name=name, country=country, city=city, reasoning=reasoning, confidence=.5)


def blind(level, country="", city=""):
    return dict(blind_level=level, blind_country=country, blind_city=city, blind_time="2026-12-26T10:00:00")


class BlindReviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "results.xlsx"

    def test_refusal_filter(self):
        self.assertTrue(is_refusal(prediction("a")))
        self.assertTrue(is_refusal(prediction("b", "法国")))
        for row in [prediction("c", "法国", "里昂"), prediction("d", reasoning="技术失败 · 超时"),
                    prediction("e", "法国", ""), prediction("f", "未知", "里昂")]:
            self.assertFalse(is_refusal(row), row)

    def test_verdict(self):
        answer = dict(country="法国", city="里昂")
        self.assertEqual(blind_verdict({}, answer), "未提交")
        self.assertEqual(blind_verdict(blind("不可定位"), answer), "不可定位")
        self.assertEqual(blind_verdict(blind("仅国家", "France"), answer), "仅国家")
        city = blind("城市级", "France", "Lyon")
        self.assertEqual(blind_verdict(city, answer), "城市级")
        self.assertEqual(blind_verdict(city, dict(country="法国", city="")), "待复核")
        for record in [blind("待定"), blind("仅国家", "英国"), blind("城市级", "法国"),
                       blind("城市级", "法国", "巴黎")]:
            self.assertEqual(blind_verdict(record, answer), "待复核")

    def test_scoring_only_after_completion(self):
        truth = self.output.with_name("答案.csv")
        truth.write_text("image_name,country,city,可定位性\n" + "".join(
            f"{name},法国,里昂,不可定位\n" for name in "hgfedcba"), "utf-8")
        rows = [prediction("a"), prediction("b"), prediction("c", "法国"), prediction("d", "法国"),
                prediction("e"), prediction("f", "法国", "里昂"), prediction("g", "法国", "巴黎"),
                prediction("h", reasoning="技术失败 · 超时")]

        def score():
            save_results(rows, self.output)
            return evaluate(self.output, truth)

        before = score()
        self.assertIn("城市拒答 5 张　合理 5", before)
        rows[0].update(blind("不可定位"))
        rows[1].update(blind("仅国家", "法国"))
        rows[2].update(blind("城市级", "France", "Lyon"))
        rows[3].update(blind("城市级", "法国", "巴黎"))
        partial = score()
        self.assertNotIn("合理拒答比例", partial)
        rows[4].update(blind("待定"))
        after = score()
        self.assertIn("国家拒答 2 张　合理 1　过度 1　合理拒答比例 50.00% (1/2)", after)
        self.assertIn("城市拒答 3 张　合理 2　过度 1　合理拒答比例 66.67% (2/3)", after)
        for report in (partial, after):
            self.assertEqual(report.splitlines()[1:7], before.splitlines()[1:7])

    def test_old_workbooks_and_separate_fields(self):
        row = dict(prediction("a"), review_country="英国", review_city="伦敦",
                   retry_status="成功", retry_country="日本", retry_city="东京")
        for width in (47, 49):
            book = Workbook()
            book.active.title = "标准结果"
            for sheet, keys in [(book.active, STANDARD), (book.create_sheet("完整记录"), DETAILS[:width])]:
                sheet.append(keys)
                sheet.append([row.get(k) for k in keys])
            book.save(self.output)
            book.close()
            old, = restore(self.output)
            record = blind("城市级", "法国", "里昂")
            save_results([dict(old, **record)], self.output)
            restored, = restore(self.output)
            for key, value in {**row, **record}.items():
                self.assertEqual(restored[key], value, key)
