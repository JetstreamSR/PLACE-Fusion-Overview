"""合成首轮数据，手算校准指标。只使用内存文件。"""

import json
import math
import unittest
from io import BytesIO

from openpyxl import Workbook

from workbench.evaluation.calibration import FIT_STATUS, cross_fit, place_key
from evaluate import calibration_report, evaluate_report, read_prediction_rows
from predict import restore, workbook_bytes


def prediction(name, score, country="法国", city="里昂", **extra):
    return dict(image_name=name, confidence=score, country=country, city=city, reasoning="示例", **extra)


def workbook(rows):
    book = Workbook()
    book.active.title = "标准结果"
    columns = ["image_name", "country", "city", "confidence", "reasoning"]
    for sheet, keys in [(book.active, columns), (book.create_sheet("完整记录"), list(rows[0]))]:
        sheet.append(keys)
        for row in rows:
            sheet.append([row.get(key) for key in keys])
    file = BytesIO()
    file.name = "predictions.xlsx"
    book.save(file)
    book.close()
    return file


def answers(text):
    file = BytesIO(("image_name,country,city\n" + text).encode())
    file.name = "answers.csv"
    return file


def calibrated(name, score):
    meta = dict(status="已校准", offset=-math.log(2), id="a" * 32,
                places=[place_key(dict(country="泰国", city="曼谷"))])
    return prediction(name, score / (2 - score), raw_confidence=score, calibration=json.dumps(meta))


class CalibrationReportTest(unittest.TestCase):
    def test_cross_workbook_pools_both_folds_and_checks_mixed_or_missing_rows(self):
        rows = [prediction(str(i), .8, city=f"城市{i}", model="offline", prompt_version="test",
                           image_sha256=f"{i:064x}") for i in range(21)]
        truth = {str(i): dict(country="法国", city=f"城市{i}" if i < 7 or 10 <= i < 14 else f"其他{i}")
                 for i in range(21)}
        truth["15"]["city"] = truth["5"]["city"]
        result = cross_fit(rows, truth)
        book = BytesIO(workbook_bytes(result))
        book.name = "cross.xlsx"
        labels = answers("".join(f"{name},法国,{a['city']}\n" for name, a in truth.items()))
        report = evaluate_report(book, labels)
        self.assertIn("交叉校准", report.text)
        self.assertIn("(11/21)", report.metrics["城市准确率"])
        self.assertEqual([(r["n"], r["excluded"]) for r in report.calibration], [(19, 2), (19, 2)])
        self.assertAlmostEqual(report.calibration[-1]["mean_confidence"], (9 * 4/11 + 10 * .7) / 19)
        self.assertEqual(len(restore(book)), 21)
        self.assertEqual(len(read_prediction_rows(book)), 21)
        self.assertEqual(len(restore(BytesIO(workbook_bytes(result[::-1])))), 21)
        other = cross_fit(rows, {**truth, "10": truth["16"]})
        wrong = dict(result[1], calibration=json.dumps(dict(json.loads(result[1]["calibration"]), fold=2)))
        for broken in (result[:-1], [*result[:1], wrong, *result[2:]], [*result[:10], *other[10:]],
                       [*result[:5], rows[5], *result[6:]]):
            with self.assertRaises(ValueError):
                restore(BytesIO(workbook_bytes(broken)))
            with self.assertRaises(ValueError):
                calibration_report(broken, truth)
            with self.assertRaises(ValueError):
                read_prediction_rows(workbook(broken))

    def test_combined_report_counts_all_locations_but_scores_only_unseen_images(self):
        meta = json.loads(calibrated("x", .8)["calibration"])
        meta.update(status=FIT_STATUS, offset=None)
        old = prediction("fit", .8, city="未知", raw_confidence=.8, calibration=json.dumps(meta))
        new = calibrated("new", .75)
        report = evaluate_report(workbook([old, new]), answers("fit,法国,巴黎\nnew,法国,里昂\n"))
        self.assertEqual(report.metrics["城市准确率"], "50.00% (1/2)")
        self.assertEqual([(s["level"], s["source"], s["n"]) for s in report.calibration],
                         [("城市级", "原始", 1), ("城市级", "校准后", 1)])
        self.assertIn("拟合组 1 张", report.text)
        self.assertIn("验证组 1 张", report.text)

    def test_ece_uses_sample_weights_and_includes_both_endpoints(self):
        rows = [prediction(str(i), i / 5) for i in range(6)]
        truth = {str(i): dict(country="法国", city="里昂" if i in (1, 3, 4) else "巴黎") for i in range(6)}
        result, = calibration_report(rows, truth)
        self.assertEqual((result["level"], result["source"], result["n"]), ("城市级", "原始", 6))
        self.assertEqual([(b["index"], b["n"]) for b in result["bins"]], list(enumerate([1, 1, 1, 1, 2])))
        self.assertAlmostEqual(result["bins"][-1]["mean_confidence"], .9)
        self.assertAlmostEqual(result["bins"][-1]["accuracy"], .5)
        self.assertAlmostEqual(result["ece"], .4)
        self.assertAlmostEqual(result["brier"], 2 / 6)

    def test_country_only_does_not_mix_with_city_or_count_abstentions(self):
        rows = [
            prediction("a", .9, "法国", "未知"),
            prediction("b", .7, "英国", "未知"),
            prediction("c", .8, "英国", "里昂", review_country="法国", retry_country="法国"),
            prediction("d", .5, "未知", "未知"),
            dict(prediction("e", .5), reasoning="技术失败 · 超时"),
            prediction("f", .5, fusion_audit=json.dumps(dict(decision="降级至 A"))),
            prediction("g", .5),
            prediction("h", .5, city="未知"),
            prediction("i", .5),
        ]
        truth = {name: dict(country="France", city="Lyon") for name in "bcdef"}
        truth.update(a=dict(country="法国", city=""), g=dict(country="法国"), h=dict(city="里昂"))
        levels = {r["level"]: r for r in calibration_report(rows, truth)}
        self.assertEqual(levels["仅国家"]["n"], 2)
        self.assertEqual(levels["仅国家"]["accuracy"], .5)
        self.assertEqual(levels["城市级"]["n"], 1)
        self.assertEqual(levels["城市级"]["accuracy"], 0.)

    def test_pair_by_name_and_exclude_overlapping_truth_place_only_in_diagnostic(self):
        rows = [calibrated("x", .8), calibrated("y", .75)]
        report = evaluate_report(workbook(rows), answers("y,Thailand,Bangkok\nx,France,Lyon\n"))
        before, after = report.calibration
        self.assertEqual([(r["source"], r["n"], r["excluded"]) for r in (before, after)],
                         [("原始", 1, 1), ("校准后", 1, 1)])
        self.assertAlmostEqual(before["brier"], .2 ** 2)
        self.assertAlmostEqual(after["brier"], 1 / 9)
        self.assertEqual(report.metrics["城市准确率"], "50.00% (1/2)")
        self.assertIn("剔除与校准集同城的 1 张", report.text)
        self.assertIn("Brier 0.1111", report.text)

    def test_no_valid_independent_sample_is_not_a_perfect_score(self):
        report = evaluate_report(workbook([calibrated("x", .8)]), answers("x,泰国,曼谷\n"))
        self.assertEqual(len(report.calibration), 2)
        for item in report.calibration:
            self.assertEqual((item["n"], item["excluded"], item["bins"]), (0, 1, []))
            self.assertIsNone(item["brier"])
            self.assertIsNone(item["ece"])
        self.assertIn("N/A", report.text)

    def test_group_without_a_fitted_offset_reports_only_raw_score(self):
        city = calibrated("a", .8)
        skipped = dict(json.loads(city["calibration"]), status="全部答对", offset=None)
        country = prediction("b", .6, city="未知", raw_confidence=.6, calibration=json.dumps(skipped))
        report = evaluate_report(workbook([city, country]), answers("a,法国,里昂\nb,法国,巴黎\n"))
        self.assertEqual([(item["level"], item["source"]) for item in report.calibration],
                         [("城市级", "原始"), ("城市级", "校准后"), ("仅国家", "原始")])
        self.assertAlmostEqual(report.calibration[-1]["ece"], .4)

    def test_invalid_original_score_cannot_enter_comparison(self):
        row = dict(calibrated("x", .7), raw_confidence="NaN")
        with self.assertRaises(ValueError):
            evaluate_report(workbook([row]), answers("x,法国,里昂\n"))

    def test_inconsistent_calibration_profiles_are_not_aggregated(self):
        first, second = calibrated("x", .7), calibrated("y", .8)
        second["calibration"] = json.dumps(dict(json.loads(second["calibration"]), id="b" * 32))
        with self.assertRaisesRegex(ValueError, "混用"):
            evaluate_report(workbook([first, second]), answers("x,法国,里昂\ny,法国,巴黎\n"))
