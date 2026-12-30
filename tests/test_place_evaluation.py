"""使用合成数据和固定地名判断，验证评估、校准及错例的一致性。"""

import json
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import calibrate
from workbench.evaluation.calibration import example, fit, place_key
from workbench.evaluation.error_report import markdown_report
from evaluate import evaluate_report
from workbench.evaluation.place_text import location, match_location, simplified
from tests.test_calibration import answers, row
from tests.test_error_cases import fusion, prediction, table, truth


PAIR = ("缅甸", "阿马拉布拉", "缅甸", "阿玛拉布拉")
SAME = dict(country="相同", city="相同", reason="同一城市的两种中文音译。")


def result(decisions, failed=0):
    return dict(config=dict(model="示例 C", backend="api", effort="medium"),
                decisions=decisions, usage=dict(input_tokens=21, output_tokens=8, requested=len(decisions),
                                                cached=0, failed=failed))


class PlaceEvaluationTest(unittest.TestCase):
    def test_local_conversion_is_symmetric_and_preserves_display(self):
        cases = [
            ("中國", "香港特別行政區", "中国", "香港"), ("日本", "橫濱", "日本", "横滨"),
            ("中国", "台北", "中國", "臺北市"), ("日本", "東京都", "日本", "东京"),
            ("中国", "金华市", "中国", "金华"),
        ]
        for left, city, right, target in cases:
            with self.subTest(city=city):
                pred, ref = prediction("a", city, left), truth("a", target, right)
                self.assertEqual(place_key(pred), place_key(ref))
                report = evaluate_report(table([pred]), table([ref]))
                self.assertEqual(report.pending_pairs, [])
                self.assertEqual(report.metrics["城市准确率"], "100.00% (1/1)")
                self.assertEqual(report.matches[0]["预测"], left + "/" + city)
                self.assertTrue(report.matches[0]["匹配理由"])
        self.assertEqual(location({"country": "無法判斷", "city": "不確定"}), ("", ""))
        self.assertNotEqual(simplified("北京\0上海"), "北京")

    def test_skip_ineligible_unknown_and_different_entities(self):
        for country, city, expected, target in [
            ("日本", "伦敦", "英国", "伦敦"), ("加拿大", "伦敦", "英国", "London"),
            ("印度尼西亚", "巴淡島", "印尼", "Batam"), ("泰国", "清莱府", "泰国", "Chiang Rai"),
            ("缅甸", "Amarapura Township", "缅甸", "阿玛拉布拉"),
            ("中国", "金华市", "中国", "金华县"), ("中国", "未知", "中国", "金华"),
            ("未知", "未知", "中国", "广州"), ("中国", "深圳", "", ""),
            ("中国", "甲" * 101, "中国", "乙"), ("中国", "甲\n乙", "中国", "丙"),
        ]:
            with self.subTest(country=country, city=city):
                matched = match_location(prediction("a", city, country), truth("a", target, expected),
                                         smart=result({(country, city, expected, target): SAME}))
                self.assertIsNone(matched.pair)
                self.assertFalse(matched.city_ok)
        for country, city, target in [("中国", "景德鎮市", "Jingdezhen"), ("中国", "青岛", "Qingdao"),
                                      ("越南", "奠边府", "Dien Bien Phu")]:
            self.assertIsNotNone(match_location(prediction("a", city, country), truth("a", target, country)).pair)

    def test_no_new_label_or_image_data_and_no_api_in_normal_scoring(self):
        first = prediction("a", PAIR[1], PAIR[0], city_aliases='["阿玛拉布拉"]', city_original="私有原名")
        rows = [first, dict(first, image_name="b"), dict(first, image_name="c", reasoning="技术失败 · 超时")]
        refs = [truth(key, PAIR[3], PAIR[2], scene_type="街景", comment="私有备注") for key in "abcd"]
        source, answer = table(rows), table(refs)
        with patch("workbench.evaluation.smart_match.resolve", side_effect=AssertionError("禁止隐式匹配")):
            original = evaluate_report(source, answer)
            pair = PAIR + ("", "私有原名", (), ("阿玛拉布拉",))
            smart = result({pair: SAME})
            report = evaluate_report(source, answer, smart=smart)
            self.assertEqual(evaluate_report(source, answer).metrics, original.metrics)
        self.assertEqual(original.pending_pairs, [pair])
        self.assertEqual(original.metrics["城市准确率"], "0.00% (0/4)")
        self.assertEqual(original.matches[0]["城市匹配"], "别名匹配")
        self.assertEqual(report.metrics["城市准确率"], "50.00% (2/4)")
        self.assertEqual(report.metrics["国家准确率"], "50.00% (2/4)")
        self.assertEqual(report.metrics["完整定位率"], "50.00% (2/4)")
        self.assertEqual(report.metrics["完整定位精确率"], "100.00% (2/2)")
        self.assertEqual(report.scenes[0]["城市准确率"], "50.00% (2/4)")
        self.assertEqual(report.matches[0]["城市匹配"], "智能匹配")
        self.assertEqual(report.matches[0]["匹配理由"], SAME["reason"])
        self.assertIn(SAME["reason"], report.text)
        self.assertIn("输入 21 Token", report.text)
        self.assertEqual(report.wrong_ranked, [])
        self.assertEqual([c.kind for c in report.errors.cases], ["技术失败", "缺失预测"])

    def test_country_only_and_no_city_recovery(self):
        p = prediction("a", "未知", "泰王国")
        ref = truth("a")
        pair = ("泰王国", "", "泰国", "")
        self.assertEqual(match_location(p, ref).pair, pair)
        smart = result({pair: dict(country="相同", city="不确定", reason="国家全称与简称。")})
        self.assertEqual(example(p, ref, smart=smart), ("仅国家", True))
        report = evaluate_report(table([p]), table([ref]), smart=smart)
        self.assertEqual(report.metrics["国家准确率"], "100.00% (1/1)")
        self.assertEqual(report.errors.counts["城市拒答"], 1)
        self.assertEqual(report.matches[0]["城市匹配"], "拒答")
        self.assertIn("国家全称与简称", markdown_report(report))
        self.assertIsNone(match_location(prediction("b"), truth("b", "")).pair)

    def test_negative_uncertain_inconsistent_and_failed_keep_local_results(self):
        p, ref = prediction("a", PAIR[1], PAIR[0]), truth("a", PAIR[3], PAIR[2])
        for decision in [dict(SAME, city="不确定", reason="同名地点较多。"),
                         dict(SAME, city="不同", reason="两地不同。"), dict(SAME, country="不同"), None]:
            smart = result({PAIR: decision}) if decision else result({}, failed=1)
            report = evaluate_report(table([p]), table([ref]), smart=smart)
            self.assertEqual(report.metrics["国家准确率"], "100.00% (1/1)")
            self.assertEqual(report.metrics["城市准确率"], "0.00% (0/1)")
            self.assertEqual(report.errors.counts["城市错误"], 1)
            self.assertIn(report.matches[0]["匹配理由"], markdown_report(report))

    def test_fusion_and_calibration_share_the_same_primary_scores(self):
        a = prediction("A", PAIR[1], PAIR[0])
        b = prediction("B", PAIR[3], PAIR[2])
        record = fusion("a", a, b, city=PAIR[1], country=PAIR[0], score=.8)
        source, answer = table([record]), table([truth("a", PAIR[3], PAIR[2])])
        self.assertEqual(evaluate_report(source, answer).pending_pairs, [PAIR])
        smart = result({PAIR: SAME})
        report = evaluate_report(source, answer, smart=smart)
        self.assertTrue(all(r["城市准确率"] == "100.00% (1/1)" for r in report.fusion))
        self.assertIn("两路命中", [r["原作答"] for r in report.errors.fusion])
        self.assertAlmostEqual(report.calibration[0]["brier"], .04)
        self.assertFalse(report.errors.cases)
        rows = [row(i) for i in range(10)]
        refs = answers(rows)
        rows[0].update(country=PAIR[0], city=PAIR[1])
        refs["0.jpg"].update(country=PAIR[2], city=PAIR[3])
        self.assertEqual(fit(rows, refs)["groups"]["城市级"]["hits"], 5)
        self.assertEqual(fit(rows, refs, smart=smart)["groups"]["城市级"]["hits"], 6)

    def test_enhancement_kept_out_of_primary(self):
        p = prediction("a", "未知", "缅甸", retry_status="成功", retry_country=PAIR[0], retry_city=PAIR[1])
        source, answer = table([p]), table([truth("a", PAIR[3], PAIR[2])])
        self.assertEqual(evaluate_report(source, answer).pending_pairs, [PAIR])
        report = evaluate_report(source, answer, smart=result({PAIR: SAME}))
        self.assertEqual(report.metrics["城市准确率"], "0.00% (0/1)")
        self.assertIn("错转对 1", report.text)
        self.assertEqual(report.matches[-1]["方案"], "增强")

    def test_evaluation_and_fit_require_explicit_smart_match(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source, label = root / "pred.csv", root / "truth.csv"
        source.write_bytes(table([prediction("a", PAIR[1], PAIR[0])]).getvalue())
        label.write_bytes(table([truth("a", PAIR[3], PAIR[2])]).getvalue())
        mock = self.enterContext(patch("workbench.evaluation.smart_match.resolve", return_value=({PAIR: SAME}, result({PAIR: SAME})["usage"])))
        args = ["evaluate.py", "--predictions", str(source), "--ground_truth", str(label), "--gpt-backend", "codex"]
        script = str(Path(__file__).resolve().parents[1] / args[0])
        for option in (["--local-only"], [], ["--smart-match"]):
            mock.reset_mock()
            with patch.object(sys, "argv", args + option), redirect_stdout(StringIO()) as log:
                runpy.run_path(script, run_name="__main__")
                self.assertEqual(mock.call_count, int(option == ["--smart-match"]))
                self.assertEqual(SAME["reason"] in log.getvalue(), option == ["--smart-match"])
        self.assertEqual(mock.call_args.args[0], [PAIR])
        self.assertEqual(mock.call_args.args[1]["backend"], "codex")
        rows = [row(i) for i in range(10)]
        refs = answers(rows)
        rows[0].update(country=PAIR[0], city=PAIR[1])
        refs["0.jpg"].update(country=PAIR[2], city=PAIR[3])
        label.write_bytes(table([dict(r, image_name=k) for k, r in refs.items()]).getvalue())
        output = root / "profile.json"
        args = ["calibrate.py", "fit", "--predictions", str(source), "--ground_truth", str(label),
                "--gpt-backend", "api", "--output", str(output)]
        with patch("calibrate.restore", return_value=rows), patch.object(sys, "argv", args), redirect_stdout(StringIO()):
            calibrate.main()
        self.assertEqual(mock.call_count, 1)
        self.assertEqual(json.loads(output.read_text())["groups"]["城市级"]["hits"], 5)
        output.unlink()
        with patch("calibrate.restore", return_value=rows), patch.object(sys, "argv", args + ["--smart-match"]), redirect_stdout(StringIO()):
            calibrate.main()
        self.assertEqual(mock.call_count, 2)
        self.assertEqual(mock.call_args.args[0], [PAIR])
        self.assertEqual(mock.call_args.args[1]["backend"], "api")
        self.assertEqual(json.loads(output.read_text())["groups"]["城市级"]["hits"], 6)
