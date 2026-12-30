"""错误报告只读已有表格。模型结果全部为内存样例，命令行文件仅写入临时目录。"""

import json
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from workbench.evaluation.error_report import HYPOTHESIS_NOTE, case_context, markdown_report
from evaluate import evaluate_report
from tests.test_error_cases import fusion, prediction, table, truth


class ErrorReportTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("离线测试禁止网络")))
        # 即使已安装并配置分析模型，读取评估和导出报告都不需要加载它。
        self.enterContext(patch.dict(sys.modules, {"workbench.evaluation.error_analyst": None}))

    def test_basic_five_columns_escapes_external_text(self):
        name = "门牌|[图].jpg"
        row = prediction(name, "清迈", reason="第一行\n## 伪标题\n![外链](x) <img src=x>\n`标记`")
        report = evaluate_report(table([row]), table([truth(name)]))
        text = markdown_report(report)
        self.assertIn("# 错误案例分析报告", text)
        self.assertIn("首轮未命中与异常 1 张", text)
        self.assertIn(r"门牌\|\[图\].jpg", text)
        self.assertIn("泰国/清迈", text)
        self.assertIn("泰国/曼谷", text)
        self.assertIn("70.0%", text)
        self.assertIn("&lt;img src=x&gt;", text)
        self.assertIn(r"\`标记\`", text)
        for unwanted in ("\n## 伪标题", "![外链]", "<img", "## 深度分析", "## 融合前后对照", "## 分场景统计"):
            self.assertNotIn(unwanted, text)

    def test_no_errors_still_reports_metrics(self):
        report = evaluate_report(table([prediction("a")]), table([truth("a")]))
        text = markdown_report(report)
        self.assertIn("首轮未命中与异常 0 张", text)
        self.assertIn("100.00% (1/1)", text)
        self.assertNotIn("## 典型案例", text)
        self.assertNotIn("## 全部未命中与异常", text)

    def test_fusion_summary_compares_the_same_images_and_handles_missing_groups(self):
        ok, bad, unknown = prediction("A"), prediction("B", "清迈"), prediction("X", "未知")
        rows = [fusion("纠正", bad, ok), fusion("补答", unknown, ok),
                fusion("拒答", ok, ok, city="未知"), fusion("改错", ok, ok, city="清迈"),
                fusion("降级", bad, ok, decision="降级至 B")]
        report = evaluate_report(table(rows), table([truth(r["image_name"]) for r in rows]))
        text = markdown_report(report)
        self.assertIn("定位 A 命中 2 张，融合命中 2 张。1 张由错答改对，1 张由拒答改为答对", text)
        self.assertIn("定位 B 命中 4 张，融合命中 2 张。1 张由答对改错，1 张由答对改为拒答", text)

    def test_failures_and_missing_predictions_have_no_model_context(self):
        report = evaluate_report(table([prediction("故障", "未知", "未知", reason="技术失败 · 图片损坏")]),
                                 table([truth("漏行"), truth("故障")]))
        self.assertEqual(report.errors.examples, [])
        for case in report.errors.cases:
            self.assertFalse(case.analyzable)
            with self.assertRaises(ValueError):
                case_context(case)
        with patch("workbench.evaluation.error_report.case_context", side_effect=AssertionError("不可分析")):
            text = markdown_report(report)
        self.assertIn("漏行 | 缺失预测", text)
        self.assertIn("故障 | 技术失败", text)
        self.assertNotIn("## 典型案例", text)

    def test_context_whitelists_answer_evidence_and_candidates(self):
        private = "不应发送"
        box = [12, 30, 121, 92]
        evidence = json.dumps([dict(id=1, description="路牌", bbox=box, note=private)])
        a = prediction(private, "清迈", evidence_details=evidence, review_comment=private, model=private)
        b = prediction(private, "未知", retry_reasoning=private)
        row = fusion(private, a, b, city="清迈", evidence_details=evidence, image_sha256=private,
                     blind_country=private, review_status=private, retry_reasoning=private,
                     evidence_review=json.dumps({"1": private}))
        audit = dict(decision="采纳 A", judge=private, calls=[dict(model=private)],
                     reviews=[dict(ref="E1", source="A", id=1, reason="路牌可见", extra=private)],
                     observations=dict(scene=private, observations=[dict(ref="E1", observation="指示牌", note=private)]))
        row["fusion_audit"] = json.dumps(audit)
        answer = truth(private, scene_type=private, comment=private, **{"SHA-256": private})
        report = evaluate_report(table([row]), table([answer]))
        case, = report.errors.cases
        data = case_context(case)
        self.assertNotIn(private, json.dumps(data, ensure_ascii=False))
        self.assertEqual(data["answer"], {"country": "泰国", "city": "曼谷"})
        self.assertEqual(data["final"]["evidence"], [dict(id=1, description="路牌", bbox=box)])
        self.assertEqual(data["A"]["city"], "清迈")
        self.assertEqual(data["B"]["city"], "未知")
        self.assertEqual(data["review"]["reviews"][0]["reason"], "路牌可见")
        self.assertEqual(data["review"]["observations"][0]["observation"], "指示牌")
        text = markdown_report(report)
        for item in ("融合前后对照", "分场景统计", "定位 A", "定位 B", "采纳 A", "路牌"):
            self.assertIn(item, text)

    def test_deep_report_preserves_scores_and_escapes_untrusted_results(self):
        rows = [prediction(f"{i}.jpg", "清迈", score=.9 - i / 10) for i in range(6)]
        report = evaluate_report(table(rows), table([truth(row["image_name"]) for row in rows]))
        original = report.text
        basic = markdown_report(report)
        self.assertNotIn("### 5.jpg", basic)
        result = dict(category="推理错误", reason="<b>推测</b>", evidence="![注入](x)",
                      uncertainty="仍待验证", suggestion="查路牌\n## 伪标题")
        deep = markdown_report(report, mode="全部错误深度分析", model="离线模型",
                               results={"5.jpg": result}, failures={"1.jpg": "未完成|[链接](x)"},
                               usage="输入 12 Token，输出 3 Token")
        self.assertEqual(report.text, original)
        self.assertEqual(markdown_report(report), basic)
        for item in ("### 5.jpg", "已分析 1 张", HYPOTHESIS_NOTE, "输入 12 Token，输出 3 Token",
                     "推理错误", "仍待验证", "查路牌", "未完成原因", "&lt;b&gt;推测&lt;/b&gt;"):
            self.assertIn(item, deep)
        for unsafe in ("<b>", "![注入]", "[链接](x)", "\n## 伪标题"):
            self.assertNotIn(unsafe, deep)

    def test_seven_sections_no_scene_or_evaluable_labels(self):
        source = table([prediction("甲"), prediction("乙", "未知", "未知", .1)])
        report = evaluate_report(source, table([truth("甲", "", ""), truth("乙", "", "")]))
        text = markdown_report(report)
        titles = ["整体表现概览", "错误类型及数量分布", "不同场景的表现", "典型错误案例与原因分析",
                  "多模型融合带来的改善与损失", "改进建议", "完整错误记录附录"]
        self.assertEqual([s for s in text.splitlines() if s.startswith("## ")],
                         [f"## {i}　{title}" for i, title in enumerate(titles, 1)])
        for message in ("缺少可用地点标注", "无可统计样本", "未提供场景标注", "无可比记录",
                        "合理拒答比例未测", "没有未命中或异常记录"):
            self.assertIn(message, text)
        self.assertNotIn("未发现未命中", text)
        self.assertNotIn("N/A", text)
        self.assertNotIn("运行记录", text)

    def test_six_types_partial_labels_and_scene_counts_agree_with_appendix(self):
        rows = [prediction("甲", "未知", "日本"), prediction("乙", "京都"),
                prediction("丙", "未知"), prediction("丁", "未知", "未知", .1),
                prediction("戊", "未知", "未知", 0, "技术失败 · 解码失败"), prediction("对"),
                prediction("仅国家标注", "清迈"), prediction("多余")]
        labels = [truth(name, scene_type="室内") for name in "甲乙丙丁戊己"]
        labels += [truth("对", 分组="反诈专项", 来源场景="室内"), truth("仅国家标注", "")]
        report = evaluate_report(table(rows), table(labels))
        text = markdown_report(report)
        self.assertIn("答案表共 8 张，首轮未命中与异常 6 张", text)
        self.assertIn("只有国家标注 1 张", text)
        self.assertIn("仅报国家的作答中有 1 张国家错误", text)
        self.assertIn("| 室内 | 6 | 33.33% (2/6) | 0.00% (0/6) | 6 |", text)
        self.assertIn("| 反诈专项 | 1 | 100.00% (1/1) | 100.00% (1/1) | 0 |", text)
        self.assertIn("| 未分组 | 1 | 100.00% (1/1) | 无可统计样本 | 0 |", text)
        appendix = text.split("## 7　")[1]
        self.assertEqual(sum(line.startswith("| ") for line in appendix.splitlines()), 8)
        for kind in report.errors.counts:
            self.assertIn(f"| {kind} | 1 | 16.7% |", text)
            self.assertEqual(appendix.count(f"| {kind} |"), 1)
        for message in ("技术失败 · 解码失败", "70.0%（仅国家）", "10.0%（完全拒答）", "70.0%（城市）"):
            self.assertIn(message, appendix)
        self.assertNotIn("多余", appendix)

    def test_reuses_complete_and_incomplete_blind_verdicts(self):
        rows = [prediction("甲", "未知", "未知", .1, blind_level="不可定位"),
                prediction("乙", "未知", blind_level="", blind_country="泰国", blind_city="曼谷")]
        labels = table([truth("甲"), truth("乙")])
        partial = markdown_report(evaluate_report(table(rows), labels))
        self.assertIn("已提交 1/2 张", partial)
        self.assertIn("合理拒答比例未测", partial)
        rows[1]["blind_level"] = "城市级"
        complete = markdown_report(evaluate_report(table(rows), labels))
        self.assertIn("合理拒答比例 100.00% (1/1)", complete)
        self.assertIn("合理拒答比例 50.00% (1/2)", complete)
        self.assertNotIn("合理拒答比例未测", complete)

    def test_fusion_transitions_and_run_metadata_ignore_extra_rows(self):
        ok, bad = prediction("A", reused=True), prediction("B", "清迈")
        rows = [fusion("甲", bad, ok), fusion("乙", ok, ok, city="未知"),
                fusion("丙", ok, bad, decision="降级至 A"), fusion("多余", bad, ok)]
        for row in rows:
            row.update(model="额外配置" if row["image_name"] == "多余" else "测试组合",
                       prompt_version="vtest", timestamp="2026-12-29T08:00:00")
        report = evaluate_report(table(rows), table([truth(name) for name in "甲乙丙"]))
        text = markdown_report(report)
        for message in ("记录日期 2026-12-29", "模型 测试组合", "定位提示词 vtest", "复用独立预测 A 2 张",
                        "可比较 2 张，另有 1 张未参与", "| 定位 A → 融合 | 1 | 0 | 0 | 1 | 0 |",
                        "| 定位 B → 融合 | 0 | 0 | 0 | 1 | -1 |", "两路都命中的 1 张中"):
            self.assertIn(message, text)
        self.assertNotIn("额外配置", text)
        self.assertNotIn("复用独立预测", report.text)

    def test_smart_name_change_is_traceable_even_with_no_mistakes(self):
        from tests.test_place_evaluation import PAIR, SAME, result
        rows = [prediction("甲", PAIR[1], PAIR[0])]
        labels = [truth("甲", PAIR[3], PAIR[2])]
        report = evaluate_report(table(rows), table(labels), smart=result({PAIR: SAME}))
        text = markdown_report(report)
        self.assertIn("首轮有 1 张通过智能核对", text)
        self.assertIn(SAME["reason"], text)
        self.assertIn("无错例可展示", text)
        self.assertNotIn("| 甲 | 城市错误 |", text)

    def test_cli_report_is_optional_and_does_not_overwrite(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source, answer, output = root / "预测.csv", root / "答案.csv", root / "错误分析.md"
        source.write_bytes(table([prediction("图片", "清迈")]).getvalue())
        answer.write_bytes(table([truth("图片")]).getvalue())
        script = Path(__file__).resolve().parents[1] / "evaluate.py"

        def run(*args):
            values = [str(script), "--local-only", "--predictions", str(source), "--ground_truth", str(answer), *map(str, args)]
            with patch.object(sys, "argv", values), redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()):
                runpy.run_path(str(script), run_name="__main__")
                return stdout.getvalue()

        expected = evaluate_report(source, answer)
        original = run()
        self.assertEqual(original, expected.text + "\n")
        self.assertFalse(output.exists())
        self.assertEqual(run("--error_report", output), original)
        self.assertEqual(output.read_text("utf-8"), markdown_report(expected))
        output.write_text("已有记录", "utf-8")
        for path in (output, root / "无效.txt"):
            with self.assertRaises(SystemExit) as failure:
                run("--error_report", path)
            self.assertEqual(failure.exception.code, 2)
        self.assertEqual(output.read_text("utf-8"), "已有记录")
        self.assertFalse((root / "无效.txt").exists())
