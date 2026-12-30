"""用内存 CSV 核对界面展示数据和原始文本报告。"""

import unittest
from io import BytesIO

from evaluate import evaluate, evaluate_report


def csv_file(text):
    source = BytesIO(text.encode("utf-8"))
    source.name = "test.csv"
    return source


class ReportDataTest(unittest.TestCase):
    def test_same_scores_and_original_text(self):
        predictions = csv_file(
            "image_name,country,city,confidence,reasoning\n"
            "a.jpg,Thailand,Bangkok,0.9,示例\n"
            "b.jpg,泰国,清迈,0.6,示例\n"
            "c.jpg,未知,未知,0,技术失败 · 示例\n"
            "extra.jpg,法国,巴黎,0.7,示例\n"
        )
        answers = csv_file(
            "image_name,country,city,scene_type\n"
            "a.jpg,泰国,曼谷,照片\n"
            "b.jpg,泰国,曼谷,照片\n"
            "c.jpg,越南,,监控截图\n"
            "d.jpg,德国,柏林,\n"
        )
        report = evaluate_report(predictions, answers)
        self.assertEqual(list(report.metrics.items()), [
            ("国家准确率", "50.00% (2/4)"), ("城市准确率", "33.33% (1/3)"),
            ("完整定位率", "50.00% (2/4)"), ("完整定位精确率", "50.00% (1/2)"),
            ("正确时平均置信度", "0.900 (n=1)"), ("错误时平均置信度", "0.600 (n=1)"),
        ])
        self.assertEqual(report.scenes, [
            {"场景": "照片", "图片数": 2, "国家准确率": "100.00% (2/2)", "城市准确率": "50.00% (1/2)"},
            {"场景": "监控截图", "图片数": 1, "国家准确率": "0.00% (0/1)", "城市准确率": "N/A (0/0)"},
            {"场景": "未分组", "图片数": 1, "国家准确率": "0.00% (0/1)", "城市准确率": "0.00% (0/1)"},
        ])
        self.assertEqual(report.cases, [
            {"图片": "b.jpg", "原因": "城市未命中", "首轮": "泰国/清迈", "参考": "泰国/曼谷"},
            {"图片": "c.jpg", "原因": "技术失败 · 示例", "首轮": "未知/未知", "参考": "越南/无标注"},
            {"图片": "d.jpg", "原因": "缺失预测", "首轮": "未知/未知", "参考": "德国/柏林"},
        ])
        expected = """首轮定位 · 样本 4，缺失预测 1，技术失败 1
Country Accuracy          50.00% (2/4)
City Accuracy             33.33% (1/3)
Localizability Rate       50.00% (2/4)
Localization Precision    50.00% (1/2)
Avg Confidence (Correct)  0.900 (n=1)
Avg Confidence (Wrong)    0.600 (n=1)
已忽略额外预测 extra.jpg

分场景评估 · 首轮
照片 · 2 张　国家 100.00% (2/2)　城市 50.00% (1/2)
监控截图 · 1 张　国家 0.00% (0/1)　城市 N/A (0/0)
未分组 · 1 张　国家 0.00% (0/1)　城市 0.00% (0/1)

首轮未命中与异常
b.jpg · 城市未命中 · 预测 泰国/清迈 · 参考 泰国/曼谷
c.jpg · 技术失败 · 示例 · 预测 未知/未知 · 参考 越南/无标注
d.jpg · 缺失预测 · 预测 未知/未知 · 参考 德国/柏林"""
        self.assertEqual(report.text, expected)
        self.assertEqual(evaluate(predictions, answers), expected)

    def test_no_scene_or_complete_labels(self):
        predictions = csv_file("image_name,country,city,confidence,reasoning\na.jpg,泰国,未知,0.4,示例")
        answers = csv_file("image_name,country,city\na.jpg,泰国,")
        report = evaluate_report(predictions, answers)
        self.assertEqual(report.cases, [])
        self.assertEqual(report.scenes, [])
        self.assertEqual(report.metrics["城市准确率"], "N/A (0/0)")
        self.assertEqual(report.metrics["完整定位精确率"], "N/A (0/0)")
        self.assertEqual(report.metrics["错误时平均置信度"], "N/A (n=0)")
        self.assertNotIn("分场景评估", report.text)
        self.assertNotIn("首轮未命中与异常", report.text)
