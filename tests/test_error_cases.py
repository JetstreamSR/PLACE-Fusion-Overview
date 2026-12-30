"""用内存中的首轮结果复核错误分组、典型样本和融合变化。"""

import csv
import json
import unittest
from io import BytesIO, StringIO

from evaluate import evaluate_report


def table(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
    data = BytesIO(out.getvalue().encode())
    data.name = "case.csv"
    return data


def prediction(name, city="曼谷", country="泰国", score=.7, reason="商店门牌", **extra):
    return dict(image_name=name, country=country, city=city, confidence=score, reasoning=reason, **extra)


def truth(name, city="曼谷", country="泰国", **extra):
    return dict(image_name=name, country=country, city=city, **extra)


def fusion(name, a, b, **kw):
    audit = dict(decision=kw.pop("decision", "融合"), judge="测试", calls=[])
    return prediction(name, fusion_a=json.dumps(a), fusion_b=json.dumps(b),
                      fusion_audit=json.dumps(audit), **kw)


class ErrorCasesTest(unittest.TestCase):
    def analyze(self, rows, labels=None):
        source = table(rows)
        answers = table(labels or [truth(row["image_name"]) for row in rows])
        report = evaluate_report(source, answers)
        errors = report.errors
        self.assertEqual([c.name for c in errors.cases], [c["图片"] for c in report.cases])
        self.assertEqual(sum(errors.counts.values()), len(report.cases))
        return errors

    def test_standard_five_columns_and_mixed_labels(self):
        rows = [
            prediction("正确", "Bangkok", "Thailand"),
            prediction("拒答", "未知", "未知", ""),
            prediction("错国", "未知", "日本"),
            prediction("错城", "清迈", score=.9),
            prediction("仅国家", "未知", score=.99),
            prediction("故障", "未知", "未知", reason="技术失败 · 未响应"),
            prediction("无城市标注", "清迈"),
            prediction("无国家标注", "清迈"),
            prediction("额外", "清迈"),
        ]
        labels = [truth("故障"), truth("无城市标注", ""), truth("无国家标注", country=""),
                  truth("正确", scene_type="街景"), truth("错国"), truth("漏行"), truth("错城", scene_type="街景"),
                  truth("仅国家", 分组="反诈专项", 来源场景="街景"), truth("拒答")]
        errors = self.analyze(rows, labels)
        self.assertEqual((errors.total, errors.skipped), (9, 1))
        self.assertEqual(errors.counts, {"国家错误": 1, "城市错误": 1, "城市拒答": 1,
                                        "完全拒答": 1, "技术失败": 1, "缺失预测": 1})
        self.assertEqual([c.kind for c in errors.cases], ["技术失败", "国家错误", "缺失预测", "城市错误", "城市拒答", "完全拒答"])
        self.assertEqual(errors.fusion, [])
        self.assertEqual({x.name for x in errors.examples}, {"错国", "错城", "仅国家", "拒答"})
        self.assertEqual(errors.examples[0].name, "错城")
        self.assertIsNone(errors.cases[-1].confidence)
        self.assertIn("分数仅针对国家", errors.cases[-2].tags)
        scenes = {s["场景"]: s for s in errors.scenes}
        self.assertEqual(scenes["街景"]["图片数"], 2)
        self.assertEqual(scenes["街景"]["未命中与异常"], 1)
        self.assertEqual(scenes["反诈专项"]["城市拒答"], 1)
        self.assertEqual(scenes["未分组"]["缺失预测"], 1)

    def test_no_eligible_rows(self):
        errors = self.analyze([prediction("正确"), prediction("无效", city=""), prediction("城市孤立", country="未知")])
        self.assertEqual(errors.counts["缺失预测"], 2)
        self.assertEqual(errors.examples, [])
        self.assertFalse(any(c.analyzable for c in errors.cases))
        self.assertEqual(errors.scenes, [])
        self.assertEqual(self.analyze([prediction("全对")]).cases, [])

    def test_wrong_location_precedes_extra_high_confidence_partial_answers(self):
        rows = [prediction(str(i), "未知", score=.98) for i in range(6)]
        rows += [prediction("甲", "未知", "美国", .74), prediction("乙", "未知", "越南", .71)]
        examples = self.analyze(rows).examples
        self.assertEqual(len(examples), 5)
        self.assertTrue({"甲", "乙"} <= {c.name for c in examples})

    def test_alias_and_suffix_are_only_clues(self):
        rows = [prediction("别名", "甲", city_aliases='["曼谷"]'), prediction("层级", "巴淡岛")]
        errors = self.analyze(rows, [truth("别名"), truth("层级", "巴淡")])
        self.assertEqual(errors.counts["城市错误"], 2)
        self.assertIn("仅原名或别名匹配", errors.cases[0].tags)
        self.assertIn("地名层级待核实", errors.cases[1].tags)

    def test_valid_pairs_and_deterministic_examples(self):
        ok, bad, unknown = prediction("A"), prediction("B", "清迈"), prediction("X", "未知", "未知")
        rows = [
            fusion("保留", ok, ok), fusion("纠正", bad, ok), fusion("从拒答改对", unknown, ok),
            fusion("改错", bad, ok, city="清迈", score=.6),
            fusion("两路正确未采纳", ok, ok, decision="拒答", city="未知", country="未知", score=.1),
            fusion("相同错答", bad, bad, city="清迈", score=.4),
            fusion("高分", bad, unknown, city="清迈", score=.99),
            fusion("另例", bad, unknown, city="清迈", score=.87),
            fusion("第三例", bad, unknown, city="清迈", score=.86),
            fusion("退回", bad, bad, decision="降级至 A", city="清迈"),
            fusion("无有效候选", ok, dict(ok, reasoning="技术失败")),
            fusion("无城市答案", ok, ok), fusion("评审失败", ok, ok, reason="技术失败"),
        ]
        labels = [truth(r["image_name"], "" if r["image_name"] == "无城市答案" else "曼谷") for r in rows]
        errors = self.analyze(rows, labels)
        for group in ("定位 A", "定位 B", "两路合看"):
            self.assertEqual(sum(x["图片数"] for x in errors.fusion if x["对照"] == group), 9)
        changes = {(x["对照"], x["原作答"]): x for x in errors.fusion}
        self.assertEqual(changes["定位 A", "报错"]["融合命中"], 1)
        self.assertEqual(changes["定位 A", "拒答"]["融合命中"], 1)
        self.assertEqual(changes["定位 B", "命中"]["融合报错"], 1)
        self.assertEqual(changes["两路合看", "两路命中"]["融合拒答"], 1)
        self.assertEqual(changes["两路合看", "两路报错"]["融合报错"], 1)
        examples = [c.name for c in errors.examples]
        self.assertEqual(examples[:4], ["高分", "两路正确未采纳", "改错", "相同错答"])
        self.assertEqual(len(set(examples)), 5)
        self.assertIn("疑似过度拒答", errors.examples[1].tags)
        self.assertIn("候选分歧", errors.examples[2].tags)
        self.assertEqual([x.name for x in self.analyze(rows[::-1], labels[::-1]).examples], examples)
