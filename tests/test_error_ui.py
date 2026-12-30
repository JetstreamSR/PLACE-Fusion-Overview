"""隔离批次、模型和缓存，验证工作台错误报告的发送边界与恢复。"""

import hashlib
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from tests import copy_workbench
from workbench.evaluation import error_analyst
from workbench.common.run_history import create_run


def image(index):
    buf = BytesIO()
    Image.new("RGB", (60, 45), (80 + index * 20, 104, 102)).save(buf, "PNG")
    return buf.getvalue()


class ErrorUITest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("禁止模型 CLI")))
        self.enterContext(patch.dict(os.environ, JUDGE_MODEL="offline-judge", ERROR_ANALYSIS_MODEL="",
                                     GEO_TRACE="0", OPENAI_API_KEY="offline"))
        self.reply = (dict(category="图像信息不足", reason="缺少固定目标", evidence="只见背景",
                           uncertainty="无法看清远景", suggestion="核对更清晰的原图"), dict(input_tokens=58, output_tokens=25))
        self.request = self.enterContext(patch.object(error_analyst, "_request", return_value=self.reply))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.project = self.root / "workbench"
        self.project.mkdir()
        copy_workbench(self.project)

    def check(self):
        self.assertFalse(self.ui.exception or self.ui.error, (self.ui.exception, self.ui.error))

    def start(self):
        self.ui = chinese_ui(AppTest.from_file(self.project / "app.py", default_timeout=20)).run()
        self.ui.session_state["local_only"] = True  # 隔离与本用例无关的智能匹配
        self.check()

    def click(self, label):
        next(b for b in self.ui.button if b.label == label).click().run()
        self.check()

    def choose(self, value):
        next(r for r in self.ui.radio if r.label == "分析方式").set_value(value).run()
        self.check()

    def confirm_analysis(self):
        before = self.request.call_count
        self.click("开始深度分析")
        self.assertEqual(self.request.call_count, before)
        self.click("确认调用")

    def captions(self):
        return " ".join(t.value for t in self.ui.caption)

    def current(self, n):
        sources = {f"{i}.png": image(i) for i in range(n)}
        rows = [dict(image_name=name, country="法国", city="里昂", confidence=.98, reasoning="位置依据",
                     model="offline", prompt_version="test", review_status="自动完成", evidence_details="[]",
                     timestamp="2026-12-01T11:15:23", image_sha256=hashlib.sha256(data).hexdigest())
                for name, data in sources.items()]
        folder = create_run(self.project / "runs", sources, rows=rows)
        self.start()
        self.click("打开结果")
        self.click("错误案例分析")
        self.assertEqual(self.ui.session_state["report_tab"], "错误案例分析")
        self.assertNotIn("下载错误案例报告", [d.label for d in self.ui.get("download_button")])
        truth = "image_name,country,city\n" + "".join(f"{name},法国,巴黎\n" for name in sources)
        self.ui.file_uploader[0].upload("答案.csv", truth.encode(), "text/csv").run()
        self.check()
        return folder / "results.xlsx"

    def test_current_report_scope_and_reuse(self):
        file = self.current(6)
        original = file.read_bytes()
        self.assertEqual([t.label for t in self.ui.tabs],
                         ["准确率与逐图对照", "错误案例分析", "可定位性与风险", "置信度校准"])
        self.assertIn("下载错误案例报告", [d.label for d in self.ui.get("download_button")])
        self.assertNotIn("开始深度分析", [b.label for b in self.ui.button])
        self.choose("典型案例")
        self.request.assert_not_called()
        self.confirm_analysis()
        self.assertEqual(self.request.call_count, 5)
        self.assertIn("已分析 5 / 5", self.captions())
        self.assertIn("输入 290 Token", self.captions())
        self.assertNotIn("开始深度分析", [b.label for b in self.ui.button])
        self.choose("全部错例")
        self.assertEqual(self.request.call_count, 5)
        self.confirm_analysis()
        self.assertEqual(self.request.call_count, 6)
        self.assertIn("输入 58 Token", self.captions())
        self.assertEqual(file.read_bytes(), original)
        self.click("查看证据")
        self.click("返回结果评估")
        self.assertEqual(self.ui.session_state["report_tab"], "错误案例分析")
        self.choose("全部错例")
        self.assertEqual(self.request.call_count, 6)
        self.assertIn("已分析 6 / 6", self.captions())

    def test_retry_only_failed_and_missing_key(self):
        self.current(2)
        self.request.side_effect = [self.reply, error_analyst.AnalysisError("模拟失败", stop=True), self.reply]
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            self.choose("全部错例")
            self.assertTrue(next(b for b in self.ui.button if b.label == "开始深度分析").disabled)
            self.request.assert_not_called()
        self.ui.run()
        self.confirm_analysis()
        self.assertIn("已分析 1 / 2", self.captions())
        self.assertTrue(any("模拟失败" in w.value for w in self.ui.warning))
        self.confirm_analysis()
        self.assertEqual(self.request.call_count, 3)
        self.assertIn("已分析 2 / 2", self.captions())
        self.assertFalse(self.ui.warning)

    def test_external_minimal_tables_and_answer_change(self):
        self.start()
        self.click("评估已有预测文件")
        pred = "image_name,country,city,confidence,reasoning\n0.png,法国,里昂,.93,模拟\n".encode()
        truth = "image_name,country,city\n0.png,法国,巴黎\n".encode()
        ui = self.ui
        ui.file_uploader[0].upload("pred.csv", pred, "text/csv").run()
        ui.file_uploader[1].upload("truth.csv", truth, "text/csv").run()
        self.check()
        self.assertIn("下载错误案例报告", [d.label for d in ui.get("download_button")])
        self.choose("典型案例")
        self.assertNotIn("开始深度分析", [b.label for b in ui.button])
        ui.file_uploader[2].upload("0.png", image(0), "image/png").run()
        self.request.assert_not_called()
        self.confirm_analysis()
        self.request.assert_called_once()
        self.assertEqual(self.request.call_args.args[1]["answer"], dict(country="法国", city="巴黎"))
        ui.file_uploader[1].set_value(("truth2.csv", truth.replace("巴黎".encode(),"马赛".encode()), "text/csv")).run()
        self.check()
        self.assertIn("开始深度分析", [b.label for b in ui.button])
        ui.file_uploader[0].set_value(("next.csv", pred, "text/csv")).run()
        self.choose("全部错例")
        self.assertFalse(ui.file_uploader[2].value)
        self.request.assert_called_once()

    def test_external_image_mismatch_skipped(self):
        self.start()
        self.click("评估已有预测文件")
        pred = "image_name,country,city,confidence,reasoning\n0.png,法国,里昂,.88,模拟\n"
        truth = "image_name,country,city,SHA-256\n0.png,法国,巴黎," + "a" * 64
        ui = self.ui
        ui.file_uploader[0].upload("pred.csv", pred.encode(), "text/csv").run()
        ui.file_uploader[1].upload("truth.csv", truth.encode(), "text/csv").run()
        self.choose("全部错例")
        ui.file_uploader[2].upload("0.png", image(0), "image/png").run()
        self.check()
        self.assertTrue(any("摘要" in w.value for w in ui.warning))
        self.assertNotIn("开始深度分析", [b.label for b in ui.button])
        self.request.assert_not_called()

    def test_cancel_and_scope_change_never_send_images(self):
        self.current(6)
        self.choose("典型案例")
        backend = next(r for r in self.ui.radio if r.label == "GPT 调用方式")
        self.assertEqual(backend.value, "OpenAI API")
        self.click("开始深度分析")
        self.click("取消")
        self.assertNotIn("确认调用", [b.label for b in self.ui.button])
        self.click("开始深度分析")
        self.choose("全部错例")
        self.assertNotIn("确认调用", [b.label for b in self.ui.button])
        self.choose("典型案例")
        self.assertNotIn("确认调用", [b.label for b in self.ui.button])
        self.click("开始深度分析")
        self.ui.radio(key=backend.key).set_value("本机 Codex CLI").run()
        self.check()
        self.assertNotIn("确认调用", [b.label for b in self.ui.button])
        self.click("开始深度分析")
        self.request.assert_not_called()
        self.click("取消")
        self.request.assert_not_called()
