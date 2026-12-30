"""用临时批次和真实文件锁，模拟另一个页面已启动的定位任务。"""

import json
import os
import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from tests import copy_workbench
from workbench.ui import run_monitor
from predict import save_results
from workbench.common.run_history import create_run, read_run, run_lock, write_progress


class LiveProgressTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch("workbench.common.codex_gpt.check_login", side_effect=AssertionError("禁止 CLI")))
        self.enterContext(patch.dict(os.environ, GPT_BACKEND="api", JUDGE_MODEL="offline-judge",
                                     VLM_MODEL="offline", GEO_TRACE="0", OPENAI_API_KEY="", DASHSCOPE_API_KEY=""))
        self.expected_launches = 0
        self.worker = self.enterContext(patch("workbench.common.run_history.continue_run", side_effect=AssertionError("重复启动")))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        copy_workbench(self.root)

    def tearDown(self):
        self.assertEqual(self.worker.call_count, self.expected_launches)

    def batch(self, *, blind=False, names=("a.png", "b.png", "c.png")):
        photos = {}
        for i, name in enumerate(names):
            buf = BytesIO()
            Image.new("RGB", (96, 64), (50 + i * 30, 120, 90)).save(buf, "PNG")
            photos[name] = buf.getvalue()
        self.folder = create_run(self.root / "runs", photos, blind_first=blind)
        self.plan = read_run(self.folder).plan
        return run_lock(self.folder)

    def saved(self, *names):
        plan = self.plan
        rows = [dict(image_name=name, image_sha256=plan["images"][name]["sha256"],
                     model=plan["model"], prompt_version=plan["prompt_version"], seconds=1.2,
                     country="法国", city="马赛", confidence=.8, reasoning=f"定位线索来自 {name}",
                     evidence_details=json.dumps([dict(id=1, description="街道店招", bbox=[50, 50, 350, 250])]),
                     review_status="自动完成", retry_status="未执行", **plan.get("translation", {}))
                for name in names]
        if rows:
            save_results(rows, self.folder / "results.xlsx")
        write_progress(self.folder, plan, len(rows), "已完成" if len(rows) == plan["total"] else "运行中")

    def snapshot(self):
        return {f.name: f.read_bytes() for f in self.folder.iterdir() if f.is_file() and f.name != ".worker.lock"}

    def start(self):
        self.ui = chinese_ui(AppTest.from_file(self.root / "app.py", default_timeout=15)).run()
        self.check()

    def check(self):
        self.assertFalse(self.ui.error or self.ui.exception, (self.ui.error, self.ui.exception))

    def click(self, label):
        self.assertIn(label, self.buttons())
        next(b for b in self.ui.button if b.label == label).click().run()
        self.check()

    def buttons(self):
        return [b.label for b in self.ui.button if not b.disabled]

    def visible(self):
        return " ".join([e.value for k in ("title", "caption", "text", "markdown") for e in self.ui.get(k)]
                        + [e.proto.body for e in self.ui.get("html") if "<style>" not in e.proto.body])

    def test_open_from_history_read_details_and_return_without_restart(self):
        with self.batch():
            self.saved("a.png")
            before = self.snapshot()
            self.start()
            self.click("历史运行")
            self.assertNotIn("继续运行", self.buttons())
            self.click("查看进度")
            self.assertIn("正在定位", self.visible())
            self.assertIn("本张完成后暂停", self.buttons())
            self.click("查看详情")
            self.assertIn("定位依据", self.visible())
            self.assertIn("定位线索来自 a.png", self.visible())
            self.assertIn("街道店招", self.visible())
            self.assertTrue(self.ui.image)
            edits = {"人工复核（可选）", "评估准确率", "导出 Excel", "使用当前图片重新识别"}
            self.assertFalse(edits.intersection(self.buttons()))
            self.assertFalse(any("是否与画面相符" in r.label for r in self.ui.radio))
            self.click("返回定位进度")
            self.assertIn("正在定位", self.visible())
            self.click("历史运行")
            self.assertIn("查看进度", self.buttons())
            self.assertEqual(self.snapshot(), before)
            self.assertFalse((self.folder / ".pause").exists())

    def test_read_older_pages_and_return_to_the_selected_image(self):
        names = [f"photo-{i}.png" for i in range(7)]
        with self.batch(names=names):
            self.saved(*names[:6])
            self.start()
            self.click("查看进度")
            self.assertEqual(self.buttons().count("查看详情"), 5)
            self.click("下一页")
            self.assertEqual(self.buttons().count("查看详情"), 1)
            self.click("查看详情")
            self.assertIn("定位线索来自 photo-0.png", self.visible())
            self.click("返回定位进度")
            self.assertIn("第 6–6 张", self.visible())
            self.click("上一页")
            self.assertEqual(self.buttons().count("查看详情"), 5)

    def test_interrupted_worker_does_not_restart_when_view_is_refreshed(self):
        with self.batch():
            self.saved("a.png")
            self.start()
            self.click("查看进度")
        write_progress(self.folder, self.plan, 1, "已中断")
        self.ui.run()
        self.check()
        self.assertIn("继续运行", self.buttons())
        self.assertNotIn("查看进度", self.buttons())
        self.assertEqual(len(read_run(self.folder).rows), 1)

    def test_blind_progress_hides_predictions(self):
        with self.batch(blind=True):
            self.saved("a.png")
            self.start()
            self.click("历史运行")
            self.assertNotIn("下载已保存", [d.label for d in self.ui.get("download_button")])
            self.click("查看进度")
            self.assertIn("正在定位", self.visible())
            self.assertNotIn("查看详情", self.buttons())
            self.assertNotIn("马赛", self.visible())
            self.assertNotIn("定位线索", self.visible())
            self.assertFalse(self.ui.image)

    def test_first_save_is_visible_after_entering_from_home(self):
        with self.batch():
            self.saved()
            self.start()
            self.click("查看进度")
            self.assertIn("正在定位", self.visible())
            self.assertNotIn("查看详情", self.buttons())
            self.saved("a.png")
            self.ui.run()
            self.check()
            self.click("查看详情")
            self.assertIn("定位线索来自 a.png", self.visible())

    def test_latest_saved_first_and_pause_is_explicit(self):
        with self.batch():
            self.saved("a.png", "b.png")
            before = self.snapshot()
            self.start()
            self.click("历史运行")
            self.click("查看进度")
            self.click("查看详情")
            picker = next(s for s in self.ui.selectbox if s.label == "查看图片")
            self.assertEqual(set(picker.options), {"a.png", "b.png"})
            self.assertEqual(picker.options[picker.index], "b.png")
            self.assertIn("定位线索来自 b.png", self.visible())
            self.click("下一张" if picker.index == 0 else "上一张")
            self.assertIn("定位线索来自 a.png", self.visible())
            self.click("返回定位进度")
            self.assertEqual(self.snapshot(), before)
            self.click("本张完成后暂停")
            self.assertTrue((self.folder / ".pause").exists())
            self.assertNotIn("继续运行", self.buttons())

    def test_detail_keeps_its_image_when_more_rows_are_written(self):
        with self.batch():
            self.saved("b.png")
            self.start()
            self.click("历史运行")
            self.click("查看进度")
            self.click("查看详情")
            self.assertIn("定位线索来自 b.png", self.visible())
            # 补跑可能在早先完成的记录前插入新行。
            self.saved("a.png", "b.png")
            self.ui.run()
            self.check()
            self.assertIn("定位线索来自 b.png", self.visible())
            self.assertNotIn("定位线索来自 a.png", self.visible())
            self.saved("a.png", "b.png", "c.png")
        self.ui.run()
        self.check()
        self.assertIn("定位线索来自 b.png", self.visible())
        self.click("返回定位进度")
        self.assertIn("定位完成", self.visible())
        self.assertIn("评估准确率", self.buttons())
        self.assertEqual(len(read_run(self.folder).rows), 3)

    def test_new_long_run_survives_page_changes_and_finishes_once(self):
        # 模拟第二张仍在等响应。首张落盘后可以切页或从历史重新进入。
        ready, release = threading.Event(), threading.Event()
        threads = []

        def worker(folder, notify):
            threads.append(threading.current_thread())
            with run_lock(folder):
                self.folder, self.plan = folder, read_run(folder).plan
                self.saved("a.png")
                notify("读取图片", "b.png")
                notify("接收定位依据", "第二张正在核对街道")
                ready.set()
                if not release.wait(20):
                    raise TimeoutError("界面一直阻塞在定位线程")
                self.saved("a.png", "b.png")

        self.expected_launches = 1
        self.worker.side_effect = worker
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="offline", DASHSCOPE_API_KEY="offline"))
        for name, color in [("a.png", "gray"), ("b.png", "red")]:
            Image.new("RGB", (96, 64), color).save(self.root / name)
        self.start()
        self.ui.text_input[0].set_value(str(self.root)).run()
        self.click("读取图片")
        self.ui.radio(key="run_mode").set_value("单模型定位").run()
        try:
            self.click("开始定位")
            self.worker.assert_not_called()
            self.click("确认调用")
            self.assertTrue(ready.wait(5))
            self.ui.run()
            self.check()
            self.assertIn("正在定位", self.visible())
            self.click("查看详情")
            self.assertIn("定位线索来自 a.png", self.visible())
            self.click("历史运行")
            self.click("查看进度")
            self.assertTrue(run_monitor.active(self.folder))
            self.assertIn("第二张正在核对街道", self.visible())
            self.assertFalse((self.folder / ".pause").exists())
        finally:
            release.set()
            for thread in threads:
                thread.join(timeout=5)
        self.assertFalse(run_monitor.active(self.folder))
        self.assertFalse(run_monitor.failure(self.folder))
        self.ui.run()
        self.check()
        self.assertIn("定位完成", self.visible())
        self.assertEqual(len(read_run(self.folder).rows), 2)
