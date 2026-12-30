"""The display language is independent of the stored predictions and API consent."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests import copy_workbench
from workbench.ui import i18n


class LanguageTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("unexpected network request")))
        self.enterContext(patch.dict(os.environ, DASHSCOPE_API_KEY="", OPENAI_API_KEY="", GEO_TRACE="0"))
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def test_initial_language_and_switch_are_session_local(self):
        app = copy_workbench(self.folder)
        ui = AppTest.from_file(app, default_timeout=15).run()
        self.assertEqual(ui.title[0].value, "Import images")
        self.assertIn("Multi-model fusion", ui.radio(key="run_mode").options)
        ui.text_input(key="folder_path").set_value(str(self.folder)).run()
        ui.radio(key="run_mode").set_value("单模型定位").run()
        self.assertEqual(ui.session_state["run_mode"], "单模型定位")
        ui.session_state["confirm_request"] = ("fake", "api", "never")
        ui.button(key="switch-language").click().run()
        self.assertFalse(ui.exception or ui.error)
        self.assertEqual(ui.title[0].value, "导入图片")
        self.assertNotIn("confirm_request", ui.session_state)
        self.assertEqual(ui.session_state["folder_path"], str(self.folder))
        self.assertEqual(ui.radio(key="run_mode").value, "单模型定位")
        self.assertEqual(AppTest.from_file(app, default_timeout=15).run().title[0].value, "Import images")
        self.assertFalse((self.folder / "runs").exists())

    def test_template_slots_and_public_examples(self):
        for source, translation in i18n._MESSAGES.items():
            with self.subTest(source=source):
                translation.format(*range(source.count("{}")))
        with patch.object(i18n._st, "session_state", {}):
            self.assertEqual(i18n.tr("北海"), "北海")
            self.assertEqual(i18n.tr("结果评估.jpg"), "结果评估.jpg")
            self.assertEqual(i18n.tr("定位结果\n历史运行"), "Results\nHistory")
            table = [{"图片": "历史运行.jpg", "国家 / 城市": "中国 / 北海"}]
            translated = i18n._display_data(table)
            self.assertIn("图片", table[0])
            self.assertIn("中国 / 北海", translated[0].values())
            self.assertIn("历史运行.jpg", translated[0].values())
            body = '<span title="历史运行">历史运行</span><b>&lt;img src=x&gt;</b>'
            self.assertEqual(i18n._markup(body), '<span title="History">History</span><b>&lt;img src=x&gt;</b>')
