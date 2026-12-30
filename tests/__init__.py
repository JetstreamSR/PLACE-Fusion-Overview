"""各流程测试共用的离线译名服务。真实翻译接口的序列化另有独立测试。"""

import json
import shutil
from pathlib import Path
from unittest.mock import patch


def copy_workbench(folder):
    """在临时目录启动工作台，隔离 runs。样式表和其余模块仍从程序包读取。"""
    return shutil.copy(Path(__file__).resolve().parents[1] / "app.py", folder)


def mock_translation(case, folder):
    """中文样例原样返回，缓存与用量均不影响本机的真实批次。"""
    def reply(config, entries, **kwargs):
        places = [dict(id=item["id"], **{k: [v] for k, v in item.items() if k != "id"})
                  for item in entries]
        return json.dumps({"places": places}, ensure_ascii=False), 0, 0

    case.enterContext(patch("workbench.location.translate.CACHE", folder / "offline-translations.sqlite3"))
    return case.enterContext(patch("workbench.location.translate._request", side_effect=reply))


def chinese_ui(app):
    """Run the original UI regression scenarios in Chinese explicitly."""
    app.session_state["ui_language"] = "zh"
    return app
