"""入口、模型和界面共用的资源路径，不依赖启动命令所在的目录。"""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
PROMPTS = PACKAGE_ROOT / "prompts"
STYLESHEET = PACKAGE_ROOT / "ui" / "workbench.css"
