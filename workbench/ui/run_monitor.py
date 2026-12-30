"""网页任务由独立线程持有。切页只读取进度，已保存结果始终以工作簿为准。"""

import time
from dataclasses import dataclass, replace
from threading import Lock, Thread
from zipfile import BadZipFile

from workbench.common.run_history import is_running
from workbench.location.vlm import ConfigurationError


@dataclass(frozen=True)
class Progress:
    started: float
    current: float
    name: str = ""
    stage: str = "准备批次"
    detail: str = ""
    place: dict | None = None


_lock = Lock()
_running = {}
_errors = {}


def snapshot(folder):
    with _lock:
        return _running.get(folder)


def active(folder):
    # 也能看到其他进程、旧版页面或命令行已经启动的批次。
    return snapshot(folder) is not None or is_running(folder)


def failure(folder):
    with _lock:
        return _errors.get(folder)


def start(run, runner):
    """仅显式启动或续跑时调用。提前登记，覆盖线程尚未取得文件锁的时间。"""
    folder = run.folder
    now = time.monotonic()
    elapsed = sum(row["seconds"] or 0 for row in run.rows)
    with _lock:
        if folder in _running or is_running(folder):
            return
        _running[folder] = Progress(now - elapsed, now)
        _errors.pop(folder, None)

    def notify(stage, value=None):
        with _lock:
            old = _running[folder]
            if stage == "读取图片":
                status = Progress(old.started, time.monotonic(), value, stage)
            else:
                detail, place = old.detail, old.place
                if stage == "接收定位依据":
                    detail = value
                elif stage == "正在保存结果":
                    detail = value["reasoning"]
                    place = {k: value[k] for k in ("city", "geo_district", "geo_locality") if k in value}
                elif stage.startswith("正在重试"):
                    detail = ""
                status = replace(old, stage=stage, detail=detail, place=place)
            _running[folder] = status

    def work():
        error = None
        try:
            # 不依赖 Streamlit 会话，不持有页面控件或整批原图。
            runner(folder, notify)
        except (ConfigurationError, ValueError, OSError, BadZipFile, KeyError, IndexError) as exc:
            error = str(exc)
        except Exception as exc:
            error = f"后台定位中断（{type(exc).__name__}）。请检查批次文件与配置。"
        finally:
            with _lock:
                _running.pop(folder, None)
                if error:
                    _errors[folder] = error

    thread = Thread(target=work, name=f"locate-{folder.name}", daemon=True)
    try:
        thread.start()
    except RuntimeError:
        with _lock:
            _running.pop(folder, None)
        raise
    # 短任务直接进入结果页。长任务在后台继续，后续切页不会等待工作线程。
    thread.join(timeout=0.5)
