"""仅在评分完成并主动发起深度分析后，逐图核对首轮证据与答案。"""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from PIL import Image
from workbench.common.sample_images import image_identity

from workbench import PROMPTS
from workbench.location.images import crop_box, encode_image, load_image, prepare_image
from workbench.location.judge import Record, ResponsesClient, gpt_settings
from workbench.common.run_history import run_lock
from workbench.common.token_usage import token_counts
from workbench.location.vlm import ConfigurationError, UNKNOWN, prompt_version


PROMPT = (PROMPTS / "error_analysis.txt").read_text("utf-8")
VERSION = prompt_version("error-analysis-v1\n" + PROMPT)


class Analysis(Record):
    category: Literal["视觉识别错误", "证据使用不当", "地理知识错误", "地名规范化错误", "推理错误",
                      "评审决策错误", "疑似过度拒答", "图像信息不足", "标注存疑", "无法确定"]
    reason: str
    evidence: str
    uncertainty: str
    suggestion: str


class AnalysisError(ValueError):
    def __init__(self, message, *, input_tokens=None, output_tokens=None, stop=False):
        super().__init__(message)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.stop = stop


def settings(backend=None):
    """读取模型与提示词版本。查已有结果无需密钥。"""
    config = gpt_settings(backend, analysis=True)
    if config["backend"] == "api":
        del config["backend"]  # 保留已有 API 缓存的键
    return dict(config, version=VERSION)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _path(cache_dir, config, context, sha256):
    # 标准答案、候选或裁决改变都会失效。目录名不包含文件名、地名或原始记录。
    try:
        digest = hashlib.sha256(_json([config, context, image_identity(sha256)]).encode()).hexdigest()
    except (ValueError, TypeError, RecursionError):
        raise AnalysisError("请检查本图的定位记录和标准答案。", input_tokens=0, output_tokens=0) from None
    return Path(cache_dir) / digest / "analysis.json"


def _read(path):
    try:
        saved = json.loads(path.read_bytes())
        if saved["key"] == path.parent.name:
            result = Analysis.model_validate(saved["result"])
            return dict(**result.model_dump(), cached=True, input_tokens=0, output_tokens=0)
    except (OSError, TypeError, KeyError, ValueError, RecursionError):
        pass
    return None


def lookup(cache_dir, config, context, sha256):
    """仅读取匹配的成功记录。复用时两项 Token 均按本次新增用量记零。"""
    return _read(_path(cache_dir, config, context, sha256))


def _content(context, image_bytes):
    image = load_image(image_bytes)
    content = [dict(type="input_image", detail="high", image_url=encode_image(prepare_image(image)))]
    for i, item in enumerate(context["final"].get("evidence", [])[:3], 1):
        try:
            crop = crop_box(image, item.get("bbox"), padding=0)
        except (AttributeError, ValueError):
            continue
        crop.thumbnail((512, 512), Image.Resampling.LANCZOS)
        content.extend([dict(type="input_text", text=f"最终证据列表第 {i} 项"),
                        dict(type="input_image", detail="high", image_url=encode_image(crop))])
    content.append(dict(type="input_text", text=_json(context)))
    return content


def _request(config, context, image_bytes):
    try:
        content = _content(context, image_bytes)
    except (AttributeError, KeyError, OSError, ValueError, TypeError):
        raise AnalysisError("无法读取本图或首轮证据记录。", input_tokens=0, output_tokens=0) from None
    try:
        analyst = ResponsesClient(config["model"], config["effort"], "错误分析", config.get("backend", "api"))
    except ConfigurationError as exc:
        raise AnalysisError(str(exc), stop=True, input_tokens=0, output_tokens=0) from None
    try:
        with analyst.client or nullcontext():
            text, stats = analyst.structured("error_analysis", Analysis.model_json_schema(), content,
                                             4096, instructions=PROMPT)
    except ConfigurationError as exc:
        raise AnalysisError(str(exc), stop=True) from None
    usage = token_counts(stats)
    try:
        result = Analysis.model_validate_json(text)
    except (ValueError, TypeError):
        raise AnalysisError("分析回复缺失、截断或未通过结构校验。", **usage) from None
    return result.model_dump(), usage


def analyze(cache_dir, config, context, image_bytes):
    """每张最多请求一次。相同图片与评估输入共用一把锁，避免并发重复调用。"""
    if not config.get("model"):
        raise AnalysisError("请配置 JUDGE_MODEL 或 ERROR_ANALYSIS_MODEL。", stop=True,
                            input_tokens=0, output_tokens=0)
    answer = context.get("answer") or {}
    if not isinstance(answer, dict) or str(answer.get("country") or "").strip().casefold() in UNKNOWN:
        raise AnalysisError("缺少可核对的国家标准答案。", input_tokens=0, output_tokens=0)
    path = _path(cache_dir, config, context, hashlib.sha256(image_bytes).hexdigest())
    usage = dict(input_tokens=0, output_tokens=0)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with run_lock(path.parent):
            cached = _read(path)
            if cached:
                return cached
            result, usage = _request(config, context, image_bytes)
            with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                pending = Path(temp.name)
            try:
                pending.write_text(_json(dict(key=path.parent.name, result=result, **usage)), "utf-8")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
            return dict(**result, cached=False, **usage)
    except BlockingIOError:
        raise AnalysisError("本图正在分析，请稍后查看结果。", **usage) from None
    except OSError:
        raise AnalysisError("无法访问本地分析缓存，请检查目录权限与磁盘空间。", stop=True, **usage) from None
