"""模型调用与输出检查。模型看不到文件名、答案表或上一次的预测。"""

import hashlib
import json
import os
import re
import time

import openai
from dotenv import dotenv_values, load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import IncompleteStreamError
from pydantic_core import from_json
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from workbench import PROJECT_ROOT, PROMPTS
from workbench.location.images import encode_image
from workbench.common.token_usage import complete_totals, token_counts

# 始终从项目目录读取配置。已设置的系统或 PyCharm 环境变量优先。
load_dotenv(PROJECT_ROOT / ".env", override=False)
# 旧版 .env 可能只有单模型配置。未指定的模型选项沿用示例，密钥始终只读实际环境。
_DEFAULTS = dotenv_values(PROJECT_ROOT / ".env.example", interpolate=False)

# 所有模型共用单次调用超时。重试及多阶段评审分别计时。
MODEL_TIMEOUT_SECONDS = 240
KIMI_PRO = "kimi-k3.1-pro"
KIMI_EFFORT = "high"
KIMI_HIGH = f"{KIMI_PRO} [{KIMI_EFFORT}]"


def locator_label(model, recorded=None):
    """把强度纳入本地模型标识。旧批次未传强度，续跑时保留原来的平台默认值。"""
    if model in (KIMI_PRO, KIMI_HIGH):
        return KIMI_PRO if recorded == KIMI_PRO else KIMI_HIGH
    return model


def model_option(name):
    return os.getenv(name, _DEFAULTS.get(name) or "").strip()


UNKNOWN = {"", "未知", "unknown", "n/a", "无法定位", "无法判断", "不确定", "null", "-"}
BASELINE = """请判断图中拍摄的国家和城市，使用中文，无法判断的项填未知。
仅输出 JSON，字段为 country、city、confidence（0 到 1 的数字）、reasoning（简短依据）。"""


class ConfigurationError(RuntimeError):
    """换一张图也不能解决的问题，停止批次以免浪费调用。"""


class OutputFormatError(ValueError):
    """收到了回复，但无法从中提取合法的地点结果。"""


class Location(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)
    country: str = Field(min_length=1, max_length=100)
    city: str = Field(min_length=1, max_length=100)
    district: str = Field(default="未知", max_length=100)
    locality: str = Field(default="未知", max_length=200)
    confidence: float = Field(ge=0, le=1)
    reasoning: str = Field(min_length=1, max_length=3000)


def parse_result(text):
    """地点必须合法。单条证据框异常时，保留地点和证据描述供人工核查。"""
    if not isinstance(text, str) or not text.strip():
        raise OutputFormatError("模型未返回有效文本")
    try:
        # 部分模型给 JSON 外面加了 Markdown 代码围栏。
        raw = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I))
    except json.JSONDecodeError as exc:
        raise OutputFormatError(f"JSON 语法错误（第 {exc.lineno} 行，第 {exc.colno} 列）") from None
    except (ValueError, RecursionError):
        raise OutputFormatError("JSON 数字过长或嵌套过深") from None
    if not isinstance(raw, dict):
        raise OutputFormatError("JSON 顶层必须是对象")
    try:
        place = Location.model_validate(raw)
    except ValidationError as exc:
        # 仅展示字段名和约束，不把模型回复中的原值带入报错和工作簿。
        issues = []
        for error in exc.errors(include_input=False, include_url=False):
            field, kind = error["loc"][0], error["type"]
            if kind == "missing":
                issues.append(f"缺少必填字段 {field}")
            elif field == "confidence":
                limit = {"greater_than_equal": "不能小于 0", "less_than_equal": "不能大于 1",
                         "finite_number": "必须是有限数值"}.get(kind, "必须是数字")
                issues.append(f"confidence {limit}")
            elif kind == "string_too_long":
                issues.append(f"{field} 超过 {error['ctx']['max_length']} 字符")
            elif kind == "string_too_short":
                issues.append(f"{field} 不能为空")
            else:
                issues.append(f"{field} 必须是字符串")
        raise OutputFormatError("、".join(issues)) from None

    warnings = []
    if place.country.casefold() in UNKNOWN:
        if place.city.casefold() not in UNKNOWN:
            warnings.append("城市缺少国家依据")
        place.country = place.city = "未知"
        if place.confidence > 0.2:
            warnings.append(f"未知地点置信度由 {place.confidence} 降至 0.2")
            place.confidence = 0.2
    if place.city.casefold() in UNKNOWN:
        place.city = place.district = place.locality = "未知"

    evidence = []
    items = raw.get("evidence", [])
    if not isinstance(items, list):
        warnings.append("证据列表格式异常")
        items = []
    for item in items[:3]:
        if not isinstance(item, dict) or not isinstance(item.get("description"), str):
            warnings.append("证据描述缺失")
            continue
        box = item.get("bbox")
        if box is not None:
            valid = (isinstance(box, list) and len(box) == 4
                     and all(type(x) in (int, float) for x in box)
                     and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)
            if not valid:
                box = None
                warnings.append("证据框异常")
        evidence.append({"id": len(evidence) + 1, "description": item["description"][:1500],
                         "bbox": box})
    return dict(country=place.country, city=place.city, confidence=place.confidence,
                reasoning=place.reasoning, geo_district=place.district or "未知",
                geo_locality=place.locality or "未知", warnings="、".join(warnings),
                evidence_details=json.dumps(evidence, ensure_ascii=False))


def prompt_version(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


# 以归档内容识别版本。改动当前文件不能把历史批次重新标成新版本。
V5_VERSION = "49e993792daf"
V6_VERSION = "d7e64233008f"
LOCAL_NAME_VERSIONS = frozenset((V5_VERSION, V6_VERSION))


def model_settings(baseline=False):
    """创建清单和实际调用共用配置，查看历史时无需构造云端客户端。"""
    prompt = BASELINE if baseline else (PROJECT_ROOT / "prompt.txt").read_text("utf-8")
    return locator_label(model_option("VLM_MODEL")), prompt


def single_models(recorded=None):
    """只允许使用已配置的定位模型。保留默认顺序，不把工作簿里的任意字符串当成模型名。"""
    names = ("VLM_MODEL", "VLM_MODEL_A", "VLM_MODEL_B")
    return list(dict.fromkeys(locator_label(m, recorded) for m in map(model_option, names) if m))


def response_text(content):
    """只取回复正文，排除思考块、附件及其他响应元数据。"""
    if isinstance(content, str):
        return content
    parts = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                block = block.get("text")
            if isinstance(block, str):
                parts.append(block)
    return "".join(parts)


def _request_reason(exc, status):
    """服务端字段只参与匹配。仅返回固定分类和中文说明，不透传原文。"""
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)) or status in (408, 504):
        return "timeout", "请求超时"
    if isinstance(exc, openai.APIConnectionError):
        return "connection", "无法连接服务"
    if isinstance(exc, IncompleteStreamError):
        return "incomplete_stream", "模型响应流中断，未收到完整结果"
    if not isinstance(exc, openai.APIError):
        return "invalid_response", "接口响应不完整或格式异常"
    if status in (401, 403, 404):
        return "configuration", {401: "认证失败", 403: "访问被拒绝", 404: "接口地址或模型不存在"}[status]
    if status == 429:
        return "rate_limit", "请求频率或额度受限"
    if status and status >= 500:
        return "server", "服务端异常"

    body = exc.body if isinstance(exc.body, dict) else {}
    if isinstance(body.get("error"), dict):
        body = body["error"]
    fields = (body.get("code"), body.get("type"), body.get("message"), exc.message)
    text = " ".join(v[:2048] for v in fields if isinstance(v, str)).lower()
    text = re.sub(r"[ _.-]", "", text)
    if any(x in text for x in ("datainspectionfailed", "inappropriatecontent", "contentfilter",
                                "contentsafety", "内容审核")):
        return "content_filter", "触发服务端内容审核"
    if any(x in text for x in ("contextlengthexceeded", "maximumcontextlength", "inputtokensexceed",
                                "inputtoolong", "promptistoolong")):
        return "context_length", "输入超出模型上下文长度"
    if status == 413 or any(x in text for x in ("imagetoolarge", "imagesizeexceed", "invalidimagesize",
                                                "imagetoosmall", "imagedimensions", "payloadtoolarge")):
        return "image_size", "图片尺寸或请求大小不符合限制"
    if any(x in text for x in ("invalidimage", "unsupportedimage", "imageformat", "imagedecode",
                                "failedtodecodeimage")):
        return "invalid_image", "图片格式无效或解码失败"
    if status == 422 or any(x in text for x in ("invalidparameter", "unsupportedparameter", "invalidargument")):
        return "parameter", "请求参数无效或不受支持"
    if status == 400:
        return "bad_request", "请求被拒绝，具体原因未识别"
    return "api_error", "接口异常，具体原因未识别"


class LiveEvidence(BaseCallbackHandler):
    """只预览输出 JSON 中的定位依据，最终结果仍由 parse_result 校验。"""
    def __init__(self, notify):
        self.notify = notify
        self.buffer = ""
        self.last = ""

    def on_llm_new_token(self, token, **kwargs):
        if not token or not isinstance(token, str):
            return
        self.buffer += token
        try:
            payload = from_json(re.sub(r"^\s*```(?:json)?\s*", "", self.buffer),
                                allow_partial="trailing-strings")
        except ValueError:
            return
        text = payload.get("reasoning") if isinstance(payload, dict) else None
        if isinstance(text, str) and text != self.last:
            self.last = text
            self.notify("接收定位依据", text)


class Locator:
    def __init__(self, baseline=False, *, recorded_version=None, model=None, recorded_model=None):
        key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not key:
            raise ConfigurationError("请在 .env 或环境变量中设置 DASHSCOPE_API_KEY，保存后重新启动程序。")
        self.model, self.prompt = model_settings(baseline)
        if model is not None:
            # 两个定位器各自持有配置。并发时不修改进程级环境变量。
            self.model = model
        self.model = locator_label(self.model, recorded_model)
        if not self.model:
            raise ConfigurationError("请在 .env 中填写 VLM_MODEL。")
        # 旧实验仅在人工明确要求增强识别时读取归档，调用方仍会校验内容摘要。
        if recorded_version and recorded_version != prompt_version(self.prompt):
            for archive in PROMPTS.glob("v*.txt"):
                archived = archive.read_text("utf-8")
                if prompt_version(archived) == recorded_version:
                    self.prompt = archived
                    break
        self.version = prompt_version(self.prompt)
        self.tracing = os.getenv("GEO_TRACE") == "1"
        if self.tracing and not os.getenv("LANGSMITH_API_KEY"):
            raise ConfigurationError("请配置 LANGSMITH_API_KEY 或关闭 GEO_TRACE。")
        # 仅向 K3.1 Pro 新请求传递推理强度。百炼只接收原始模型 ID。
        api_model = KIMI_PRO if self.model == KIMI_HIGH else self.model
        options = {"reasoning_effort": KIMI_EFFORT} if self.model == KIMI_HIGH else {}
        self.client = ChatOpenAI(
            model=api_model, api_key=key, temperature=None if api_model.startswith("kimi-") else 0,
            timeout=MODEL_TIMEOUT_SECONDS, max_retries=0,
            base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            use_responses_api=False, **options,
        )

    def _request(self, content, stats, notify, calls, on_invalid=None):
        """同一张图的两次格式尝试共用两次网络重试额度。"""
        stage = "正在重试 · 输出格式 1/1" if stats["format_retries"] else "等待模型响应"
        while True:
            try:
                with tracing_context(enabled=self.tracing):
                    options = {}
                    if notify:
                        notify(stage)
                        options = dict(stream=True, stream_usage=True,
                                       config={"callbacks": [LiveEvidence(notify)]})
                    # 保留无响应的尝试，避免把后续成功请求的用量误当完整合计。
                    calls.append(token_counts({}))
                    reply = self.client.invoke([{"role": "user", "content": content}], **options)
                    calls[-1] = token_counts(reply.usage_metadata or {})
                    return reply
            except (openai.APIError, TimeoutError, IncompleteStreamError,
                    AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                code = getattr(exc, "status_code", None)
                if type(code) is not int or not 100 <= code <= 599:
                    code = None
                category, reason = _request_reason(exc, code)
                if on_invalid and calls:
                    # 请求序号跨格式重试累计，空正文表示只保存脱敏诊断。
                    on_invalid(len(calls), None, dict(status_code=code, category=category, error=reason))
                if not isinstance(exc, (openai.APIError, TimeoutError)):
                    raise ValueError(reason) from None
                if code in (401, 403, 404):
                    raise ConfigurationError(f"接口返回 {code}，请核对密钥、地域、地址和模型权限。") from None
                transient = (isinstance(exc, (openai.APIConnectionError, TimeoutError))
                             or code in (408, 429) or (code and code >= 500))
                attempt = stats["network_retries"]
                if not transient or attempt >= 2:
                    status = f" ({code})" if code else ""
                    raise ValueError(f"接口调用失败{status} · {reason}") from None
                stats["network_retries"] += 1
                stage = f"正在重试 · 网络 {attempt + 1}/2"
                time.sleep(2 ** attempt)

    def locate(self, image, stats, notify=None, on_invalid=None):
        """格式校验失败时用同一张图和同一提示词再请求一次，不发送上次的回复。"""
        content = [{"type": "image_url", "image_url": {"url": encode_image(image)}},
                   {"type": "text", "text": self.prompt}]
        stats["network_retries"] = 0
        calls = []
        for attempt in (1, 2):
            stats["format_retries"] = attempt - 1
            try:
                reply = self._request(content, stats, notify, calls, on_invalid)
            finally:
                stats.update(complete_totals(calls))
                stats["token_details"] = json.dumps(calls, separators=(",", ":"))
            metadata = reply.response_metadata or {}
            stats["model_returned"] = metadata.get("model_name")
            if notify:
                notify("校验地点与证据框")
            text = response_text(reply.content)
            try:
                return parse_result(text)
            except OutputFormatError as exc:
                if on_invalid:
                    on_invalid(attempt, text, str(exc))
                if attempt == 2:
                    raise OutputFormatError(f"格式重试后仍未通过校验 · {exc}") from None
