"""匿名原图判读与裁图核验分开请求。只接收本次审核需要的材料。"""

import json
from contextlib import nullcontext
from typing import Literal

from pydantic import model_validator

from workbench import PROMPTS
from workbench.common.token_usage import token_counts
from workbench.evaluation.place_text import normalize
from workbench.location.images import crop_box, encode_image, load_image, prepare_image
from workbench.location.judge import Record, ResponsesClient, gpt_settings
from workbench.location.vlm import ConfigurationError, model_option, prompt_version

BLIND = (PROMPTS / "audit_blind.txt").read_text("utf-8")
EVIDENCE = (PROMPTS / "audit_evidence.txt").read_text("utf-8")
VERSION = prompt_version("ai-review-v1\n" + BLIND + "\n" + EVIDENCE)
NO_CALL = dict(input_tokens=0, output_tokens=0)


class AuditError(ValueError):
    def __init__(self, message, *, usage=None, stop=False):
        super().__init__(message)
        self.usage = token_counts(usage or {})
        self.stop = stop


def settings(backend=None):
    """未单独指定审核模型时，沿用对应通道的评审配置。"""
    try:
        config = gpt_settings(backend)
    except ConfigurationError as exc:
        raise AuditError(str(exc), usage=NO_CALL, stop=True) from None
    option = "CODEX_REVIEW_MODEL" if config["backend"] == "codex" else "AI_REVIEW_MODEL"
    config["model"] = model_option(option) or config["model"]
    return dict(config, version=VERSION)


class Opinion(Record):
    level: Literal["城市级", "仅国家", "不可定位", "待定"]
    country: str | None
    city: str | None
    reason: str

    @model_validator(mode="after")
    def check_places(self):
        expected = (self.level in ("城市级", "仅国家"), self.level == "城市级")
        for name, required in zip((self.country, self.city), expected):
            if (name is not None) != required or (name and (not normalize(name) or len(name) > 100)):
                raise ValueError("地名与判断层级不一致")
        return self


class Vote(Record):
    ref: str
    label: Literal["支持", "矛盾", "无法确认"]
    reason: str


class Votes(Record):
    votes: list[Vote]


def _request(config, stage, schema, content, instructions):
    if not config.get("model"):
        raise AuditError("请先配置审核模型或评审模型。", usage=NO_CALL, stop=True)
    try:
        client = ResponsesClient(config["model"], config["effort"], "AI 辅助审核", config["backend"])
    except ConfigurationError as exc:
        raise AuditError(str(exc), usage=NO_CALL, stop=True) from None
    try:
        with client.client or nullcontext():
            text, stats = client.structured(stage, schema.model_json_schema(), content, 4096,
                                            instructions=instructions)
    except ConfigurationError as exc:
        raise AuditError(str(exc), stop=True) from None
    usage = token_counts(stats)
    try:
        return schema.model_validate_json(text), usage
    except (TypeError, ValueError):
        raise AuditError("审核回复缺失或未通过格式校验。", usage=usage) from None


def _image(image):
    return dict(type="input_image", detail="high", image_url=encode_image(prepare_image(image)))


def blind(config, image_bytes):
    """单独发送已移除元数据的原图，不传原预测、文件名、框或答案。"""
    try:
        content = [_image(load_image(image_bytes))]
    except (TypeError, ValueError, OSError):
        raise AuditError("无法读取本张原图。", usage=NO_CALL) from None
    opinion, usage = _request(config, "audit_blind", Opinion, content, BLIND)
    return dict(level=opinion.level, country=opinion.country or "", city=opinion.city or "",
                reason=opinion.reason), usage


def evidence(config, image_bytes, boxes):
    """同一图片的多个框共用一次请求。原框编号和坐标留在本机。"""
    refs, content = {}, []
    try:
        if not isinstance(boxes, list) or not 1 <= len(boxes) <= 3:
            raise ValueError
        image = load_image(image_bytes)
        for index, item in enumerate(boxes, 1):
            number, description = item["id"], item["description"]
            if type(number) is not int or number <= 0 or str(number) in refs.values():
                raise ValueError
            if not isinstance(description, str) or not 0 < len(description.strip()) <= 1500:
                raise ValueError
            ref = f"E{index}"
            refs[ref] = str(number)
            text = json.dumps(dict(ref=ref, description=description.strip()), ensure_ascii=False)
            content.append(dict(type="input_text", text=text))
            content.append(_image(crop_box(image, item["bbox"], padding=0)))
    except (KeyError, TypeError, ValueError, OSError):
        raise AuditError("无法读取原图或证据框，请核对描述和坐标。", usage=NO_CALL) from None

    result, usage = _request(config, "audit_evidence", Votes, content, EVIDENCE)
    if len(result.votes) != len(refs) or {v.ref for v in result.votes} != refs.keys():
        raise AuditError("审核回复遗漏、重复或错用了证据编号。", usage=usage)
    return {refs[v.ref]: dict(label=v.label, reason=v.reason) for v in result.votes}, usage
