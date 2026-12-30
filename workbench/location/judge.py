"""两次独立评审。先盲读图像，再按匿名候选和证据编号作出裁决。"""

import json
import os
import unicodedata
from random import SystemRandom
from typing import Literal

import openai
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from workbench import PROMPTS
from workbench.common import codex_gpt
from workbench.location.images import crop_box, encode_image, prepare_image
from workbench.location.vlm import (
    MODEL_TIMEOUT_SECONDS, ConfigurationError, UNKNOWN, model_option, parse_result, prompt_version
)


VISUAL = (PROMPTS / "judge_visual.txt").read_text("utf-8")
FUSION = (PROMPTS / "judge_fusion.txt").read_text("utf-8")
VERSION = prompt_version("judge-v2\n" + VISUAL + "\n" + FUSION)


def resolve_backend(backend=None):
    """显式选择优先。缺省继续用 API，错误配置不能静默切换计费方式。"""
    value = (model_option("GPT_BACKEND") or "api") if backend is None else backend
    if value not in ("api", "codex"):
        raise ConfigurationError("GPT_BACKEND 仅支持 api 或 codex。")
    return value


def gpt_settings(backend=None, *, analysis=False):
    backend = resolve_backend(backend)
    if backend == "codex":
        model = model_option("CODEX_MODEL") or "gpt-6.3-astra"
        effort = model_option("CODEX_REASONING_EFFORT") or "ultra"
    else:
        model = (analysis and model_option("ERROR_ANALYSIS_MODEL")) or model_option("JUDGE_MODEL")
        effort = model_option("JUDGE_REASONING_EFFORT")
    return dict(model=model, effort=effort, backend=backend)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)

    @field_validator("*")
    @classmethod
    def check_text(cls, value):
        if isinstance(value, str) and not 0 < len(value) <= 1000:
            raise ValueError("字段为空或过长")
        return value


class Observation(Record):
    ref: str
    observation: str


class Visual(Record):
    scene: str
    observations: list[Observation]


class Review(Record):
    ref: str
    verdict: Literal["支持", "已纠正", "矛盾", "无法确认"]
    quote: str | None
    reason: str


class Decision(Record):
    reviews: list[Review]
    candidate: Literal["A", "B", "补充", "无"]
    supplement_country: str | None
    country_clue: str | None
    district_ref: str | None
    locality_ref: str | None
    level: Literal["城市级", "仅国家", "不可定位"]
    selected: list[str]
    confidence: float
    reasoning: str
    risk_code: Literal["none", "mobile", "overlay", "country", "city", "conflict"]
    risk_reason: str


class ResponsesClient:
    """评审、地名翻译和错例分析共用请求协议。每次独立请求，不自动重试，不保留对话。"""

    def __init__(self, model, effort, purpose, backend="api"):
        self.model, self.effort, self.purpose = model, effort, purpose
        self.cli = None
        if resolve_backend(backend) == "codex":
            self.cli = codex_gpt.check_login()
            self.client = None
            return
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise ConfigurationError(f"{purpose}需要配置 OPENAI_API_KEY。")
        try:
            self.client = openai.OpenAI(api_key=key, base_url="https://api.openai.com/v1",
                                        max_retries=0, timeout=MODEL_TIMEOUT_SECONDS)
        except (openai.OpenAIError, ValueError, OSError):
            raise ConfigurationError("无法初始化 OpenAI 客户端，请检查本地配置。") from None

    def structured(self, stage, schema, content, max_output_tokens, *, instructions=None):
        if self.cli:
            return codex_gpt.structured(self.cli, self.model, self.effort, schema, content, instructions)
        options = {"reasoning": {"effort": self.effort}} if self.effort else {}
        if instructions:
            options["instructions"] = instructions
        try:
            reply = self.client.responses.create(
                model=self.model, input=[{"role": "user", "content": content}],
                max_output_tokens=max_output_tokens, **options,
                text={"format": {"type": "json_schema", "name": stage, "strict": True, "schema": schema}},
                service_tier="default", store=False,
            )
        except openai.APIStatusError as exc:
            raise ConfigurationError(f"OpenAI {self.purpose}接口返回 {exc.status_code}，请检查模型权限、额度与请求配置。") from None
        except (openai.OpenAIError, OSError, ValueError, TypeError):
            raise ConfigurationError(f"OpenAI {self.purpose}请求未成功，请检查网络与服务状态。") from None

        usage = getattr(reply, "usage", None)
        stats = dict(input_tokens=getattr(usage, "input_tokens", None),
                     output_tokens=getattr(usage, "output_tokens", None), model=getattr(reply, "model", None))
        try:
            text = reply.output_text if reply.status == "completed" else ""
        except (AttributeError, TypeError, ValueError):
            text = ""
        return text if isinstance(text, str) else "", stats


class Judge(ResponsesClient):
    def __init__(self, model, effort, backend="api"):
        super().__init__(model, effort, "评审", backend)

    def request(self, stage, content, max_output_tokens):
        schema = {"visual": Visual, "decision": Decision}[stage].model_json_schema()
        return self.structured(stage, schema, content, max_output_tokens)


def _image(image):
    return {"type": "input_image", "detail": "high", "image_url": encode_image(image)}


def _text(text):
    return {"type": "input_text", "text": text}


def _evidence(a, b):
    return {(source, item["id"]): item for source, row in (("A", a), ("B", b))
            for item in json.loads(row.get("evidence_details") or "[]")[:3]}


def visual_request(image, a, b, previous=None):
    """只向评审展示全图、打乱的匿名编号和原框局部。M 编号只在第二阶段使用。"""
    items = list(_evidence(a, b).items())
    if previous is None:
        SystemRandom().shuffle(items)
    else:
        # 续跑时错误可能指定了 E 编号，须保留上次的匿名顺序。
        order = {(v["source"], v["id"]): i for i, v in enumerate(previous.values())}
        if set(order) != {key for key, _ in items}:
            raise ValueError("盲审断点的原框与候选不一致。")
        items.sort(key=lambda pair: order[pair[0]])
    content = [_text(VISUAL), _image(prepare_image(image))]
    mapping = {}
    visible = missing = 0
    for (source, number), item in items:
        if item.get("bbox"):
            visible += 1
            ref = f"E{visible}"
            crop = crop_box(image, item["bbox"], padding=0)
            crop.thumbnail((512, 512), Image.Resampling.LANCZOS)
            content.extend([_text(ref), _image(crop)])
        else:
            missing += 1
            ref = f"M{missing}"
        mapping[ref] = dict(source=source, id=number)
    if previous is not None and previous != mapping:
        raise ValueError("盲审断点的证据编号与候选不一致。")
    return content, mapping


def decision_request(image, a, b, mapping, observations):
    """候选只取允许的首轮字段，屏蔽模型名、自评分、人工结论和历史记录。"""
    evidence = _evidence(a, b)
    candidates = {}
    for source, row in (("A", a), ("B", b)):
        items = []
        for ref, origin in mapping.items():
            if origin["source"] == source:
                item = evidence[source, origin["id"]]
                items.append(dict(ref=ref, description=item["description"], bbox=item.get("bbox")))
        candidates[source] = dict(country=row["country"], city=row["city"],
                                  district=row.get("geo_district") or "未知",
                                  locality=row.get("geo_locality") or "未知",
                                  reasoning=row["reasoning"], evidence=items)
    payload = dict(visual=observations, candidates=candidates)
    return [_text(FUSION), _image(prepare_image(image)), _text(json.dumps(payload, ensure_ascii=False))]


# 诊断、重试和断点续跑使用同一组固定说明。不得回传失败回复、异常原文或任意字段名。
_RULES = {
    "invalid": "评审回复未通过校验，请核对字段、编号和证据约束",
    "empty": "未收到完整回复，请精简文字并返回完整 JSON 对象",
    "json": "JSON 不完整或语法有误，请只返回一个完整 JSON 对象",
    "missing": "缺少必填字段，可空字段也须保留键并在无值时写 null",
    "extra": "包含未定义字段，请只使用指定字段",
    "literal": "取值不在指定选项中，请使用原样的枚举值",
    "text": "文本需为 1 至 1000 字，可空字段无值时请用 null",
    "type": "字段类型或结构有误，请按指定 JSON 结构填写",
    "confidence": "confidence 必须是 0 至 1 之间的数值",
    "refs": "证据编号遗漏、重复或越界，请逐一覆盖本阶段提供的编号，每个仅一次",
    "risk_level": "拒答须填 risk_code=none 和 risk_reason=无，只有城市级可标 city 风险",
    "risk_refusal": "不可定位时 risk_code 必须为 none，risk_reason 填“无”。在 reasoning 中解释拒答依据",
    "risk_city": "仅国家时不能标 city 风险。城市证据不足写入 reasoning，只标影响国家结论的风险。无此风险时填 none 和“无”",
    "risk_reason": "标记风险后须在 risk_reason 说明具体理由",
    "no_box": "无框证据的 verdict 只能填“无法确认”",
    "quote_short": "纠正或国家线索的 quote 至少需两个文字字符，无法核实时不要纠正或引用",
    "quote_source": "quote 在同框盲读中找不到，请逐字摘录并在 reason 中保留。无法核实时不要纠正或引用",
    "quote_reason": "reason 未包含同框盲读已核实的 quote，请在说明中保留该引文",
    "selected": "selected 只能包含至多三个不同的、标为“支持”或“已纠正”的 E 框",
    "supplement": "仅两路国家均未知时可补国，限国家级，country_clue 必须入选且引文含原文国名",
    "country": "未选“补充”时 supplement_country 必须为 null",
    "refusal": "拒答须填 candidate=无、selected=[]",
    "sole_country": "拒答时 country_clue 只能指向唯一报出国家的候选且须有同框引文，否则填 null",
    "clue": "采纳 A 或 B 时 country_clue 必须为 null",
    "candidate": "定位须选有已知国家的候选和至少一个有效证据框，无依据时拒答",
    "city": "城市级须选已提供城市的候选，仅能确认国家时请选“仅国家”",
    "detail_ref": "区县或乡镇须在城市级引用 selected 中的框，否则对应引用填 null",
    "detail_value": "所选候选未提供该区县或乡镇，对应引用须填 null",
}
_FIELDS = {key for model in (Visual, Observation, Decision, Review) for key in model.model_fields}
_FIELDS.update(prefix + str(i) for prefix in ("E", "M") for i in range(1, 7))


class ReviewError(ValueError):
    def __init__(self, code, field=None):
        self.code = code if isinstance(code, str) and code in _RULES else "invalid"
        self.field = field if isinstance(field, str) and field in _FIELDS else None
        super().__init__((self.field + " · " if self.field else "") + _RULES[self.code])


def saved_error(call):
    return ReviewError(call.get("validation_code"), call.get("validation_field"))


def retry_request(content, call):
    """仅补充本阶段未通过的规则，保持图像顺序、候选及盲读隔离。"""
    note = f"上次回复未通过校验。{saved_error(call)}。请重新核对原始材料，返回完整结果，不编造证据。"
    return [_text(content[0]["text"] + "\n\n" + note), *content[1:]]


def _parse(kind, text):
    if not isinstance(text, (str, bytes, bytearray)) or not text.strip():
        raise ReviewError("empty")
    try:
        return kind.model_validate_json(text)
    except ValidationError as exc:
        issue = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        code = {"json_invalid": "json", "missing": "missing", "extra_forbidden": "extra",
                "literal_error": "literal", "value_error": "text"}.get(issue["type"], "type")
        field = issue["loc"][-1] if issue["loc"] and code != "extra" else None
        raise ReviewError(code, field) from None


def _check_refs(records, expected):
    refs = [item.ref for item in records]
    for ref in expected:
        if refs.count(ref) != 1:
            raise ReviewError("refs", ref)
    if len(refs) != len(expected):
        raise ReviewError("refs")


def parse_visual(text, mapping):
    visual = _parse(Visual, text)
    _check_refs(visual.observations, [ref for ref in mapping if ref.startswith("E")])
    return visual.model_dump()


def _literal(value):
    """只容忍大小写、全半角和空白差异，不用近似匹配来证明盲读原文。"""
    return "".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def parse_decision(text, mapping, a, b, *, visual=None, verified_text=True):
    """所有框可追溯。只有两路均无国家时，才允许从已核实原文补充国家。"""
    decision = _parse(Decision, text)
    if not 0 <= decision.confidence <= 1:
        raise ReviewError("confidence")
    if decision.risk_code != "none":
        if decision.level == "不可定位":
            raise ReviewError("risk_refusal", "risk_code")
        if decision.risk_code == "city" and decision.level != "城市级":
            raise ReviewError("risk_city", "risk_code")
        if decision.risk_reason == "无":
            raise ReviewError("risk_reason", "risk_reason")
    _check_refs(decision.reviews, mapping)
    if decision.candidate != "补充" and decision.level != "不可定位" and decision.country_clue is not None:
        raise ReviewError("clue")
    evidence = _evidence(a, b)
    observations = {o["ref"]: o["observation"] for o in (visual or {}).get("observations", [])}
    reviews, supported, quotes = [], {}, {}
    for review in decision.reviews:
        origin = mapping[review.ref]
        item = evidence[origin["source"], origin["id"]]
        if not item.get("bbox") and review.verdict != "无法确认":
            raise ReviewError("no_box", review.ref)
        reviews.append({**review.model_dump(exclude_none=True), **origin})
        if review.verdict in ("支持", "已纠正"):
            if review.verdict == "已纠正" or review.ref == decision.country_clue:
                quote = _literal(review.quote)
                if sum(ch.isalpha() for ch in quote) < 2:
                    raise ReviewError("quote_short", review.ref)
                if quote not in _literal(observations.get(review.ref)):
                    raise ReviewError("quote_source", review.ref)
                if quote not in _literal(review.reason):
                    raise ReviewError("quote_reason", review.ref)
                quotes[review.ref] = quote
            # 只替换最终展示的文字。原始描述、坐标和匿名观察分别保留供对照。
            supported[review.ref] = (dict(item, description=review.reason)
                                     if verified_text or review.verdict == "已纠正" else item)

    selected = decision.selected
    if len(selected) > 3 or len(set(selected)) != len(selected) or not set(selected) <= supported.keys():
        raise ReviewError("selected")
    country = city = "未知"
    clue = decision.country_clue
    supplement = decision.supplement_country
    known = [role for role, row in (("A", a), ("B", b)) if row["country"].casefold() not in UNKNOWN]
    if decision.candidate == "补充":
        if (known or decision.level != "仅国家" or clue not in selected or clue not in quotes
                or not supplement or supplement.casefold() in UNKNOWN or len(_literal(supplement)) < 2
                or _literal(supplement) not in quotes[clue]):
            raise ReviewError("supplement")
        country, label = supplement, "仅国家"
    elif supplement is not None:
        raise ReviewError("country")
    elif decision.level == "不可定位":
        if decision.candidate != "无" or selected:
            raise ReviewError("refusal")
        if clue is not None and (clue not in quotes or known != [mapping[clue]["source"]]):
            raise ReviewError("sole_country")
        label = "拒答"
    else:
        candidate = {"A": a, "B": b}.get(decision.candidate)
        if not candidate or candidate["country"].casefold() in UNKNOWN or not selected:
            raise ReviewError("candidate")
        country = candidate["country"]
        label = "仅国家"
        if decision.level == "城市级":
            city = candidate["city"]
            if city.casefold() in UNKNOWN:
                raise ReviewError("city")
            mixed = any(mapping[ref]["source"] != decision.candidate for ref in selected)
            label = "融合" if mixed else "采纳 " + decision.candidate
    details = {}
    for field, ref in (("district", decision.district_ref), ("locality", decision.locality_ref)):
        if ref is None:
            continue
        if decision.level != "城市级" or ref not in selected:
            raise ReviewError("detail_ref", field + "_ref")
        value = candidate.get("geo_" + field)
        if not value or value.casefold() in UNKNOWN:
            raise ReviewError("detail_value", field + "_ref")
        details[field] = value
    result = parse_result(json.dumps(dict(country=country, city=city, confidence=decision.confidence, **details,
                                          reasoning=decision.reasoning, evidence=[supported[r] for r in selected])))
    audit = dict(decision=label, candidate=decision.candidate, level=decision.level,
                 reviews=reviews, selected=selected,
                 risk_code=decision.risk_code, risk_reason=decision.risk_reason)
    for field in ("country_clue", "supplement_country", "district_ref", "locality_ref"):
        if value := getattr(decision, field):
            audit[field] = value
    return result, audit
