"""统一地名写法、比对首轮结果。此模块只读取已给定的匹配结论，不调用模型。"""

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from opencc import OpenCC


@lru_cache(maxsize=1)
def _converter():
    return OpenCC("t2s")


def simplified(value: str) -> str:
    """只统一文字写法。避免 OpenCC 在空字符处截断异常输入。"""
    return value if value.isascii() or "\0" in value else _converter().convert(value)


# 仅允许明确的同义名称，避免模糊匹配把邻近城市或同名地点算对。
COUNTRIES = {
    "china": "中国", "中华人民共和国": "中国", "日本国": "日本", "japan": "日本",
    "south korea": "韩国", "republic of korea": "韩国", "大韩民国": "韩国",
    "thailand": "泰国", "myanmar": "缅甸", "burma": "缅甸", "laos": "老挝",
    "philippines": "菲律宾", "vietnam": "越南", "viet nam": "越南",
    "malaysia": "马来西亚", "cambodia": "柬埔寨", "singapore": "新加坡",
    "indonesia": "印度尼西亚", "印尼": "印度尼西亚", "india": "印度",
    "united states": "美国", "usa": "美国", "united kingdom": "英国",
    "germany": "德国", "france": "法国", "australia": "澳大利亚", "canada": "加拿大",
}
CITIES = {
    "中国": {"hong kong": "香港", "香港特别行政区": "香港", "taipei": "台北",
           "beijing": "北京", "shanghai": "上海"},
    "泰国": {"bangkok": "曼谷", "chiang mai": "清迈"},
    "缅甸": {"myawaddy": "妙瓦底", "yangon": "仰光"},
    "菲律宾": {"manila": "马尼拉"}, "越南": {"hanoi": "河内", "hà nội": "河内"},
    "马来西亚": {"kuala lumpur": "吉隆坡"}, "韩国": {"seoul": "首尔"},
    "日本": {"tokyo": "东京", "东京都": "东京"},
    "柬埔寨": {"siem reap": "暹粒", "phnom penh": "金边"},
    "德国": {"berlin": "柏林", "munich": "慕尼黑", "münchen": "慕尼黑"},
    "英国": {"london": "伦敦"}, "法国": {"paris": "巴黎", "lyon": "里昂"},
}


def normalize(value):
    text = simplified(unicodedata.normalize("NFKC", value)).casefold()
    text = " ".join(text.split())
    return "" if text in {"", "未知", "unknown", "n/a", "无法定位", "无法判断", "不确定", "null", "-"} else text


def location(row, prefix=""):
    """先匹配国家，再使用该国的城市别名。空值不能算作正确定位。"""
    country = normalize(row.get(prefix + "country") or "")
    country = COUNTRIES.get(country, country)
    city = normalize(row.get(prefix + "city") or "")
    if len(city) > 2 and city.endswith("市"):
        city = city[:-1]
    return country, CITIES.get(country, {}).get(city, city)


def aliases(row, field):
    """只读取本条预测显式给出的两个备选译名，保留顺序。"""
    primary = normalize(row.get(field) or "")
    if not primary:
        return []
    try:
        names = json.loads(row.get(field + "_aliases") or "[]")
    except (TypeError, ValueError, RecursionError):
        return []
    if not isinstance(names, list) or len(names) > 2:
        return []
    seen = {primary}
    result = []
    for name in names:
        value = normalize(name) if isinstance(name, str) else ""
        if value and value not in seen:
            result.append(name.strip())
            seen.add(value)
    return result


def _other_names(row, field):
    names = aliases(row, field)
    original = row.get(field + "_original")
    if isinstance(original, str) and normalize(original):
        names.append(original)
    return names


def _matches(row, country, city, expected, target):
    """国家命中后才核对同国城市。原名、译名仅用于辅助统计，不给未知地点补答案。"""
    if not row:
        return "缺失预测", "缺失预测"
    if (row.get("reasoning") or "").startswith("技术失败"):
        return "技术失败", "技术失败"
    if not expected:
        return "无标注", "无标注"
    if not country:
        status = "拒答" if valid_prediction(row) else "缺失预测"
        return status, status if target else "无标注"
    if country == expected:
        nation = "直接匹配"
    elif country in COUNTRIES.values() and expected in COUNTRIES.values():
        # 已归一到两个明确不同的国家时，即使别名写错也不能跨国计分。
        nation = "未匹配"
    elif any(location({"country": name})[0] == expected for name in _other_names(row, "country")):
        nation = "别名匹配"
    else:
        nation = "未匹配"

    if not target:
        return nation, "无标注"
    if not city:
        return nation, "拒答" if valid_prediction(row) else "缺失预测"
    if nation == "未匹配":
        return nation, "未匹配"
    if nation == "直接匹配" and city == target:
        return nation, "直接匹配"
    names = [row["city"], *_other_names(row, "city")]
    hit = any(location({"country": expected, "city": name})[1] == target for name in names)
    return nation, "别名匹配" if hit else "未匹配"


def valid_prediction(row):
    """空单元格、技术故障和缺少国家的单独城市都不算主动拒答。"""
    if (row.get("reasoning") or "").startswith("技术失败"):
        return False
    if not all((row.get(field) or "").strip() for field in ("country", "city")):
        return False
    country, city = location(row)
    return bool(country or not city)


def is_refusal(row):
    """只报国家或两级均未知。与审核状态、增强结果无关。"""
    return valid_prediction(row) and not normalize(row["city"])


HITS = {"直接匹配", "智能匹配"}
PlacePair = (tuple[str, str, str, str]
             | tuple[str, str, str, str, str, str, tuple[str, ...], tuple[str, ...]])


def _hints(row, field):
    """只提供本次作答的名称。重复、异常及过长的辅助字段不进入请求或缓存键。"""
    primary = normalize(row[field])
    original = row.get(field + "_original")
    if (not isinstance(original, str) or len(original) > 100 or not original.isprintable()
            or normalize(original) in ("", primary)):
        original = ""
    names = tuple(name for name in aliases(row, field)
                  if len(name) <= 100 and name.isprintable() and normalize(name) != normalize(original))
    return original.strip(), names


def _with_hints(pair, row) -> PlacePair:
    country, countries = _hints(row, "country")
    city, cities = _hints(row, "city") if pair[1] else ("", ())
    hints = country, city, countries, cities
    return pair + hints if any(hints) else pair


@dataclass(frozen=True)
class Match:
    country: str
    city: str
    reason: str
    pair: PlacePair | None = None

    @property
    def country_ok(self):
        return self.country in HITS

    @property
    def city_ok(self):
        return self.country_ok and self.city in HITS


def region_name(name, countries):
    """翻译和评分共用。府、岛也可能是城市本名，需结合所属国家判断。"""
    return (name.endswith(("省", "自治区", "自治州", "自治县", "群岛"))
            or (name.endswith("府") and bool(countries & {"泰国", "泰王国", "thailand", "ประเทศไทย"}))
            or (name.endswith("岛") and bool(countries & {"印度尼西亚", "印尼", "indonesia"})))


def _level_conflict(left, right, countries):
    """同名省、岛等与城市分开。无法辨明层级时留给模型核对。"""
    if not left or not right or left == right:
        return False
    if any(left == right + s or right == left + s for s in ("岛", "省", "府", "州", "县", "区", "镇", "乡")):
        return True

    def region(name):
        # “景德镇市”等城市本名含有行政区字样，判层级前保留原始市级后缀。
        return region_name(name, countries) or bool(re.search(
            r"(?:乡|镇|县|(?<!特别行政)区|\b(?:township|county|district|province|prefecture|island))$", name))

    return region(left) != region(right)


def _direct_reason(values):
    left, right = values[:2], values[2:]
    if left == right:
        return "国家和城市名称一致。"
    reasons = []
    if any(simplified(v) != v for v in values):
        reasons.append("繁简统一")
    if left[1].endswith("市") != right[1].endswith("市"):
        reasons.append("去掉市级后缀")
    return ("、".join(reasons) or "本地名称归一化") + "后，国家和城市匹配。"


def match_location(row, answer, *, smart=None):
    """按主名称计分，只对有依据的差异请求核对。原名和备选译名仅供参考。"""
    country, city = location(row)
    expected, target = location(answer)
    nation, place = _matches(row, country, city, expected, target)
    if nation in {"缺失预测", "技术失败", "无标注", "拒答"}:
        return Match(nation, place, {"缺失预测": "缺少有效预测。", "技术失败": "技术失败，未取得有效预测。",
                                     "无标注": "缺少国家标注。", "拒答": "未报出国家和城市。"}[nation])
    if country != expected and country in COUNTRIES.values() and expected in COUNTRIES.values():
        return Match(nation, place, "国家不同，城市不计命中。")
    values = tuple((r.get(k) or "").strip() for r in (row, answer) for k in ("country", "city"))
    if place == "直接匹配":
        return Match(nation, place, _direct_reason(values))
    skip = ""
    if not target:
        skip = "城市无标注。"
    elif not city:
        skip = "未报出城市。"
    elif _level_conflict(normalize(values[1]), normalize(values[3]), {country, expected}):
        skip = "地名层级不同，城市不计命中。"
    if skip and nation == "直接匹配":
        return Match(nation, place, "国家匹配。" + skip)
    if not valid_prediction(row):
        return Match(nation, place, "预测字段不完整，只按本地规则核对。")
    # 只核对国家时，两侧城市均置空，避免用参考城市替模型补答。
    pair = (values[0], "", values[2], "") if skip else values
    if any(len(v) > 100 or (v and not v.isprintable()) for v in pair):
        return Match(nation, place, "名称过长或包含控制字符，只按本地规则核对。")
    pair = _with_hints(pair, row)
    if smart is None:
        reason = "国家主名称未匹配。" if nation != "直接匹配" else "国家匹配，城市主名称未匹配。"
        if "别名匹配" in (nation, place):
            reason += "原名或别名命中仅供参考。"
        return Match(nation, place, reason + skip, pair)
    decision = smart["decisions"].get(pair)
    if not decision:
        return Match(nation, place, "智能核对未完成，沿用本地结果。" + skip, pair)
    # 本地已确认的国家不降级。城市需要同时明确确认国家和城市。
    if decision["country"] == "相同":
        if nation != "直接匹配":
            nation = "智能匹配"
        if not skip and decision["city"] == "相同":
            place = "智能匹配"
    elif nation == "直接匹配":
        return Match(nation, place, "智能判断与本地国家匹配冲突，沿用本地结果。", pair)
    return Match(nation, place, decision["reason"] + skip, pair)
