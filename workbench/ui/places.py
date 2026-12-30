"""各视图共用地名显示规则。候选线索不补入融合结论。"""

from html import escape

from workbench.evaluation.place_text import normalize


FINE = "有进一步定位线索"


def translation_display(row, *, role="预测", warnings=None):
    """旧表中三路提示共用一格。只展示本路的问题，不修改历史状态。"""
    status = row.get("translation_status")
    if warnings is None:
        warnings = row.get("translation_warning") or ""
    notes = []
    for note in warnings.split("。"):
        if not note:
            continue
        if note.startswith(role + "的"):
            notes.append(note[len(role) + 1:].replace("乡镇或街道", "具体地点"))
        elif role == "预测" and not note.startswith(("候选 A的", "候选 B的")):
            notes.append(note)
    if (status in ("部分失败", "具体地点保留原名") and len(notes) == 1
            and notes[0].startswith(("具体地点译名", "具体地点未能翻译", "具体地点未确认"))):
        return "具体地点保留原名", ""
    return status, "".join(note + "。" for note in notes)


def original_names(row, prefix="", keys=("country", "city")):
    """只在译名与原文有差异时另起一行。旧批次不会猜测原名。"""
    names = []
    changed = False
    for key in keys:
        original = row.get(prefix + key + "_original") or ""
        if normalize(original):
            names.append(original)
            changed |= normalize(original) != normalize(row.get(prefix + key) or "")
    return f'<small class="original-names">原名 · {escape(" / ".join(names))}</small>' if changed else ""


def fine_places(row, prefix=""):
    city = normalize(row.get(prefix + "city") or "")
    if not city or str(row.get(prefix + "reasoning") or "").startswith("技术失败"):
        return {}
    seen, fields = {city}, {}
    for key, label in (("geo_district", "区县"), ("geo_locality", "具体地点")):
        name = str(row.get(prefix + key) or "").strip()
        value = normalize(name)
        if value and value not in seen:
            fields[key] = (label, name)
            seen.add(value)
    return fields


def place_hint(row, prefix=""):
    fields = fine_places(row, prefix)
    if not fields:
        return ""
    names = " · ".join(name for _, name in fields.values())
    return (f'<small class="place-hint">可能位于{escape(names)}</small>'
            + original_names(row, prefix, fields))


def place_card(row, *, candidate=False):
    fields = fine_places(row)
    if not fields:
        return ""
    title = "候选线索" if candidate else "进一步定位线索"
    values = "".join(f'<span>{label}　<b>{escape(name)}</b></span>' for label, name in fields.values())
    return (f'<section class="fine-place"><header>{title} · 供核查，不计分</header>'
            + values + original_names(row, keys=fields) + '</section>')
