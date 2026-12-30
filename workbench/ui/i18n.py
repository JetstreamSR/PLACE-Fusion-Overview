"""Localize the Streamlit view while preserving widget values and model records.

Catalog keys are the Chinese labels or templates with {} slots. Example:
"已保存 {} 张" -> "{} images saved". Rendering never invokes a model.
"""
from functools import wraps
from html import escape, unescape
import re

import streamlit as _st

from .app_en import MESSAGES as APP
from .analysis_en import MESSAGES as ANALYSIS
from .common_en import MESSAGES as COMMON
from .demo_en import MESSAGES as DEMO


def english():
    return _st.session_state.get("ui_language", "en") == "en"


def toggle_language():
    _st.session_state.ui_language = "zh" if english() else "en"
    _st.session_state.pop("confirm_request", None)


_MESSAGES = {**APP, **ANALYSIS, **COMMON}
_CJK = re.compile(r"[\u3400-\u9fff]")
_SEPARATORS = ("\n", "　·　", " · ", "　　", "　", " / ", "、", " → ")
# Match the most specific templates first. Use bounded string searches rather
# than regular expressions with multiple greedy wildcards on user-provided text.
_PATTERNS = []
for key, value in _MESSAGES.items():
    if "{}" in key:
        parts = key.split("{}")
        if any(parts):
            _PATTERNS.append((parts, max(parts, key=len), value))
_PATTERNS.sort(key=lambda item: -sum(map(len, item[0])))


def _captures(text, parts):
    left, right = len(parts[0]), len(text) - len(parts[-1])
    if left > right or not text.startswith(parts[0]) or not text.endswith(parts[-1]):
        return None
    result = []
    for marker in parts[1:-1]:
        pos = text.find(marker, left, right)
        if pos < 0:
            return None
        result.append(text[left:pos])
        left = pos + len(marker)
    return result + [text[left:right]]


def _translate(text, depth=0):
    if not isinstance(text, str) or not _CJK.search(text):
        return text
    if text in DEMO:
        state = _st.session_state
        path = state.get("path")
        if state.get("page") == "V9 示例" or (path and path.parent.name == "demo-v9"
                                           and not state.get("external_scoring")):
            return DEMO[text]
    if text in _MESSAGES and "{}" not in text:
        return _MESSAGES[text]
    if depth >= 6 or ("/" not in text and re.fullmatch(r"[^\n]+\.(?:jpe?g|png|avif|bmp|heic|heif|tiff?|webp)", text, re.I)
                      and not any(sep in text for sep in (" ", "·", "　"))):
        return text

    def translate(part):
        return _translate(part, depth + 1)

    if "\n" in text:
        return "\n".join(map(translate, text.split("\n")))
    if len(text) > 16384:
        return text

    stripped = text.strip()
    if stripped != text:
        return text.replace(stripped, translate(stripped), 1)
    numbered = re.fullmatch(r"(.+?) (\d+)", text)
    if numbered and numbered[1] in _MESSAGES:
        return _MESSAGES[numbered[1]] + " " + numbered[2]
    for parts, anchor, translation in _PATTERNS:
        if anchor in text and (values := _captures(text, parts)) is not None:
            result = translation.format(*(translate(value).replace("、", ", ") for value in values))
            return re.sub(r"(?<![\d.])1 (image|result|record|request|pair|case|box)e?s\b", r"1 \1", result)
    if text.startswith("**") and text.endswith("**"):
        return "**" + translate(text[2:-2]) + "**"
    for sep in _SEPARATORS:
        if sep in text:
            items = text.split(sep)
            rendered = list(map(translate, items))
            if rendered != items:
                return {"、": ", ", "　": "  ", "　·　": " · "}.get(sep, sep).join(rendered)
    if "。" in text:
        sentences = re.findall(r"[^。]+。?", text)
        if len(sentences) > 1:
            rendered = list(map(translate, sentences))
            if rendered != sentences:
                return " ".join(rendered)
        elif text.endswith("。") and text[:-1] in _MESSAGES:
            return _MESSAGES[text[:-1]].rstrip(".") + "."
    return text


def tr(text):
    return _translate(text) if english() else text


def _markup(body):
    if not isinstance(body, str) or body.lstrip().startswith(("<script", "<style")):
        return body

    def node(text):
        if text == "、":
            return ", "
        if not _CJK.search(text):
            return text
        original = unescape(text)
        localized = _translate(original)
        return text if original == localized else escape(localized)

    # Only visible text and accessible labels. Never translate tag names, CSS,
    # binary data URLs, filenames in links or script contents.
    parts = re.split(r"(<[^>]+>)", body)
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = re.sub(r'((?:title|aria-label|data-label)=")([^"]*)"',
                              lambda m: m[1] + node(m[2]) + '"', part)
        else:
            parts[i] = node(part)
    return "".join(parts)


def _display_data(data):
    """Return a translated copy of table rows or a Vega-Lite spec."""
    if isinstance(data, list):
        return [_display_data(item) for item in data]
    if isinstance(data, dict):
        return {_translate(k): _display_data(v) for k, v in data.items()}
    if isinstance(data, str):
        if data.count("/") == 1 and data not in _MESSAGES:
            left, right = data.split("/")
            if left.strip() in DEMO or right.strip() in DEMO or "未知" in (left.strip(), right.strip()):
                return _translate(left) + "/" + _translate(right)
        return _translate(data)
    return data


def _tab_changed(key, display_key, originals):
    _st.session_state[key] = originals[_st.session_state[display_key]]


def _tabs(labels, options):
    # Streamlit persists the rendered tab label. Keep a distinct, stable page
    # name for navigation callbacks so changing languages preserves the tab.
    rendered = [tr(label) for label in labels]
    key = options["key"]
    display_key = key + "-label"
    active = _st.session_state.get(key, labels[0])
    if active not in labels:
        active = labels[0]
    _st.session_state[key] = active
    if _st.session_state.get(display_key) != tr(active):
        _st.session_state[display_key] = tr(active)
    options.update(key=display_key, on_change=_tab_changed,
                   args=(key, display_key, dict(zip(rendered, labels))))
    return rendered


_CONTAINERS = {"container", "columns", "tabs", "empty", "expander", "popover", "form", "progress"}
_CHOICES = {"radio", "selectbox", "multiselect", "segmented_control"}
_LABELS = _CHOICES | {"button", "caption", "checkbox", "code", "download_button", "error",
                     "expander", "file_uploader", "form_submit_button", "header", "info",
                     "markdown", "popover", "slider", "spinner", "subheader", "success", "text",
                     "text_area", "text_input", "title", "toggle", "warning", "write", "TextColumn"}


class _View:
    """Wrap only presentation calls. Session state, callbacks and files pass through."""

    def __init__(self, target):
        self._target = target

    def __enter__(self):
        self._target.__enter__()
        return self

    def __exit__(self, *exc):
        return self._target.__exit__(*exc)

    def __getattr__(self, name):
        render = getattr(self._target, name)
        if name == "column_config":
            return _View(render)
        if name not in _CONTAINERS | _LABELS | {"html", "image", "dataframe", "vega_lite_chart", "set_page_config"}:
            return render

        @wraps(render)
        def show(*args, **options):
            args = list(args)
            if name == "tabs":
                args[0] = _tabs(args[0], options)
            elif english() and options.get("key") != "switch-language":
                if name in _LABELS and args:
                    args[0] = _translate(args[0])
                elif name == "html":
                    args[0] = _markup(args[0])
                elif name in ("dataframe", "vega_lite_chart"):
                    args[0] = _display_data(args[0])
                    for field in ("column_config", "column_order"):
                        if field in options:
                            options[field] = _display_data(options[field])
                if name in _CHOICES:
                    formatter = options.get("format_func") or str
                    options["format_func"] = lambda item: _translate(formatter(item))
                for field in ("label", "page_title", "placeholder", "help", "text", "caption", "captions"):
                    if field in options:
                        value = options[field]
                        options[field] = list(map(_translate, value)) if isinstance(value, list) else _translate(value)
            result = render(*args, **options)
            if name in ("tabs", "columns"):
                return tuple(_View(column) for column in result)
            return _View(result) if name in _CONTAINERS else result

        return show


st = _View(_st)
