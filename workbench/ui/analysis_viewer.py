"""只读逐图对照。选图只按文件名关联评分、预测和原图，不写入复核或请求模型。"""

import hashlib
import json
import re
from html import escape
from pathlib import Path

from workbench.ui.i18n import st

from workbench.common.sample_images import image_identity
from workbench.location.images import (
    SUPPORTED_EXTENSIONS, crop_box, draw_boxes, encode_image, load_image, prepare_image
)
from workbench.evaluation.place_text import HITS, location, normalize, valid_prediction
from workbench.evaluation.risk import screen
from workbench.ui.places import FINE, fine_places, place_card


PAGE = 5
ALL = "全部图片"
ROLES = {"定位 A": "模型 A", "定位 B": "模型 B", "融合": "融合结论", "单模型": "定位结果"}
GROUPS = (ALL, FINE, "城市未匹配", "仅国家", "完全拒答", "城市命中", "技术失败", "缺失预测",
          "国家错误", "风险提示", "候选分歧", "疑似过度推断", "疑似过度拒答", "证据框过大",
          "依赖可移动线索", "两路命中后未报城市", "反诈专项", "典型案例")


def _read(value, default):
    try:
        data = json.loads(value) if value else default
    except (ValueError, TypeError, RecursionError):
        return default
    return data if isinstance(data, type(default)) else default


def _kind(row, match):
    if str(row.get("reasoning") or "").startswith("技术失败"):
        return "技术失败"
    if not valid_prediction(row):
        return "缺失预测"
    country, city = location(row)
    if not country:
        return "完全拒答"
    if not city:
        return "仅国家"
    if not match or match["城市匹配"] == "无标注":
        return "已报城市"
    return "城市命中" if match["城市匹配"] in HITS and match["国家匹配"] in HITS else "城市未匹配"


def _matches(report):
    matches = {}
    for item in getattr(report, "matches", []):
        if item["方案"] in ROLES:
            matches.setdefault(item["图片"], {})[item["方案"]] = item
    return matches


def _groups(index, report, matches, names):
    """评分范围跟随答案表，缺失预测照常可查；未载入答案时只描述作答情况。"""
    groups = {key: [] for key in GROUPS}
    answers = getattr(report, "answers", {})
    examples = {case.name for case in getattr(getattr(report, "errors", None), "examples", [])}
    kinds = {}
    for name in dict.fromkeys(names if names is not None else (matches or index)):
        row = index.get(name, {})
        items = matches.get(name, {})
        match = items.get("融合") or items.get("单模型") or {}
        kind = kinds[name] = _kind(row, match)
        groups[ALL].append(name)
        groups.setdefault(kind, []).append(name)
        risk = screen(row)
        for label, include in (
            (FINE, bool(fine_places(row))),
            ("国家错误", match.get("国家匹配") in ("未匹配", "别名匹配")),
            ("风险提示", risk.alerts), ("候选分歧", risk.disagreement),
            ("疑似过度推断", risk.title), ("疑似过度拒答", risk.over_refusal),
            ("证据框过大", risk.large_box), ("依赖可移动线索", risk.title == "依赖可移动线索"),
            ("两路命中后未报城市", kind in ("仅国家", "完全拒答") and risk.paired
             and all(items.get(role, {}).get("城市匹配") in HITS for role in ("定位 A", "定位 B"))),
            ("反诈专项", answers.get(name, {}).get("分组") == "反诈专项"), ("典型案例", name in examples),
        ):
            if include:
                groups[label].append(name)
    return groups, kinds


def image_groups(rows, report):
    """同一份分组供分析各标签页跳转和选图器使用。"""
    return _groups({r["image_name"]: r for r in rows}, report, _matches(report), None)[0]


def _source(source, row):
    if source is None:
        raise ValueError("没有对应原图，仍可核对文字结果。")
    data = source.read_bytes() if isinstance(source, Path) else source
    digests = {str(row[k]).strip().lower() for k in ("image_sha256", "answer_sha256") if row.get(k)}
    if digests and {image_identity(d) for d in digests} != {image_identity(hashlib.sha256(data).hexdigest())}:
        raise ValueError("同名图片内容已改变，已隐藏原图和证据框。")
    return data


def _external_images(key, batch, names):
    """外部预测的补图只在当前页面使用，重名时不替用户挑选。"""
    scope = hashlib.sha256(str(batch).encode()).hexdigest()[:16]
    popup = st.popover("补充原图", icon=":material/add_photo_alternate:", key=key + "-supplement",
                       width="stretch", on_change="rerun")
    with popup:
        if not popup.open and st.session_state.get(key + "-upload-scope") != scope:
            return {}
        st.session_state[key + "-upload-scope"] = scope
        st.caption("仅用于预览。文件名、预测或答案中的图片摘要不一致时隐藏图片。")
        files = st.file_uploader("同名原图", type=sorted(ext[1:] for ext in SUPPORTED_EXTENSIONS),
                                 accept_multiple_files=True, key=f"{key}-upload-{scope}")
        sources = {}
        for file in files or []:
            if file.name in names:
                sources[file.name] = file.getvalue() if file.name not in sources else None
        if files:
            count = sum(data is not None for data in sources.values())
            st.caption(f"匹配到 {count} 张同名图片，重名或无对应记录的图片已跳过。")
    return sources


def _pick(key, name):
    st.session_state[key + "-name"] = name
    st.session_state[key + "-zoom"] = False


def _rail(key, names, pos, kinds, sources, rows):
    start = pos // PAGE * PAGE
    end = min(start + PAGE, len(names))
    # 只保留本会话当前五张缩略图。即使文件名未变，也要先核对本次读取的内容。
    cache = st.session_state.get(key + "-cache", {})
    current, styles = {}, []
    with st.container(key=key + "-thumbs", gap="xsmall"):
        for i in range(start, end):
            name, widget = names[i], f"{key}-thumb-{i}"
            try:
                data = _source(sources.get(name), rows.get(name, {}))
                digest = hashlib.sha256(data).digest()
                if digest not in cache:
                    thumb = load_image(data)
                    thumb.thumbnail((152, 116))
                    cache[digest] = encode_image(thumb)
                current[digest] = cache[digest]
                styles.append(f'.st-key-{widget} button::before {{background-image:url("{cache[digest]}")}}')
            except (ValueError, OSError):
                pass
            safe = re.sub(r"([\\\[\]*_$~`<>])", r"\\\1", " ".join(name.split()))
            st.button(f"{safe}  \n{kinds[name]}", key=widget, width="stretch", help=safe,
                      type="primary" if i == pos else "secondary", on_click=_pick, args=(key, name))
    st.session_state[key + "-cache"] = current
    if styles:
        st.html("<style>" + "".join(styles) + "</style>")
    if len(names) > PAGE:
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap="xsmall"):
            st.button("‹", key=key + "-prev-page", help="上一组图片", disabled=not start, on_click=_pick,
                      args=(key, names[max(start - PAGE, 0)]))
            st.caption(f"{start + 1}–{end} / {len(names)}")
            st.button("›", key=key + "-next-page", help="下一组图片", disabled=end == len(names),
                      on_click=_pick, args=(key, names[min(end, len(names) - 1)]))


def _score(row):
    try:
        score = float(row["confidence"])
        if 0 <= score <= 1 and valid_prediction(row):
            return f"{score:.1%}".replace(".0%", "%")
    except (KeyError, ValueError, TypeError):
        pass
    return "—"


def _location(row):
    if not valid_prediction(row):
        return "暂无有效结果"
    if not location(row)[0]:
        return "国家和城市均未知"
    return f'{row["country"]} / {row["city"] if location(row)[1] else "城市未知"}'


def _summary(row, match, role, audit):
    kind = _kind(row, match)
    tone = {"城市命中": "", "仅国家": "country", "完全拒答": "neutral", "已报城市": "neutral"}.get(kind, "warn")
    score_label = "国家置信度" if kind == "仅国家" else "置信度"
    original = [str(row.get(k + "_original") or "") for k in ("country", "city")]
    names = " / ".join(x for x in original if normalize(x))
    show = any(normalize(x) and x != row.get(k) for x, k in zip(original, ("country", "city")))
    reference = escape(match["参考"].replace("/", " / ", 1)) if match else "未载入"
    st.html(f'<div class="av-place"><div><span class="flag {tone}">{kind}</span>'
            f'<small>{score_label}　<b>{_score(row)}</b></small></div><strong>{escape(_location(row))}</strong>'
            + (f'<small>原名 · {escape(names)}</small>' if show else "")
            + place_card(row, candidate=role in ("定位 A", "定位 B"))
            + f'<div class="av-ref"><small>标准答案</small><b>{reference}</b></div>'
            + (f'<small>{escape(match["匹配理由"])}</small>' if match else "") + '</div>')
    if role in ("定位 A", "定位 B") and row.get("model"):
        st.html(f'<small>独立预测 · {escape(str(row["model"]))}</small>')
    if kind == "技术失败" and role == "融合" and audit.get("observations"):
        st.caption("GPT 视觉盲审已完成，融合裁决未成功。")
    if row.get("reasoning"):
        title = {"技术失败": "失败原因", "完全拒答": "为何未定位", "仅国家": "为何只报国家"}.get(kind, "定位依据")
        st.html(f'<div class="av-reason"><b>{title}</b>{escape(str(row["reasoning"]))}</div>')
    if role in ("融合", "单模型"):
        risk = screen(row)
        if risk.alerts:
            why = " ".join(filter(None, (risk.reason, risk.over_refusal_reason)))
            st.html(f'<div class="consent"><b>{escape("、".join(risk.alerts))}</b>{escape(why)}</div>')


def _photo(key, row, audit, role, source, original):
    items = [i for i in _read(row.get("evidence_details"), []) if isinstance(i, dict)]
    try:
        image = prepare_image(load_image(_source(source, original)))
    except (ValueError, OSError) as exc:
        st.info(str(exc) if isinstance(exc, ValueError) else "原图无法读取，请核对文件路径。")
        image = None
    frame = st.container()
    selected = 0
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute", gap="xsmall"):
        if items:
            selected = st.segmented_control("选择证据框", list(range(len(items) + 1)),
                                            format_func=lambda i: f"框 {i}" if i else "原图",
                                            default=1, required=True, key=key + "-box", label_visibility="collapsed")
        if image is not None:
            zoom = st.session_state[key + "-zoom"]
            st.button("还原" if zoom else "放大", key=key + "-expand", on_click=st.session_state.update,
                      kwargs={key + "-zoom": not zoom}, icon=":material/zoom_out:" if zoom else ":material/zoom_in:")
    item = items[selected - 1] if selected and selected <= len(items) else {}
    if image is not None:
        display = draw_boxes(image, [dict(item, id=selected)], selected) if item else image
        frame.image(encode_image(display), width="stretch")
        if not original.get("image_sha256") and not original.get("answer_sha256"):
            st.caption("仅按文件名对应，原记录没有图片摘要。")
    if not item:
        st.caption("选择证据框可核对画面线索。" if items else "本路没有可展示的证据框。")
        return
    st.html(f'<div class="av-clue"><b>证据 {selected}</b>　{escape(str(item.get("description") or ""))}</div>')
    with st.expander("查看框坐标与核对记录", type="compact"):
        try:
            crop = crop_box(image, item.get("bbox")) if image else None
            st.text(f'左上至右下 · 千分比坐标　{item.get("bbox") or "无坐标"}')
            if crop:
                st.image(encode_image(crop), caption="证据局部 · 四周保留 15%")
        except ValueError:
            st.caption("无有效框，请查看原图。")
        refs = audit.get("selected")
        reviews = audit.get("reviews")
        for check in reviews if isinstance(reviews, list) else []:
            if not isinstance(check, dict):
                continue
            if ((role == "融合" and isinstance(refs, list) and selected <= len(refs) and check.get("ref") == refs[selected - 1])
                    or (role in ("定位 A", "定位 B") and check.get("source") == role[-1] and check.get("id") == item.get("id"))):
                st.text(f'模型核对 · {check.get("verdict")}　{check.get("reason")}')
                break


_STYLE = """<style>
[class*="st-key-av-"][class*="-pane"], [class*="st-key-av-"][class*="-rail"] {background:white;border-radius:12px}
[class*="st-key-av-"][class*="-thumbs"] button {min-height:55px;justify-content:flex-start;
  padding:5px 7px;gap:9px;border:1px solid transparent;background:#f6f9fa;color:#364e5a;text-align:left}
[class*="st-key-av-"][class*="-thumbs"] button:is([kind="primary"],:hover,:focus) {
  border-color:#1c9987;background:#e8f7f4;color:#00685b}
[class*="st-key-av-"][class*="-thumbs"] button::before {content:"";display:block;flex:0 0 27%;height:43px;
  background-color:#dfe9eb;background-position:center;background-size:cover;border-radius:6px}
[class*="st-key-av-"][class*="-thumbs"] button>div {min-width:0}
[class*="st-key-av-"][class*="-thumbs"] button p {font-size:.78rem;line-height:1.48;text-align:left;
  white-space:nowrap;text-overflow:ellipsis;overflow:hidden}
[class*="st-key-av-"][class*="-thumbs"] button p::first-line {font-weight:650;font-size:.86rem}
[class*="st-key-av-"][class*="-focus"] [data-testid="stImage"] img {max-height:315px;background:#eff4f5}
[class*="st-key-av-"][class*="-zoomed"] [data-testid="stImage"] img {max-height:74vh}
.av-header,.av-reason,.av-clue,.av-place {overflow-wrap:anywhere}
.av-place {background:#f3f8f8;padding:12px 15px;border-radius:10px}
.av-place>div,.av-header {display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}
.av-header {justify-content:flex-start;font-size:1.07rem}
.av-place small {display:block;font-size:.84rem;color:#536a74}
.av-place strong {display:block;font-size:1.28rem;margin:.35em 0}
.av-place .av-ref {border-top:1px solid #d6e2e4;padding-top:8px;margin:9px 0 4px;font-size:.94rem}
.av-reason,.av-clue {line-height:1.65;font-size:.93rem;color:#324e5a;white-space:pre-wrap}
.av-reason b {display:block;color:#122f3b;margin-bottom:4px}
.av-clue b {color:#007567}
</style>"""


def _selection(key, groups, batch, focus, group):
    state = st.session_state
    query, select = key + "-query", key + "-filter"
    if state.get(key + "-batch") != batch or focus is not None or group is not None:
        state[key + "-batch"] = batch
        state[query] = ""
        state[select] = group if group in groups and (not focus or focus in groups[group]) else ALL
        state.pop(key + "-role", None)
        _pick(key, focus)
    else:
        # 离开评估查看详情时，Streamlit 清除不在页面上的控件，单独保留检索位置。
        saved, term = state.get(key + "-search", (ALL, ""))
        state.setdefault(select, saved)
        state.setdefault(query, term)
    choices = [label for label, members in groups.items() if members or label == ALL]
    if state.get(select) not in choices:
        state[select] = ALL
    selected = st.selectbox("按首轮结果筛选", choices, key=select, label_visibility="collapsed",
                           format_func=lambda k: f"{k} · {len(groups[k])}")
    term = st.text_input("搜索文件名", placeholder="搜索文件名", icon=":material/search:",
                         key=query, label_visibility="collapsed")
    state[key + "-search"] = selected, term
    names = [name for name in groups[selected] if term.strip().casefold() in name.casefold()]
    if names and state.get(key + "-name") not in names:
        _pick(key, names[0])
    return names


def image_viewer(rows, report, sources, batch, *, key="analysis", on_detail=None,
                 names=None, focus=None, group=None):
    """返回选中文件名或 None。由别页传入一次 focus 或 group 即可重置检索条件。"""
    key = "av-" + re.sub("[^a-zA-Z0-9_-]", "-", key)
    index = {row["image_name"]: row for row in rows}
    matches = _matches(report)
    groups, kinds = _groups(index, report, matches, names)
    if not groups[ALL]:
        st.info("当前没有可对照的图片。")
        return None
    state = st.session_state
    answers = getattr(report, "answers", {})
    # 只在显示副本里加入答案摘要，同时核对两张表，不能让一方覆盖另一方的摘要。
    photos = {name: {"image_sha256": index.get(name, {}).get("image_sha256"),
                     "answer_sha256": answers.get(name, {}).get("SHA-256")} for name in groups[ALL]}
    st.html(_STYLE)
    left, right = st.columns([1, 3.65], gap="small")
    with left.container(border=True, key=key + "-rail", gap="xsmall"):
        visible = _selection(key, groups, batch, focus, group)
        if not sources and on_detail is None:
            sources = _external_images(key, batch, kinds)
        if not visible:
            right.info("未找到匹配的图片，请更换筛选条件或清空搜索。")
            right.button("查看全部图片", key=key + "-reset", on_click=state.update,
                         kwargs={key + "-query": "", key + "-filter": ALL})
            return None
        name = state[key + "-name"]
        pos = visible.index(name)
        _rail(key, visible, pos, kinds, sources, photos)
    row, results = index.get(name, {}), matches.get(name, {})
    audit = _read(row.get("fusion_audit"), {})
    models = {"融合" if audit or "融合" in results else "单模型": row}
    for letter in "AB":
        if candidate := _read(row.get("fusion_" + letter.lower()), {}):
            models["定位 " + letter] = candidate
    answer = answers.get(name, {})
    tags = dict.fromkeys(answer.get(k) for k in ("scene_type", "分组") if answer.get(k))
    with right.container(border=True, key=key + "-pane", gap="xsmall"):
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute", gap="xsmall"):
            pills = "".join(f'<span class="flag neutral">{escape(t)}</span>' for t in tags)
            st.html(f'<div class="av-header"><b>{escape(name)}</b>{pills}</div>', width="content")
            with st.container(horizontal=True, width="content", gap="xsmall", vertical_alignment="center"):
                st.button("上一张", key=key + "-prev", disabled=not pos, on_click=_pick, args=(key, visible[pos - 1]))
                st.caption(f"{pos + 1} / {len(visible)}")
                st.button("下一张", key=key + "-next", disabled=pos + 1 == len(visible), on_click=_pick,
                          args=(key, visible[min(pos + 1, len(visible) - 1)]))
        zoom = state.get(key + "-zoom", False)
        photo, details = (st.container(), st.container()) if zoom else st.columns([1.24, 1])
        role = next(iter(models))
        if len(models) > 1:
            role = details.segmented_control("选择对照结果", list(models), default=role, required=True,
                                             format_func=ROLES.get, key=key + "-role", label_visibility="collapsed")
        if state.get(key + "-photo") != (name, role):
            state[key + "-photo"] = name, role
            state.pop(key + "-box", None)
        with photo.container(key=key + ("-zoomed" if zoom else "-focus"), gap="xsmall"):
            _photo(key, models[role], audit, role, sources.get(name), photos[name])
        with details:
            _summary(models[role], results.get(role), role, audit)
            if on_detail and name in index:
                st.button("打开完整详情", key=key + "-detail", type="tertiary",
                          icon=":material/open_in_new:", on_click=on_detail, args=(list(index).index(name),))
        if len(models) > 1:
            with st.expander("对照本图的三路预测", type="compact"):
                show_fine = any(fine_places(model) for model in models.values())
                st.dataframe([{"结果": ROLES[k], "国家 / 城市": _location(models[k]),
                               **({"进一步线索": " · ".join(v for _, v in fine_places(models[k]).values()) or "—"}
                                  if show_fine else {}), "置信度": _score(models[k]),
                               "评分": _kind(models[k], results.get(k))} for k in ROLES if k in models],
                             hide_index=True, width="stretch")
                if audit.get("decision"):
                    st.html(f'<small>融合处理 · {escape(str(audit["decision"]))}。上方整批成绩按融合结论统计。</small>')
    return name
