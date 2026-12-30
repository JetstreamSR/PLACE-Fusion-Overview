"""本地审核工作台。可直接在 PyCharm 中运行本文件。"""

import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import BadZipFile

from workbench.ui.i18n import st, tr, english, toggle_language
from streamlit.runtime.scriptrunner import get_script_run_ctx

from workbench import STYLESHEET
from workbench.ui import history_demo, run_monitor
from workbench.common.sample_images import same_image
from workbench.ui.confirmation import confirm_request
from workbench.evaluation.audit import saved_review
from workbench.ui.audit_controls import audit_panel
from workbench.ui.places import FINE, fine_places, original_names, place_hint, place_card, translation_display
from workbench.evaluation import smart_match
from workbench.ui.analysis_viewer import image_groups, image_viewer
from workbench.evaluation.error_report import FUSION_NOTE, fusion_summary
from workbench.evaluation.calibration import FIT_STATUS, read_metadata, split_summary
from workbench.ui.calibration_ui import calibration_tools, prediction_options, status_text
from workbench.evaluation.error_analyst import settings as analysis_settings
from workbench.ui.error_ui import GPT_LABELS, backend_choice, codex_notice, codex_ready, error_panel
from evaluate import (REVIEW_OPTIONS, aliases, evaluate_report, location, evidence_counts, evidence_summary, is_refusal,
                      normalize, read_tables, refusal_report, read_prediction_rows, screening_summary, screening_text,
                      valid_prediction)
from workbench.location.fusion import failed_candidates, fusion_settings, model_label
from workbench.location.images import (
    SUPPORTED_EXTENSIONS, crop_box, draw_boxes, encode_image, enhance, list_images, load_image, prepare_image
)
from workbench.location.judge import gpt_settings
from workbench.evaluation.place_text import HITS
from predict import now, restore, retry, review_reasons, route_review, save_results, translation_config, workbook_bytes
from workbench.common.run_history import (
    can_retranslate, create_retranslation_run, continue_run, create_repair_run, create_review_repair_run,
    failed_review, create_run, file_hash,
    is_running, list_runs, preview_result_reuse, read_run, run_lock, version_label
)
from workbench.evaluation.risk import screen
from workbench.common.token_usage import gpt_label, token_summary, token_report
from workbench.location.vlm import (
    KIMI_HIGH, KIMI_PRO, V6_VERSION, ConfigurationError, model_settings, prompt_version, single_models
)

# 直接运行时启动服务。Streamlit 加载页面和交互重跑时已有运行上下文。
if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    script = Path(__file__).resolve()
    os.chdir(script.parent)
    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", str(script),
        "--server.headless=false", *sys.argv[1:],
    ])

st.set_page_config(page_title="图像定位 · 反诈审核", page_icon=":material/location_on:", layout="wide")
state = st.session_state
RUNS = Path(__file__).resolve().parent / "runs"
IMPORT, RESULTS, ANALYSIS = ("导入图片", "定位结果", "结果评估")
SCORES, ERRORS, RISKS, CALIBRATION = ("准确率与逐图对照", "错误案例分析", "可定位性与风险", "置信度校准")
REVIEW, HISTORY, SETTINGS, DETAIL = "人工审核", "历史运行", "设置", "定位详情"
PROGRESS, LIVE_DETAIL = "正在定位", "已保存图片详情"
EXPORT = "导出 Excel"
PAGE_SIZE = 5
RISK, DISAGREE = "只看风险", "候选分歧"
INFERENCE, OVER_REFUSAL, LARGE_BOX = "疑似过度推断", "疑似过度拒答", "证据框过大"
OUTCOMES = ["已定位到城市", "仅定位到国家", "证据不足", "技术失败"]
BLIND = "拒答盲审"
FUSION = "多模型融合"
COMPARISON = "融合对比"
# 定位候选与融合评审独立版本化。历史记录按保存的评审摘要显示。
JUDGE_LABELS = {"a5aa7274330a": "初版", "5b1235aadbbe": "V5",
                "a518d2c426ad": "V6", "46b30a93e3d7": "V7", "d01c9e6f0ff6": "V8",
                "e2b4e29622f6": "V9"}
SLIDERS = {"brightness": "亮度", "contrast": "对比度", "sharpness": "锐化"}


def show_preview(image, *, width="content", caption=None):
    """随页面发送预览图，避免浏览器另行请求临时媒体地址。"""
    st.image(encode_image(prepare_image(image)), width=width, caption=caption)


st.html(STYLESHEET)


def go(page, scope=None, idx=None):
    """切换视图，撤销未确认的请求。"""
    state.pop("confirm_request", None)
    origin = state.get("page", IMPORT)
    if page == SETTINGS and origin != SETTINGS:
        state.before_settings = origin
    state.page = page
    state.pop("next_index", None)
    state.pop("notice", None)
    if page == RESULTS and scope:
        state.update(result_filter=scope, result_start=0)
    elif page == history_demo.DEMO and origin in (HISTORY, IMPORT):
        # Start with the terminal sign, which has a verifiable evidence box.
        state["demo-tabs"] = SCORES
        state.demo_pick = (None, "148.jpg")
        state.pop("demo-local", None)
    elif page == DETAIL and idx is not None:
        state.detail_index = idx
        state.detail_pick = idx
        state.detail_origin = scope or RESULTS
    elif page == REVIEW:
        if origin != SETTINGS:
            state.review_origin = origin if origin in (DETAIL, ANALYSIS) else RESULTS
        if not scope:
            scope = RISK if any(screen(row).alerts for row in state.rows) else (
                "待处理" if any(map(pending, state.rows)) else "全部")
        state.scope = scope
        if idx is not None:
            state.next_index = idx
    elif page == ANALYSIS:
        if origin != SETTINGS:
            state.external_scoring = scope == "external"
        if origin not in (DETAIL, SETTINGS, REVIEW) or scope:
            state.report_tab = scope if scope in (ERRORS, CALIBRATION) else SCORES
            state.evaluation_tabs = state.report_tab
        state.setdefault("match_batch", True)
    elif page == EXPORT and origin != SETTINGS:
        state.export_origin = origin if origin in (DETAIL, ANALYSIS) else RESULTS


def heading(title, description, action=False):
    if action:
        main, side = st.columns([4, 1], vertical_alignment="center")
    else:
        main, side = st.container(), None
    main.title(title)
    main.caption(description)
    return side


def export_page():
    """导出范围始终为整批原始预测，预览与实际下载共用同一个选项。"""
    rows = state.rows
    origin = state.get("export_origin", RESULTS)
    st.button("返回" + origin, type="tertiary", icon=":material/arrow_back:", on_click=go, args=(origin,))
    heading(EXPORT, f"导出全部 {len(rows)} 张的模型预测。筛选和人工复核不改变标准结果。")
    with st.container(key="export", border=True):
        choice = st.radio("选择导出内容", ["完整记录 · 保存与恢复", "标准五列 · 提交结果"],
                          horizontal=True, width="stretch", label_visibility="collapsed")
        standard = choice.startswith("标准五列")
        filename = "predictions.xlsx" if standard else "results.xlsx"
        st.caption("仅含文件名、国家、城市、置信度和定位依据，可用于评估，不能恢复复核记录。" if standard else
                   "保留标准五列、地名原文和别名、证据框、候选、用量及人工意见，可配合原图恢复记录。")
        sample = rows[0]
        columns = "image_name　country　city　confidence　reasoning"
        if not standard:
            columns += "　country_original　city_original　…"
        with st.container(key="file-preview"):
            st.write(f"**{filename} · {len(rows)} 条**")
            st.caption(columns)
            reason = sample["reasoning"]
            excerpt = reason[:64] + ("…" if len(reason) > 64 else "")
            st.text("　".join(str(sample.get(k) or "") for k in ("image_name", "country", "city"))
                    + f"　{sample['confidence']:.2f}　{excerpt}")
        # 点击下载时才生成副本，避免覆盖旧批次或因后续编辑改变此时的内容。
        snapshot = [r.copy() for r in rows]
        with st.container(horizontal=True):
            st.download_button("下载 Excel", lambda: workbook_bytes(snapshot, standard_only=standard), filename,
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               icon=":material/download:", type="primary", on_click="ignore")
            st.button("取消", type="tertiary", on_click=go, args=(origin,))


def navigate(label, options, key, format_func=str):
    """下拉选择和前后按钮共用同一个选中值。"""
    if state.get(key) not in options:
        state[key] = options[0]
    pos = options.index(state[key])
    prev, picker, following = st.columns([1, 2.4, 1], gap="small", vertical_alignment="center")
    prev.button("上一张", key=key + "-prev",
                disabled=pos == 0, width="stretch",
                on_click=state.update, kwargs={key: options[max(0, pos - 1)]})
    selected = picker.selectbox(label, options, key=key, format_func=format_func,
                                label_visibility="collapsed")
    following.button("下一张", key=key + "-next",
                     disabled=pos == len(options) - 1, width="stretch",
                     on_click=state.update, kwargs={key: options[min(len(options) - 1, pos + 1)]})
    return selected


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def pending(row):
    return row["review_status"] in ("待审核", "暂缓")


def unfinished_blind(run):
    queue = [row for row in run.rows if is_refusal(row)]
    # 沿用的盲审意见不代表用户选择在新批次中开启盲审。
    inherited = set(run.plan.get("result_reuse", {}).get("blind_reviewed", []))
    started = run.plan.get("blind_first") or any(
        r.get("blind_level") and r["image_name"] not in inherited for r in queue)
    return started and any(not r.get("blind_level") for r in queue)


def is_fusion(run):
    # 下载后重新导入的工作簿可能没有原批次清单。
    return bool(run.plan.get("fusion") or (run.rows and run.rows[0].get("fusion_audit")))


def token_table(rows, title):
    """当前图片、已完成进度和整批结果共用同一统计口径。"""
    columns = ("用途", "模型", "输入 Token", "输出 Token")
    header = "".join(f'<th scope="col">{name}</th>' for name in columns)
    body = []
    for model in token_summary(rows):
        cells = "".join(f"<td>{escape(model[name])}</td>" for name in columns)
        body.append(f"<tr>{cells}</tr>")
    return (f'<div class="token-usage"><table><caption>{escape(title)}</caption>'
            f'<thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def place_label(row, prefix=""):
    primary = f"{row[prefix + 'country']} / {row[prefix + 'city']}"
    return escape(primary) + original_names(row, prefix)


def translation_info(row, prefix="", *, role="预测", warnings=None):
    """译名只用于展示与匹配，不改写定位依据；兼容没有翻译记录的批次。"""
    if prefix:
        row = {key.removeprefix(prefix): value for key, value in row.items() if key.startswith(prefix)}
    parts = []
    for key, label in (("country", "国家"), ("city", "城市")):
        values = aliases(row, key)
        if values:
            parts.append(f"{label}别名 · {'、'.join(values)}")
    if parts:
        st.text("　".join(parts))
    status, warning = translation_display(row, role=role, warnings=warnings)
    if status:
        model = row.get("translation_model")
        seconds = row.get("translation_seconds")
        details = [f"地名翻译 · {status}"]
        if model and (status != "无需翻译" or seconds):
            backend = row.get("translation_backend")
            details.append(gpt_label(model, row.get("translation_effort"), backend) if backend else model)
        if isinstance(seconds, (int, float)) and seconds > 0:
            details.append(f"含候选共 {seconds:.2f} 秒" if row.get("fusion_audit") else f"{seconds:.2f} 秒")
        st.caption("　·　".join(details))
    if warning:
        st.warning(warning)


def open_progress(folder):
    """打开已有任务只切换视图。保留之前看过的完整批次，防止写入运行中的工作簿。"""
    state.progress_folder = folder
    state.progress_start = 0
    go(PROGRESS)


def open_saved_image(name):
    state.live_pick = name
    go(LIVE_DETAIL)


def pause_batch(folder):
    if is_running(folder):
        (folder / ".pause").touch()
    go(HISTORY)


def saved_images(run):
    """工作簿按原图顺序写回，刚处理的图片在进度页排在历史结果前。"""
    targets = (run.plan.get("repair") or {}).get("targets", {})
    rows = list(reversed(run.rows))
    if targets:
        rows.sort(key=lambda row: row["image_name"] not in targets)
    elif reuse := run.plan.get("result_reuse"):
        rows.sort(key=lambda row: row["image_name"] in reuse["matches"])
    return {row["image_name"]: row for row in rows}


def saved_list(run, sources):
    rows = saved_images(run)
    label, hint = st.columns([1, 1.25], vertical_alignment="center")
    label.subheader(f"已保存的结果 · {len(rows)} 张")
    count = sum(bool(fine_places(r)) for r in rows.values())
    hint.caption((f"{count} 张有进一步定位线索。 " if count else "") + "查看详情时，后台会继续定位。")
    if not rows:
        st.caption("首张图片保存后会在这里显示结果。")
        return
    names = list(rows)
    start = min(state.progress_start, (len(rows) - 1) // PAGE_SIZE * PAGE_SIZE)
    stop = min(start + PAGE_SIZE, len(rows))
    widths = [7, 1.2]
    with st.container(key="saved-list", border=True, gap="small"):
        head, action = st.columns(widths, vertical_alignment="center")
        labels = ("原图", "首轮定位", "置信度", "耗时")
        titles = "".join(f"<span>{label}</span>" for label in labels)
        head.html(f'<div class="live-cells live-head">{titles}</div>')
        action.caption("操作")
        for name in names[start:stop]:
            row = rows[name]
            photo, place, score = result_summary(row, sources)
            failed = row["reasoning"].startswith("技术失败")
            if not failed and score != "—":
                score = f'<span class="meter"><i style="width:{row["confidence"]:.0%}"></i></span>' + score
            if row.get("fusion_audit") and not failed and not failed_candidates(row):
                place += f'<small>{escape(json.loads(row["fusion_audit"])["decision"])}</small>'
            cells = (photo, place, score, f'{row["seconds"] or 0:.1f} 秒')
            body = "".join(f'<div data-label="{label}">{v}</div>' for label, v in zip(labels, cells))
            with st.container(key=f"saved-{row['image_sha256'][:12]}-{name}"):
                info, show = st.columns(widths, vertical_alignment="center")
                info.html(f'<div class="live-cells">{body}</div>')
                show.button("查看详情", key=f"read-saved-{run.folder.name}-{name}", width="stretch",
                            on_click=open_saved_image, args=(name,))
        if len(rows) > PAGE_SIZE:
            note, prev, after = st.columns([4, 1, 1], vertical_alignment="center")
            note.caption(f"第 {start+1}–{stop} 张，共 {len(rows)} 张")
            for column, label, offset in ((prev, "上一页", start-PAGE_SIZE), (after, "下一页", stop)):
                column.button(label, width="stretch", disabled=not 0 <= offset < len(rows),
                              on_click=state.update, kwargs={"progress_start": offset})
    st.html(token_table(run.rows, "已保存图片的 Token 用量"))


@st.fragment(run_every=1)
def live_status(folder, count, total, *, name=None, fusion=False, translation=False, compact=False):
    """只刷新计时与实时提示。每次成功落盘才重读工作簿、原图和详情列表。"""
    latest = json.loads((folder / "progress.json").read_text("utf-8"))
    if latest["completed"] > count or not run_monitor.active(folder):
        st.rerun()
    current = run_monitor.snapshot(folder)
    elapsed = ""
    if current:
        now = time.monotonic()
        elapsed = f"本张耗时 {duration(now-current.current)}　总耗时 {duration(now-current.started)}"
    status = "正在暂停" if (folder / ".pause").exists() else "后台定位中"
    if compact:
        st.caption(f"● {status}　·　已保存 {count} / {total} 张　{elapsed}")
        return
    if not name:
        message = "预测结果已隐藏" if count < total else "正在完成保存"
        st.progress(count / total, text=f"已保存 {count} / {total} 张　·　{message}　{elapsed}")
        return
    # 没有实时事件时仍可看磁盘进度，不推测其他进程正在执行的步骤。
    stage, detail, steps = "正在定位", "", ""
    if current and current.name == name:
        stage = current.stage.replace("视觉盲审", "核对证据框")
        detail = current.detail
        labels = ["读取原图", "双模型定位", "核对证据框", "融合裁决"] if fusion else ["读取原图", "清除元数据", "模型定位"]
        if translation:
            labels.append("地名翻译")
        labels.append("保存结果")
        if stage in ("正在保存结果", "已保存"):
            index = len(labels) - 1
        elif stage.startswith("读取"):
            index = 0
        elif stage == "正在解码与清除元数据":
            index = 1
        else:
            index = next((i for i, label in enumerate(labels) if stage.startswith(label)), 1 if fusion else 2)
        steps = "".join(f'<span class="done">✓ {label}</span>' if i < index else
                        f'<span class="current">{label}</span>' if i == index else f'<span>{label}</span>'
                        for i, label in enumerate(labels))
    clue = place_card(current.place) if current and current.name == name and getattr(current, "place", None) else ""
    basis = f'<div class="readout"><b>定位依据</b><p>{escape(detail)}</p></div>' if detail else ""
    st.html(f"""
    <section class="run-panel" aria-label="批量定位进度">
      <div class="run-line"><b>●　{escape(stage)}</b><span>第 {count+1} / {total} 张</span></div>
      <strong>{escape(name)}</strong>
      <div class="track"><div style="width:{100 * count / total}%"></div></div>
      <div class="run-line"><span>已保存 {count} / {total} 张</span><b>{count / total:.0%}</b></div>
      <div class="steps">{steps}</div>{clue}{basis}
      <div class="run-line live-time">{elapsed or "按已保存的结果自动更新"}</div>
    </section>""")


def progress_page():
    folder = state.progress_folder
    active = run_monitor.active(folder)
    run = read_run(folder)
    if not active:
        if run.remaining:
            go(HISTORY)
        else:
            state.pending = ("blind" if run.plan.get("blind_first") else "results", folder, None)
        st.rerun()
    plan, done = run.plan, len(run.rows)
    versions = "定位 " + version_label(plan["prompt_version"])
    if plan.get("fusion"):
        versions += " · 评审 " + JUDGE_LABELS.get(plan["fusion"].get("version"), "自定义")
    pause = heading(PROGRESS, f"{versions}　·　{plan['model']}　·　{folder.name}", True)
    waiting = (folder / ".pause").exists()
    pause.button("正在暂停" if waiting else "本张完成后暂停", on_click=pause_batch, args=(folder,),
                 disabled=waiting or not run.remaining or not is_running(folder), width="stretch")
    if repair := plan.get("repair"):
        st.caption(f"补跑 {len(repair['targets'])} 张，另有 {plan['total'] - len(repair['targets'])} 张沿用原结果。")
    elif reuse := plan.get("result_reuse"):
        count = len(reuse["matches"])
        st.caption(f"已完整复用 {count} 张，本批新处理 {plan['total'] - count} 张。进度包含复用结果。")
    if fitting := plan.get("fit_names"):
        st.caption(f"拟合组 {len(fitting)} 张保留原分，校准只用于验证组 {plan['total'] - len(fitting)} 张。")
    if plan.get("blind_first") or not run.remaining:
        live_status(folder, done, plan["total"])
        return
    sources = run.sources()
    names = {row["image_name"] for row in run.rows}
    name = next(n for n in sources if n not in names)
    with st.container(key="live-preview", border=True):
        photo, panel = st.columns([1, 1.12], vertical_alignment="center", gap="medium")
        with photo:
            try:
                image = load_image(original_bytes(sources, dict(image_name=name, image_sha256=plan["images"][name]["sha256"])))
                image.thumbnail((950, 580))
                show_preview(image, width="stretch")
            except ValueError:
                st.caption("当前原图无法预览，已保存的记录仍可查看。")
        with panel:
            live_status(folder, done, plan["total"], name=name, fusion=bool(plan.get("fusion")),
                        translation=bool(plan.get("translation")))
    saved_list(run, sources)


def outcome(row):
    if (row.get("reasoning") or "").startswith("技术失败"):
        return "技术失败"
    if not valid_prediction(row):
        return None  # 外部表的空单元格或孤立城市不算技术失败或主动拒答。
    country, city = location(row)
    return OUTCOMES[0] if city else OUTCOMES[1] if country else OUTCOMES[2]


def distribution(rows):
    counts = Counter(map(outcome, rows))
    return [counts[label] for label in OUTCOMES]


def outcome_chart(rows, *, stacked=False):
    counts = distribution(rows)
    if invalid := len(rows) - sum(counts):
        st.caption(f"另有 {invalid} 张的国家或城市字段缺失或无效，未列入下方四类。")
    bars = "".join(f'<span class="color-{i}" style="flex:{n}"></span>' for i, n in enumerate(counts) if n)
    cards = "".join(f"""<div><small><i class="color-{i}"></i>{label}</small><b>{n} <em>张</em></b></div>"""
                    for i, (label, n) in enumerate(zip(OUTCOMES, counts)))
    if stacked:
        st.html(f'<div class="segments">{bars}</div><div class="outcomes">{cards}</div>')
    else:
        st.html(f'<div class="outcomes cards">{cards}</div>')


def evidence_progress(rows):
    counts = Counter()
    for row in rows:
        counts.update(evidence_counts(row))
    if counts:
        st.caption("首轮证据审核 · " + evidence_summary(counts))


def result_groups(rows):
    """所有筛选、分页和详情使用原始行号，不改变工作簿顺序。"""
    groups = {label: [] for label in ("全部", *OUTCOMES, FINE, RISK, DISAGREE, INFERENCE, OVER_REFUSAL, LARGE_BOX, "未定位到城市")}
    for i, row in enumerate(rows):
        groups["全部"].append(i)
        if label := outcome(row):
            groups[label].append(i)
        if fine_places(row):
            groups[FINE].append(i)
        if is_refusal(row):
            groups["未定位到城市"].append(i)
        risk = screen(row)
        if risk.alerts:
            groups[RISK].append(i)
        if risk.title:
            groups[INFERENCE].append(i)
        if risk.over_refusal:
            groups[OVER_REFUSAL].append(i)
        if risk.large_box:
            groups[LARGE_BOX].append(i)
        if risk.disagreement:
            groups[DISAGREE].append(i)
    return groups


def result_photo(row, sources=None):
    try:
        thumb = load_image(original_bytes(state.sources if sources is None else sources, row))
        thumb.thumbnail((148, 104))
        return f'<img alt="" src="{encode_image(thumb)}">'
    except (OSError, ValueError):
        return '<span class="missing">缺图</span>'


def result_summary(row, sources=None):
    level = outcome(row)
    if level == OUTCOMES[0]:
        place = place_label(row) + place_hint(row)
    elif level == OUTCOMES[1]:
        place = f'<span class="flag country">{escape(row["country"])} · 仅国家</span>'
        place += original_names(row, keys=("country",)) + place_hint(row)
    else:
        place = f'<span class="flag neutral">{level or "无有效结果"}</span>'
    status, _ = translation_display(row)
    if status in ("失败", "部分失败"):
        place += f'<small class="translation-error">翻译{status} · 保留原名</small>'
    elif status == "具体地点保留原名":
        place += '<small class="original-names">具体地点保留原名</small>'
    if row.get("fusion_audit"):
        audit = json.loads(row["fusion_audit"])
        if failed := failed_candidates(row):
            label = "两路均失败" if len(failed) == 2 else ("A 失败，沿用 B" if "a" in failed else "B 失败，沿用 A")
            place += f'<small class="translation-error">{label}</small>'
        elif audit.get("carried_from") and not audit.get("retranslated"):
            label = "拟合组 · 保留原分" if (read_metadata(row) or {}).get("status") == FIT_STATUS else "完整复用"
            place += f'<small class="place-hint">{label}</small>'
        elif audit.get("repair_roles"):
            roles = "、".join("评审" if role == "judge" else role.upper() for role in audit["repair_roles"])
            place += f'<small class="place-hint">已补跑{escape(roles)}</small>'
    score = f"{row['confidence']:.0%}" if level in OUTCOMES[:2] else "—"
    if score != "—" and row.get("calibration") and read_metadata(row)["status"] == "已校准":
        score += f"<small>原 {row['raw_confidence']:.0%}</small>"
    return (f'<div class="with-photo">{result_photo(row, sources)}<b>{escape(row["image_name"])}</b></div>',
            place, score)


def filters(groups, choice):
    tabs, more = st.columns([5, 1.25], vertical_alignment="center")
    primary = ("全部", *OUTCOMES, FINE) if groups[FINE] else ("全部", *OUTCOMES)
    with tabs.container(horizontal=True, gap="small", key="filters"):
        for label in primary:
            st.button(f"{label} {len(groups[label])}", type="primary" if label == choice else "secondary",
                      on_click=go, args=(RESULTS, label), disabled=not groups[label])
    with more.popover("更多筛选" if choice in primary else choice, icon=":material/filter_list:", width="stretch"):
        if choice not in primary:
            st.button("显示全部", on_click=go, args=(RESULTS, "全部"), width="stretch")
        st.button(RISK, on_click=go, args=(RESULTS, RISK), disabled=not groups[RISK], width="stretch")
        for label in (INFERENCE, OVER_REFUSAL, LARGE_BOX, DISAGREE, "未定位到城市"):
            if groups[label]:
                st.button(f"{label} {len(groups[label])}", on_click=go,
                          args=(RESULTS, label), width="stretch")
        st.caption("各筛选条件可重叠。模型有分歧不代表最终结果有误。")


def results_list(rows, indices):
    start = min(state.get("result_start", 0), max(0, (len(indices) - 1) // PAGE_SIZE * PAGE_SIZE))
    stop = min(start + PAGE_SIZE, len(indices))
    labels = ("图片", "定位结果", "置信度")
    widths = [5.4, 3.65, 1.1]
    header, note, _ = st.columns(widths, vertical_alignment="center")
    titles = "".join(f"<span>{name}</span>" for name in labels)
    header.html(f'<div class="table-head">{titles}</div>')
    note.html('<div class="action-head">主要依据</div>')
    for i in indices[start:stop]:
        row = rows[i]
        with st.container(key=f"entry-{i}"):
            info, explanation, link = st.columns(widths, vertical_alignment="center")
            cells = "".join(f'<div data-label="{label}">{value}</div>'
                            for label, value in zip(labels, result_summary(row)))
            info.html(f'<div class="ledger">{cells}</div>')
            with explanation.container(gap=None):
                alerts = screen(row).alerts
                if alerts:
                    st.button(alerts[0], key=f"risk-{i}", help=" · ".join(alerts),
                              on_click=go, args=(DETAIL, RESULTS, i))
                st.html(f'<div class="excerpt">{escape(row["reasoning"])}</div>')
            link.button("查看依据", key=f"inspect-{i}", type="tertiary", icon=":material/chevron_right:",
                        icon_position="right", on_click=go, args=(DETAIL, RESULTS, i))
    if not indices:
        st.caption("此筛选条件下暂无图片。")
        return
    with st.container(key="pager"):
        text, prev, after = st.columns([5, 1, 1], vertical_alignment="center")
        text.caption(f"第 {start + 1}–{stop} 张，共 {len(indices)} 张")
        prev.button("上一页", disabled=start == 0, on_click=state.update,
                    kwargs={"result_start": max(0, start - PAGE_SIZE)}, width="stretch")
        after.button("下一页", disabled=stop == len(indices), on_click=state.update,
                     kwargs={"result_start": stop}, width="stretch")


def batch_info():
    first = state.rows[0]
    version = first["prompt_version"]
    mode = "融合 · " if first.get("fusion_audit") else ""
    models = list(dict.fromkeys(row["model"] for row in state.rows))
    info = f"{state.started_at}　·　{mode}{' / '.join(models)}　·　定位 {version_label(version)}（{version}）"
    if mode:
        labels = dict.fromkeys(JUDGE_LABELS.get(json.loads(r["fusion_audit"]).get("version"), "自定义") for r in state.rows)
        info += "　·　评审 " + " / ".join(labels)
    if split := split_summary(state.rows):
        info += "　·　" + split
    elif first.get("calibration"):
        count = sum(read_metadata(r)["status"] == "已校准" for r in state.rows)
        info += f"　·　已校准 {count}/{len(state.rows)} 张"
    return info


def validation_log(row):
    """只展示保存的阶段和校验摘要，老记录不推测具体失败原因。"""
    try:
        audit = json.loads(row.get("fusion_audit") or "{}")
        calls = audit.get("calls") or []
        if not any(c.get("invalid") or c.get("pending") for c in calls):
            return
    except (TypeError, ValueError, AttributeError):
        return
    stages = {"visual": "视觉盲审", "decision": "融合裁决"}
    with st.expander("查看评审调用与校验记录", icon=":material/troubleshoot:"):
        for c in calls:
            stage = stages.get(c.get("stage"), "评审")
            attempt = "重试" if c.get("format_retry") else "首次"
            cause = c.get("validation_error") or "未通过校验，旧记录未保存具体原因"
            result = "调用中断，未取得校验结果" if c.get("pending") else cause if c.get("invalid") else "通过"
            st.text(f"{stage} · {attempt}　{result}　·　输出 {c.get('output_tokens') or '—'} Token")
        st.caption("已沿用两路候选时，评审重试不会重新调用 A、B。")


def review_repair_panel(rows, folder):
    failures = {r["image_name"]: r for r in rows if failed_review(r)}
    if not failures:
        return
    with st.expander(f"补跑评审 · {len(failures)} 张　保留 A、B 的独立预测", icon=":material/replay:"):
        names = st.multiselect("评审失败图片", list(failures), default=list(failures),
                               key="review-repair-" + folder.name)
        if not names:
            st.caption("至少选择一张评审失败的图片。")
            return
        for name in names:
            st.text(f"{name}　{failures[name]['reasoning']}")
        config = read_run(folder).plan.get("fusion")
        if not config:
            st.info("缺少原始配置。请从历史运行打开带批次清单的原始结果。")
            return
        backend = config.get("backend", "api")
        channel = GPT_LABELS[backend]
        st.caption(f"沿用原批次的{channel}、模型和提示词。其余 {len(rows)-len(names)} 张直接保留。"
                   "完成后自动合并到新批次，原记录仍可查看。")
        request_notice(f"仅重评 {len(names)} 张，不调用 A、B",
                       "向 OpenAI 发送去除元数据的全图、局部图及匿名候选，重新盲审、裁决并按需翻译。"
                       + ("使用订阅额度。" if backend == "codex" else "可能产生 API 费用。"))
        ready = backend == "codex" or bool(os.getenv("OPENAI_API_KEY", "").strip())
        if not ready and backend == "api":
            st.caption("未配置 OPENAI_API_KEY。")
        payload = dict(names=names, expected_hash=state.file_version)
        queue_request("仅补跑评审并合并", backend, "review-repair", folder, payload, disabled=not ready)


def repair_panel(rows):
    if not rows[0].get("fusion_audit"):
        return
    folder = state.path.parent
    review_repair_panel(rows, folder)
    failures = {row["image_name"]: issues for row in rows if (issues := failed_candidates(row))}
    audits = [json.loads(r["fusion_audit"]) for r in rows]
    repaired = [a for a in audits if a.get("repair_roles") and not a.get("carried_from")]
    if repaired:
        action = "仅补跑评审，复用 A、B，已合并" if all(a["repair_roles"] == ["judge"] for a in repaired) else "本批补跑"
        st.caption(f"{action} {len(repaired)} 张，沿用 {len(rows) - len(repaired)} 张。原批次与人工意见已保留。"
                   + ("含不同评审配置，评估时请分开解读。" if len({r["model"] for r in rows}) > 1 else ""))
    elif all(a.get("retranslated") for a in audits):
        st.caption("本批仅重译地名，复用原定位和评审。定位用量只计本次翻译，原始定位报告保留在原批次。")
    elif carried := sum(bool(a.get("carried_from")) for a in audits):
        st.caption(f"完整复用 {carried} 张，新处理 {len(rows) - carried} 张。耗时和 Token 只计本批新增用量。")
    if not failures:
        return
    single = sum(len(f) == 1 for f in failures.values())
    parts = [f"{n} 张{label}" for n, label in ((single, "仅有单路结果"), (len(failures) - single, "两路均失败")) if n]
    title = "补跑失败模型　·　" + "，".join(parts)
    with st.expander(title, icon=":material/replay:"):
        select, run = st.columns([1.15, 1], gap="medium")
        with select:
            options = list(failures)
            names = st.multiselect("补跑图片", options, default=options, key="repair-images-" + folder.name)
            if not names:
                st.caption("请至少选择一张失败图片。")
                return
            details = []
            for row in rows:
                name = row["image_name"]
                if name not in names:
                    continue
                for k, reason in failures[name].items():
                    candidate = json.loads(row["fusion_" + k])
                    if reason == "接口调用失败 (OpenAITimeoutError)":
                        reason = "请求超时"
                    elif reason == "接口调用失败 (400)":
                        reason = "HTTP 400，旧记录未保留原因"
                    details.append({"图片": name, "失败模型": k.upper(), "网络重试": candidate.get("network_retries"),
                                    "失败原因": reason})
            st.dataframe(details, hide_index=True, width="stretch")
            st.caption("只补失败的模型，成功候选直接复用。结果另存为完整新批次，原批次不变。")
        with run:
            backend = backend_choice(batch="repair-" + folder.name, purpose="补跑的评审和翻译")
            if not backend:
                return
            try:
                fusion_settings(backend)
            except ConfigurationError as exc:
                st.warning(str(exc))
                return
            billing_notice(backend, FUSION, rows[0]["prompt_version"])
            counts = Counter(k.upper() for name in names for k in failures[name])
            calls = "、".join(f"{k} {n} 张" for k, n in sorted(counts.items()))
            request_notice(f"补跑 {calls}", "百炼处理所选图片。两路均有效时向 OpenAI 发送全图、局部图和匿名候选评审。"
                           "按需向同一 GPT 发送地名文本翻译。")
            if rows[0].get("calibration"):
                st.caption("校准参数不适用于新评审配置时，新批次统一使用原始置信度。")
            keys = ["DASHSCOPE_API_KEY"] + (["OPENAI_API_KEY"] if backend == "api" else [])
            missing = [key for key in keys if not os.getenv(key, "").strip()]
            if missing:
                st.caption("未配置 " + "、".join(missing) + "。")
            payload = dict(names=names, gpt_backend=backend, expected_hash=state.file_version)
            queue_request("开始补跑", backend, "repair", folder, payload, disabled=bool(missing))


def retranslation_panel(rows):
    if not (state.path.parent / "progress.json").is_file() or not can_retranslate(rows):
        return
    folder = state.path.parent
    with st.popover("只重跑翻译", icon=":material/translate:"):
        st.caption(f"整批 {len(rows)} 张另存为新批次。沿用定位、评审、证据和置信度。")
        backend = backend_choice(batch="translate-" + folder.name, purpose="地名翻译",
                                 label="翻译调用方式")
        if not backend:
            return
        config = translation_config(rows[0]["prompt_version"], backend)
        if not config["translation_model"] or (backend == "api" and not os.getenv("OPENAI_API_KEY", "").strip()):
            st.caption("使用 API 重译需配置 JUDGE_MODEL 和 OPENAI_API_KEY。")
            return
        st.caption(gpt_label(config["translation_model"], config["translation_effort"], backend))
        charge = "消耗订阅额度" if backend == "codex" else "产生 API 费用"
        st.caption(f"只发送最终结论和 A、B 候选的地名原文，可能{charge}。译名和别名可能变化，请重新评估新批次。")
        queue_request("开始重译并另存", backend, "retranslate", folder,
                      dict(expected_hash=state.file_version, config=config))


def overview():
    rows = state.rows
    groups = result_groups(rows)
    choice = state.get("result_filter", "全部")
    seconds = state.get("batch_seconds", sum(row["seconds"] or 0 for row in rows))
    title, assess, errors, calibrate, export = st.columns([2.7, 1.35, 1.5, 1.5, 1.3], vertical_alignment="center")
    failures = len(groups["技术失败"])
    with title.container(key="finished"):
        st.title("定位完成" if not failures else "处理结束")
        st.caption(f"{len(rows)} 张　·　耗时 {duration(seconds)}　·　已自动保存")
    assess.button("评估准确率", key="to-report", on_click=go, args=(ANALYSIS,), width="stretch",
                  icon=":material/bar_chart:", help="用标准答案核对这批模型预测。")
    errors.button(ERRORS, key="to-errors", on_click=go, args=(ANALYSIS, ERRORS), width="stretch",
                  icon=":material/fact_check:", help="用标准答案分析未命中、拒答和异常，可导出独立报告。")
    calibrate.button(CALIBRATION, key="to-calibration", on_click=go, args=(ANALYSIS, CALIBRATION),
                     width="stretch", icon=":material/balance:", help="用标准答案检查分数，或为新图生成校准参数。")
    export.button(EXPORT, type="primary", on_click=go, args=(EXPORT,), width="stretch", icon=":material/download:")
    st.caption("评估默认在本机完成。智能地名匹配需单独确认。")
    if failures:
        st.warning(f"{failures} 张技术失败，未得到定位结果。可筛选「技术失败」查看原因。")
    repair_panel(rows)
    risks = groups[RISK]
    records = {row["image_name"]: row for row in rows}
    audit_root = state.path.parent / "ai_review"
    audit = saved_review(audit_root, records)
    with st.container(key="optional-review", border=True):
        note, action, extra = st.columns([4.3, 1.4, 1.65], vertical_alignment="center")
        expanded = state.get("open_audit") == state.path
        label = "查看 AI 审核结果" if audit else "AI 辅助审核"
        extra.button("收起 AI 辅助审核" if expanded else label,
                     icon=":material/fact_check:", width="stretch", on_click=state.update,
                     kwargs={"open_audit": None if expanded else state.path},
                     help="查看已保存的审核或选择审核范围。打开面板不会调用模型。")
        summary = f"<b>待抽查 {sum(map(pending, rows))} 张</b>　"
        if risks:
            summary += f"<b>风险提示 {len(risks)} 张</b>两项可重叠。 "
            if len(risks) == 1:
                risk = screen(rows[risks[0]])
                summary += (escape(risk.over_refusal_reason) if risk.over_refusal else
                            escape("、".join(risk.alerts)) + "。")
        note.html(f'<div class="optional">{summary}可跳过复核，直接评估或导出。</div>')
        action.button("人工复核（可选）", type="tertiary", on_click=go, args=(REVIEW,),
                      icon=":material/edit_note:")
    if expanded:
        with st.container(border=True):
            audit_panel(audit_root, records, state.sources, key="result-" + state.path.parent.name,
                        overview=True)
    if len(state.sources) < len(rows):
        st.warning("部分原图未找到。可在导入图片中重新选择原图并载入下载的工作簿。")
    with st.container(key="list", border=True, gap=None):
        filters(groups, choice)
        results_list(rows, groups[choice])
    retranslation_panel(rows)
    with st.expander("运行详情", icon=":material/info:", type="compact"):
        st.caption(batch_info())
        st.caption(f"自动保存至 runs/{state.path.parent.name}/{state.path.name}")
        st.html(token_table(rows, "本批 Token 用量"))
        evidence_progress(rows)
        if (state.path.parent / "diagnostics").is_dir():
            st.caption(f"接口异常摘要和格式校验失败的回复原文保存在本机 runs/{state.path.parent.name}/diagnostics/，请勿分享。")


def choose_folder():
    script = f"""
    try
        activate
        return POSIX path of (choose folder with prompt "{tr('选择原始图片文件夹')}")
    on error number -128
        return ""
    end try
    """
    try:
        result = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True,
                                text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        st.warning("无法打开系统选择器，请粘贴文件夹路径。")
        return
    selected = result.stdout.rstrip("\n")
    if selected:
        state.folder_path = selected
        state.read_selected = True


def local_images():
    if "folder_path" not in state:
        state.folder_path = state.get("last_folder", "")
    choose, read = st.columns(2)
    choose.button("选择文件夹", icon=":material/folder_open:", on_click=choose_folder,
                  width="stretch", type="secondary" if state.get("local_files") else "primary",
                  disabled=sys.platform != "darwin")
    path = st.text_input("图片文件夹路径", key="folder_path", label_visibility="collapsed",
                            placeholder="也可以粘贴本机文件夹路径，再点「读取图片」")
    scan = read.button("读取图片", width="stretch")
    if state.pop("read_selected", False) or scan:
        state.pop("local_files", None)
        folder = Path(path).expanduser()
        if not path.strip() or not folder.is_dir():
            st.warning("请指定可访问的图片文件夹。")
            return {}
        files, skipped = [], []
        for root, _, _ in os.walk(folder, onerror=raise_folder_error):
            files.extend(list_images(root, skipped))
        state.skipped = skipped
        state.last_folder = path
        state.local_files = sorted(files, key=lambda p: p.name)
    if path != state.get("last_folder") or "local_files" not in state:
        return {}
    files = state.local_files
    if state.get("skipped"):
        with st.expander(f"已跳过 {len(state.skipped)} 张不支持的图片"):
            st.text("、".join(state.skipped))
    if not files:
        st.info("此文件夹内没有支持的图片。")
    return image_sources(files)


def raise_folder_error(error):
    raise error


def image_sources(files):
    sources = {}
    for file in files:
        name = file.name
        if name in sources:
            raise ValueError(f"有多张图片名为 {name}，请先重命名或单独选择图片。")
        sources[name] = file if isinstance(file, Path) else file.getvalue()
    return sources


def original_bytes(sources, row):
    source = sources.get(row["image_name"])
    try:
        data = source.read_bytes() if isinstance(source, Path) else source
    except OSError:
        data = None
    if data is None or not same_image(hashlib.sha256(data).hexdigest(), row["image_sha256"]):
        raise ValueError(f"缺少原图或内容已改变：{row['image_name']}，请恢复原图后再审核。")
    return data


def preview_strip(sources):
    names = list(sources)
    selected = navigate("预览文件", names, "preview_name")
    position = names.index(selected)
    try:
        notices = []
        with st.container(key="full-preview"):
            show_preview(load_image(sources[selected], notices), width="stretch")
        for notice in notices:
            st.warning(notice)
    except (OSError, ValueError) as exc:
        st.warning(str(exc))
    st.caption(f"原图预览　{position + 1} / {len(names)}　·　{selected}")
    if len(names) == 1:
        return
    # 限制为相邻五张小图，避免把整个目录读进页面。样式中只使用序号和本机编码的 JPEG。
    start = max(0, min(position - 2, len(names) - 5))
    styles = []
    with st.container(key="thumbnails"):
        slots = st.columns(5, gap="small")
        for i, (slot, name) in enumerate(zip(slots, names[start:start + 5]), start):
            try:
                thumb = load_image(sources[name])
                thumb.thumbnail((220, 144))
                styles.append(f'.st-key-thumbnails .st-key-pick{i} button {{background-image:url("{encode_image(thumb)}")}}')
            except (OSError, ValueError):
                pass
            slot.button(str(i + 1), key=f"pick{i}", help=f"预览 {name}", width="stretch",
                        type="primary" if i == position else "secondary",
                        on_click=state.update, kwargs={"preview_name": name})
    if styles:
        st.html("<style>" + "".join(styles) + "</style>")


def request_notice(summary, detail):
    """只在会把图片发送到模型的操作旁标明费用及数据去向。"""
    st.html(f'<div class="consent"><b>{escape(summary)} · 可能产生费用</b><span>{escape(detail)}</span></div>')


def request_key(action, *scope):
    data = json.dumps(scope, sort_keys=True, default=str).encode()
    return action + "-" + hashlib.sha256(data).hexdigest()


def queue_request(label, backend, action, target, payload=None, *, disabled=False, scope=None):
    """批次操作只在确认后进入执行队列。仅预览时连 CLI 登录检查也不运行。"""
    def submit():
        if backend != "codex" or codex_ready():
            state.pending = (action, target, payload)

    key = request_key(action, backend, scope if scope is not None else target, payload)
    confirm_request(label, key=key, backend=backend, disabled=disabled, width="stretch", on_confirm=submit)


def resume_control(label, run):
    fusion, translation = run.plan.get("fusion"), run.plan.get("translation") or {}
    backend = fusion.get("backend", "api") if fusion else translation.get("translation_backend") or "dashscope"
    queue_request(label, backend, "resume", run.folder, scope=(run.folder, run.remaining, fusion, translation))


def strength(effort):
    return f" · {str(effort).capitalize()}" if effort else ""


def saved_translation_notice(record):
    """根据保存的配置提示数据去向。早期翻译记录没有 GPT 通道。"""
    if not record.get("translation_model"):
        return ""
    backend = record.get("translation_backend")
    if not backend:
        return "地名文本按需发送给百炼翻译。"
    if backend not in GPT_LABELS:
        return "无法识别原翻译通道，请核对批次记录。"
    billing = "使用 ChatGPT 订阅额度" if backend == "codex" else "按用量计费"
    level = strength(record.get("translation_effort"))
    return f"地名翻译沿用原批次的 {GPT_LABELS[backend]}{level}，仅向 OpenAI 发送地名文本，{billing}。"


def resume_notice(run):
    """续跑始终使用原清单。尚未引入后端字段的旧融合批次使用 API。"""
    translation = run.plan.get("translation") or {}
    if config := run.plan.get("fusion"):
        backend = config.get("backend", "api")
        billing = codex_notice(config) if backend == "codex" else f"{config['judge']} 按 API 用量计费。"
        review_only = (run.plan.get("repair") or {}).get("review_only")
        usage = "继续复用 A、B，仅补跑评审，不调用百炼。" if review_only else "百炼另计。"
        detail = f"沿用原批次的 {GPT_LABELS[backend]}。{billing}{usage}"
        if translation:
            detail += ("地名翻译" + strength(translation.get("translation_effort")) + "，沿用该 GPT。"
                       if translation.get("translation_backend") == backend
                       else saved_translation_notice(translation))
    else:
        detail = "只向百炼发送未完成的图片。" + saved_translation_notice(translation)
    if run.plan["model"] == KIMI_PRO or KIMI_PRO in (run.plan.get("fusion") or {}).values():
        detail += "本批 Kimi 沿用原默认强度 max。要使用 high，请新建批次。"
    request_notice(f"续跑剩余 {run.remaining} 张", detail)


def last_task(records):
    if not records:
        return
    latest = records[0]
    plan, folder = latest.plan, latest.folder
    with st.container(border=True, key="latest"):
        info, action = st.columns([4, 1], vertical_alignment="center")
        info.subheader("继续上次任务")
        stamp = plan["started_at"][:19].replace("T", " ")
        mode = FUSION if is_fusion(latest) else "单模型"
        info.caption(f"{stamp}　·　{mode} {version_label(plan['prompt_version'])}　·　已保存 {len(latest.rows)} / {plan['total']} 张")
        if latest.remaining:
            if run_monitor.active(folder):
                action.button("查看进度", on_click=open_progress, args=(folder,), type="primary", width="stretch")
                return
            label, target = "断点续跑", "resume"
            with info:
                resume_notice(latest)
        elif unfinished_blind(latest):
            label, target = "继续盲审", "blind"
        else:
            label, target = "打开结果", "results"
        if target == "resume":
            with action:
                resume_control(label, latest)
        else:
            action.button(label, width="stretch", on_click=state.update, kwargs={"pending": (target, folder, None)})


def complete_result_options(records, sources, profile, backend):
    st.caption("扩充图片集时使用。匹配的图片沿用定位、评审和翻译结果，保留人工意见，不再发送。")
    options = {"请选择已完成的融合批次": None}
    for run in records:
        config = run.plan.get("fusion")
        if not config or run.remaining:
            continue
        judge = JUDGE_LABELS.get(config.get("version"), "自定义")
        channel = "本机 Codex CLI" if config["backend"] == "codex" else "OpenAI API"
        kimi = {KIMI_HIGH: " · Kimi high", KIMI_PRO: " · Kimi 默认 max"}.get(config["b"], "")
        options[f"{len(run.rows)} 张 · 评审 {judge}{kimi} · {channel} · {run.folder.name}"] = run
    pick = st.selectbox("来源批次", list(options), key="reuse_source", disabled=len(options) == 1)
    if len(options) == 1:
        st.info("暂无可选批次，请先完成一次融合定位。")
    if not options[pick] or profile is False:
        return None
    try:
        preview = preview_result_reuse(sources, options[pick], calibration=profile, gpt_backend=backend)
    except (OSError, ValueError) as exc:
        st.warning(f"暂不能启动。{exc}")
        return None
    st.markdown(f"共 {preview.total} 张　·　**可完整复用 {len(preview.matches)} 张**　·　"
                f"**待运行 {preview.remaining} 张**　·　配置不一致 {len(preview.mismatched)} 张")
    source = options[pick].plan
    if preview.matches and source.get("translation") != translation_config(source["prompt_version"], backend):
        st.caption("完整复用沿用原批次翻译版本，新图片也使用相同规则。")
    if preview.fitting:
        n = len(preview.fitting)
        st.caption(f"拟合组 {n} 张沿用原分，验证组 {preview.total - n} 张按作答层级校准。"
                   "定位准确率统计全批，校准对比仅统计验证组。")
    if preview.mismatched:
        st.warning("配置不一致的图片将重新运行。请核对两路模型、提示词、GPT 通道、推理强度、翻译和校准设置。")
    if preview.unusable:
        st.caption(f"另有 {len(preview.unusable)} 张历史结果无法唯一匹配、失败或降级，已计入待运行。")
    with st.expander("核对复用和待运行的图片", type="compact"):
        for label, names in (("完整复用", preview.matches), ("配置不一致", preview.mismatched),
                             ("无法沿用", preview.unusable),
                             ("新图片", [n for n in sources if n not in preview.matches
                                       and n not in preview.mismatched and n not in preview.unusable])):
            if names:
                st.text(f"{label}（{len(names)} 张）　" + "、".join(names))
    if not preview.matches:
        st.warning("没有可复用的完整结果。请更换来源批次或切回「仅复用独立预测」。")
        return None
    return {"reuse_results": preview}


def fusion_options(records, config, version, sources, profile):
    """只推荐已完成且模型和提示词相符的批次。启动前由后端比对全部原图。"""
    reuse = {}
    with st.expander("复用历史预测", icon=":material/history:", type="compact"):
        if config["b"] == KIMI_HIGH:
            st.caption("本次 Kimi 使用 high。旧版 max 批次可在相同图片集上仅复用 A，B 和评审重新运行。")
        mode = st.radio("复用方式", ["仅复用独立预测", "复用完整结果"], horizontal=True, key="reuse_mode")
        if mode == "复用完整结果":
            return complete_result_options(records, sources, profile, config["backend"])
        st.caption("可只选一路，也可两路都选。开始前会核对模型、提示词和原图。")
        for role in ("a", "b"):
            options = {"本次重新定位": None}
            for run in records:
                if run.remaining or run.plan["prompt_version"] != version:
                    continue
                model = run.plan["model"]
                if is_fusion(run):
                    model = run.plan.get("fusion", {}).get(role)
                    if not model:  # 恢复的工作簿可能没有批次清单，首图也可能解码失败。
                        key = "fusion_" + role
                        candidate = next((r[key] for r in run.rows if r.get(key)), "{}")
                        model = json.loads(candidate).get("model")
                if model == config[role]:
                    options[f"{len(run.rows)} 张 · {run.folder.name}"] = run.folder
            pick = st.selectbox(f"模型 {role.upper()} · {config[role]}", list(options),
                                key="reuse_" + role, disabled=len(options) == 1)
            reuse["reuse_" + role] = options[pick]
    selected = "、".join(role.upper() for role in ("a", "b") if reuse["reuse_" + role])
    st.caption(f"将复用 {selected} 的定位结果，评审仍会运行。" if selected else
               "默认重新定位。复用同一图片的预测可减少请求，仍需评审。")
    return reuse


def choose_mode():
    options = [FUSION, "单模型定位"]
    if "run_mode" not in state:
        state.run_mode = state.get("mode_pref", FUSION)
    mode = st.radio("定位模式", options, horizontal=True, key="run_mode", width="stretch")
    state.mode_pref = mode
    return mode


def billing_notice(backend, mode, version):
    config = gpt_settings(backend)
    if backend == "codex":
        translation = translation_config(version, backend)
        extra = ""
        if translation:
            effort = translation["translation_effort"]
            if mode == FUSION:
                extra = "地名翻译" + strength(effort) + "。"
            else:
                config["effort"] = effort
        st.caption(codex_notice(config) + extra + "百炼另计。")
    else:
        st.caption(f"{config['model']}{strength(config['effort'])} 通过 OpenAI API 按量计费。选择本机 CLI 可使用 ChatGPT 订阅额度。")


def mode_explanation(mode):
    if mode == FUSION:
        st.caption("两个模型分别定位，GPT 核对证据、提示风险，再按需翻译地名。")
    else:
        st.caption("一个模型直接定位，GPT 只翻译地名，适合快速试跑。")


def model_info(mode, backend, *, compact=False):
    model, prompt = model_settings()
    if mode != FUSION:
        available = single_models()
        if available:
            if state.get("single_choice") not in available:
                preferred = state.get("single_pref")
                state.single_choice = preferred if preferred in available else available[0]
            model = st.selectbox("定位模型", available, key="single_choice")
            state.single_pref = model
    version = prompt_version(prompt)
    try:
        if not backend:
            return None, None
        config = fusion_settings(backend) if mode == FUSION else None
        translation = translation_config(version, backend)
        if translation and not translation["translation_model"]:
            raise ConfigurationError("请在 .env 中填写地名翻译使用的模型 JUDGE_MODEL。")
        if mode != FUSION and not model:
            raise ConfigurationError("请在 .env 中填写单模型名称 VLM_MODEL。")
    except ConfigurationError as exc:
        # 模型配置只限制新预测，不能挡住本机读图、恢复与评估。
        st.warning(str(exc))
        return None, None
    labels = ([("定位 A", config["a"]), ("定位 B", config["b"]), ("证据评审与融合", config["judge"] + strength(config["effort"]))]
              if config else [("识别模型", model)])
    if translation:
        labels.append(("地名翻译", translation["translation_model"] + strength(translation["translation_effort"])))
    if not compact:
        labels.append(("错误分析 D（可选）", analysis_settings(backend)["model"] or "未配置"))
    labels.append(("定位提示词", version_label(version)))
    if config:
        labels.append(("评审提示词", JUDGE_LABELS.get(config["version"], "自定义")))
    cells = "".join(f"<span>{title}</span><b>{escape(value)}</b>" for title, value in labels)
    if compact:
        with st.popover("模型详情", type="tertiary", icon=":material/info:"):
            st.html(f'<div class="settings">{cells}</div>')
    else:
        st.html(f'<div class="settings">{cells}</div>')
    return config, version


def blind_option():
    if "blind_first" not in state:
        state.blind_first = state.get("blind_pref", False)
    state.blind_pref = st.checkbox("先做拒答盲审（研究用）", key="blind_first")
    st.caption("默认直接查看结果。开启后会先隐藏模型答案，由你独立判断未报城市的图片，整组提交后再看结果。")


def settings_panel():
    back = heading("模型设置", "设置仅在当前会话生效。历史续跑沿用原批次配置，智能匹配与错误分析可单独选择。", True)
    back.button("返回", on_click=go, args=(state.before_settings,), width="stretch")
    with st.container(border=True, key="preferences"):
        with st.container(gap=None):
            mode = choose_mode()
            mode_explanation(mode)
        with st.container(gap=None):
            blind_option()
        state.local_only = st.checkbox("仅本地评分", value=state.get("local_only", False), key="local_only_option",
                                       help="勾选后隐藏智能地名匹配，也不使用匹配缓存。")
        st.caption("默认先在本地评分。智能地名匹配需单独确认，其他功能使用各自的调用设置。")
        backend = backend_choice()
        if not backend:
            return
        _, version = model_info(mode, backend)
        if version:
            billing_notice(backend, mode, version)
        services = [("百炼", "DASHSCOPE_API_KEY")]
        if backend == "api":
            services.append(("OpenAI", "OPENAI_API_KEY"))
        statuses = []
        for provider, key in services:
            status = "已配置" if os.getenv(key, "").strip() else f"未配置 {key}"
            statuses.append(f"{provider} · {status}")
        if backend == "codex":
            statuses.append("本机 Codex CLI · 确认调用后检查登录")
        with st.container(gap=None):
            st.caption("　　".join(statuses))
            st.caption("API 模型与密钥从 .env 读取，修改后重启工作台。查看历史、审核和本地评估无需登录或密钥。")

        st.button("评估已有预测文件", on_click=go, args=(ANALYSIS, "external"), icon=":material/bar_chart:")
        st.button("管理置信度校准参数", on_click=go, args=(ANALYSIS, CALIBRATION),
                  help="在结果评估页选择「置信度校准」。没有当前批次时，先载入已有的预测文件。")


def start_control(sources, workbook, mode, reuse, profile=None, *, version=None, backend=None):
    translation = translation_config(version, backend) if not workbook else None
    preview = reuse.get("reuse_results") if reuse else None
    offline = preview is not None and preview.remaining == 0
    extra = "地名翻译和重试另计" if translation else "重试另计"
    if workbook:
        st.info("将核对原图并恢复已有记录，全程在本机完成。")
        action, button, payload = "new", "恢复本地记录", workbook
        keys = []
    elif mode == FUSION:
        action, button, payload = "predict", "开始融合", dict(reuse, fusion=True, calibration=profile, gpt_backend=backend)
        if offline:
            st.info("全部图片均可复用。将在本机生成独立的新批次，不调用模型。")
            button, keys = "生成完整结果", []
        else:
            calls = 4 - sum(bool(reuse.get(key)) for key in ("reuse_a", "reuse_b"))
            services = "百炼和 OpenAI" if calls > 2 else "OpenAI"
            scope = f"共 {len(sources)} 张"
            if preview:
                button = f"开始定位剩余 {preview.remaining} 张"
                scope = f"完整复用 {len(preview.matches)} 张，仅发送剩余 {preview.remaining} 张"
            request_notice(f"{scope}，每张通常 {calls} 次请求，{extra}",
                           f"请确认可将去除元数据的图片发送给 {services}，并向 OpenAI 发送局部图及匿名预测。")
            keys = ["DASHSCOPE_API_KEY"] if calls > 2 else []
    else:
        action, button, payload = "predict", "开始定位", dict(calibration=profile, single_model=state.single_pref,
                                                        gpt_backend=backend)
        keys = ["DASHSCOPE_API_KEY"]
        request_notice(f"共 {len(sources)} 张，每张通常 1 次请求，{extra}",
                       "开始后会向百炼发送去除元数据的图片，请确认已获授权。")
    if not offline and backend == "api" and (mode == FUSION or translation):
        keys.append("OPENAI_API_KEY")
    if translation and not offline:
        purpose = "核对地名及行政层级，含已有中文名" if version == V6_VERSION else "翻译地名"
        st.caption(f"翻译仅向 OpenAI 发送地名文本，{purpose}。每张最多增加 1 次请求，命中缓存直接复用。")
    missing = [key for key in keys if not os.getenv(key, "").strip()]
    if missing:
        hint = "也可以切换至本机 Codex CLI。" if missing == ["OPENAI_API_KEY"] else ""
        st.warning("请在本地 .env 配置 " + "、".join(missing) + " 并重启工作台。" + hint)
    if state.get("blind_pref"):
        st.warning("已开启拒答盲审。结果将暂时隐藏，可在设置中关闭。")
    if workbook or offline:
        st.button(button, type="primary", width="stretch", icon=":material/restore:",
                  on_click=state.update, kwargs={"pending": (action, sources, payload)})
    else:
        inputs = [(n, str(p) if isinstance(p, Path) else hashlib.sha256(p).hexdigest()) for n, p in sources.items()]
        queue_request(button, backend, action, sources, payload, disabled=bool(missing),
                      scope=(inputs, version, state.get("blind_pref"), translation))
    if not workbook:
        st.caption("逐张自动保存，可从「历史运行」继续。")


def batch_form():
    records, _ = list_runs(RUNS)
    demo_available = RUNS == history_demo.EXAMPLE.parent and (RUNS.parent / "data" / "demo.json").is_file()
    back = heading(IMPORT, "选择一个本地文件夹，或直接选择图片。确认调用后才会发送图片。",
                   "rows" in state or demo_available)
    if back and "rows" not in state:
        back.button("体验离线示例", key="demo-start", width="stretch", icon=":material/photo_library:",
                    help="无需密钥，查看三张示例图的定位、证据框与评分。",
                    on_click=go, args=(history_demo.DEMO,))
    elif back:
        back.button("返回本批结果", key="nav2", width="stretch", on_click=go, args=(RESULTS,))
    with st.container(key="import", border=True, gap="small"):
        method = st.radio("导入方式", ["本地文件夹", "选择图片"], horizontal=True, key="import-method",
                          help="支持 " + "、".join(sorted(s.upper().lstrip('.') for s in SUPPORTED_EXTENSIONS))
                               + "。文件夹包含子目录，多帧图片只读取主图或首帧。")
        if method == "本地文件夹":
            sources = local_images()
        else:
            files = st.file_uploader("原始图片", type=sorted(ext[1:] for ext in SUPPORTED_EXTENSIONS),
                                     accept_multiple_files=True, label_visibility="collapsed", key="import-files")
            sources = image_sources(files)
            st.caption("为支持刷新后恢复，开始时会在本机批次目录保存上传的原图。")
        if sources:
            skipped = len(state.get("skipped", [])) if method == "本地文件夹" else 0
            with st.expander(f"预览 {len(sources)} 张图片 · 已跳过 {skipped} 张", icon=":material/photo_library:"):
                preview_strip(sources)
        with st.expander("恢复已有工作簿", icon=":material/restore:", type="compact"):
            workbook = st.file_uploader("完整结果工作簿", type=["xlsx"], key="import-workbook")
            st.caption("选择对应原图并载入完整 XLSX，可恢复记录，兼容旧版双表。仅有标准五列时请选择「评估已有预测文件」。")
    if workbook:
        if sources:
            start_control(sources, workbook, None, {})
        else:
            st.info("请先选择这份工作簿对应的原图。")
    else:
        with st.container(key="batch-mode", border=True, gap="small"):
            with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
                mode = choose_mode()
                backend = backend_choice()
                config, version = model_info(mode, backend, compact=True)
            mode_explanation(mode)
            if version:
                billing_notice(backend, mode, version)
                model = model_label(config) if config else state.single_pref
                reuse = {}
                with st.container(key="calibration-option", gap=None):
                    profile = prediction_options(model, version, config, records, backend=backend)
                if config and sources:
                    reuse = fusion_options(records, config, version, sources, profile)
                with st.expander("拒答盲审（研究用）", icon=":material/visibility_off:", type="compact"):
                    blind_option()
                if sources and profile is not False and reuse is not None:
                    start_control(sources, None, mode, reuse, profile, version=version, backend=backend)
    st.button("评估已有预测文件", key="nav3", on_click=go, args=(ANALYSIS, "external"),
              icon=":material/bar_chart:")
    last_task([run for run in records if run.folder != history_demo.EXAMPLE])


@st.fragment(run_every=2)
def watch_progress(jobs):
    """只轮询正在执行的任务，进度变化时再重绘历史列表。"""
    for folder, count in jobs:
        if not run_monitor.active(folder) or json.loads((folder / "progress.json").read_text("utf-8"))["completed"] > count:
            st.rerun()


def history_panel():
    history_demo.ensure_example(RUNS)
    records, errors = list_runs(RUNS)
    example = next((r for r in records if r.folder == history_demo.EXAMPLE), None)
    if example and not example.remaining:
        history_demo.card(go, example, unfinished_blind(example))
        records.remove(example)
    intro, refresh = st.columns([5, 1], vertical_alignment="center")
    if records:
        intro.caption("点「查看进度」可查看已保存的图片，后台会继续定位。续跑需确认原批次的调用方式。")
        intro.caption("复核提示按当前规则统计，原始预测和已保存的人工意见不变。")
    else:
        intro.caption("你新建的批次会保存在本机，显示在这里。")
    refresh.button("刷新记录", width="stretch")
    for error in errors:
        st.warning(error)
    if not records:
        return
    jobs = []
    with st.container(key="history"):
        for run in records:
            plan, folder = run.plan, run.folder
            left = run.remaining
            active = run_monitor.active(folder) if left else run_monitor.snapshot(folder) is not None
            paused = (folder / ".pause").exists()
            count = sum(bool(screen(row).alerts) for row in run.rows)
            status = "历史结果" if run.legacy else "已完成"
            if active:
                jobs.append((folder, len(run.rows)))
                status = "正在暂停" if paused else "运行中"
            elif left:
                status = "已暂停" if plan.get("status") == "已暂停" else "可续跑"
            stamp = plan["started_at"][:19].replace("T", " ")
            version = ("补跑 " if plan.get("repair") else "融合 " if is_fusion(run) else "") + version_label(plan["prompt_version"])
            judge_label = JUDGE_LABELS.get(plan.get("fusion", {}).get("version"))
            judge_note = f" · 评审 {judge_label}" if judge_label and not plan.get("repair") else ""
            if (repair := plan.get("repair")) and repair.get("review_only"):
                judge_note = f" · 仅补跑评审 {judge_label or '自定义'} · {len(repair['targets'])} 张"
            if plan.get("retranslated_from"):
                judge_note += " · 仅重译地名"
            if reuse := plan.get("result_reuse"):
                judge_note += f" · 完整复用 {len(reuse['matches'])} 张"
            size = f"{len(run.rows)} 张" if run.legacy else f"{len(run.rows)} / {plan['total']} 张"
            with st.container(border=True):
                meta, progress, summary, show, action, blind = st.columns(
                    [2.5, 1.5, 1.6, 1.2, 1.3, 1.3], vertical_alignment="center")
                meta.html(f"""<div class="history-meta" title="{escape(folder.name)}">
                    <b>{version}</b><div><strong>{escape(stamp)}</strong><br>
                    <small>{escape(plan['model'])} · {escape(plan['prompt_version'])}{judge_note}</small></div></div>""")
                progress.html(f"""<div class="history-info">已保存　{size}
                    <div class="track"><div style="width:{100 * len(run.rows) / plan['total']}%"></div></div></div>""")
                detail = f"剩余 {left} 张" if left else ("盲审中" if unfinished_blind(run) else f"风险提示 {count} 张" if count else "")
                summary.html(f"""<div class="history-info"><span class="{'attention' if left else 'clear'}">
                    {status}</span>　{detail}</div>""")
                if left or active:
                    if run.rows and not plan.get("blind_first"):
                        download = blind if active else show
                        download.download_button("下载已保存", run.path.read_bytes(), "results.xlsx",
                                                 key=f"partial-{folder.name}", width="stretch", on_click="ignore")
                    if active:
                        show.button("查看进度", key=f"progress-{folder.name}", width="stretch", type="primary",
                                    on_click=open_progress, args=(folder,))
                        action.button("本张完成后暂停", key=f"pause-{folder.name}",
                                      disabled=paused or not left or not is_running(folder),
                                      width="stretch", on_click=pause_batch, args=(folder,))
                    else:
                        with action:
                            resume_control("继续运行", run)
                else:
                    reviewing = unfinished_blind(run)
                    for column, label, target in [(show, "查看结果", "results"), (action, "人工复核", "review")]:
                        column.button(label, key=f"{target}-{folder.name}", width="stretch", disabled=reviewing,
                                      on_click=state.update, kwargs={"pending": (target, folder, None)})
                    blind.button("继续盲审" if reviewing else BLIND, key=f"blind-{folder.name}", width="stretch",
                                 help="可选研究工具。将隐藏模型答案，先独立判断图片能否定位到城市。",
                                 disabled=not any(map(is_refusal, run.rows)), on_click=state.update,
                                 kwargs={"pending": ("blind", folder, None)})
                if left and not active:
                    if error := run_monitor.failure(folder):
                        st.warning(f"上次定位未完成。{error}")
                    resume_notice(run)
    if jobs:
        watch_progress(jobs)


def open_batch():
    action, target, payload = state.pop("pending")
    state.pop("batch_seconds", None)
    if action == "retranslate":
        with st.spinner("正在重译地名，完成后另存。请保持页面打开。"):
            folder = create_retranslation_run(target, notify=st.empty().caption, **payload)
    elif action in ("repair", "review-repair"):
        create = create_review_repair_run if action == "review-repair" else create_repair_run
        folder = create(target, **payload)
        action = "new"
    elif action == "predict":
        folder = create_run(RUNS, target, blind_first=state.get("blind_pref", False), **payload)
        action = "new"
    elif action == "new":
        rows = None
        if payload:
            rows = restore(BytesIO(payload.getvalue()))
            for row in rows:
                original_bytes(target, row)
                route_review(row)
        folder = create_run(RUNS, target, rows, blind_first=state.get("blind_pref", False))
    else:
        folder = target
    state.page = HISTORY
    run = read_run(folder)
    if run_monitor.active(folder):
        open_progress(folder)
        st.rerun()
    if run.remaining:
        if action not in ("new", "resume"):
            raise ValueError("该批次还有未完成的图片，请从历史运行中继续。")
        run_monitor.start(run, continue_run)
        open_progress(folder)
        st.rerun()
    with run_lock(folder):
        run = read_run(folder)
        if run.legacy and not run.path.exists():
            # 首次打开将自动分流结果写入审核副本，原始实验记录保持不变。
            save_results(run.rows, run.path)
        state.file_version = file_hash(run.path)
    sources = run.sources()
    scope = BLIND if (action == "blind" or unfinished_blind(run) or
                      (action in ("new", "resume") and run.plan.get("blind_first"))) else None
    state.update(rows=run.rows, sources=sources, path=run.path, result_start=0, result_filter="全部",
                 started_at=run.plan["started_at"][:19].replace("T", " "))
    state.pop("match_batch", None)
    state.pop("smart_scoring", None)
    state.pop("detail_index", None)
    state.pop("uploaded_truth", None)
    state.pop("comparison_filter", None)
    if action == "review" and payload and scope != BLIND:
        idx = next((i for i, row in enumerate(run.rows) if row["image_name"] == payload), None)
        go(REVIEW, "全部", idx)
    else:
        go(REVIEW if action == "review" or scope == BLIND else RESULTS, scope)
    st.rerun()


def prediction_panel(row, prefix="", *, reviewing=False):
    failed = row[prefix + "reasoning"].startswith("技术失败")
    confidence = "无置信度" if failed else f"置信度 {row[prefix + 'confidence']:.0%}"
    title = "增强识别" if prefix else "模型最终结论"
    place = "未返回结果" if failed else place_label(row, prefix)
    if not failed and not any(location(row, prefix)):
        place = "证据不足，无法定位"
    st.html(f"""<div class="place"><small>{title}<span>{confidence}</span></small>
              <strong>{place}</strong></div>""")
    if not prefix and (meta := read_metadata(row)):
        if meta["status"] == "已校准":
            st.caption(f"原始置信度 {row['raw_confidence']:.2%} → 校准后 {row['confidence']:.2%}　·　参数 {meta['id'][:8]}")
        elif meta["status"] == FIT_STATUS:
            st.caption("拟合组 · 保留原分，不参与校准效果验证。")
        else:
            st.caption(status_text(meta["status"]))
    if hint := (place_hint(row, prefix) if prefix or reviewing else place_card(row)):
        st.html(hint)
    if row.get(prefix + "translation_status") != "无需翻译":
        translation_info(row, prefix)
    basis = f"""<div class="reason"><b>{'失败原因' if failed else '定位依据'}</b>
            <p>{escape(row[prefix + 'reasoning'])}</p></div>"""
    if reviewing and not failed:
        with st.expander("查看完整定位依据", type="compact"):
            st.html(basis)
    else:
        st.html(basis)
    if row.get(prefix + "format_retries") and not row.get("fusion_audit"):
        st.caption(f"已自动重试格式 1 次。可用图片摘要 {row['image_sha256'][:12]} 查找本机诊断文件。")
    if row.get(prefix + "warnings"):
        st.warning(row[prefix + "warnings"])
    if not prefix:
        risk = screen(row)
        if risk.alerts:
            st.markdown("**为什么提示复核？**")
        if risk.title:
            st.html(f'<div class="risk-notice"><b>疑似过度推断 · {risk.title}</b>'
                    f'<small>{escape(risk.reason)}</small></div>')
        if risk.over_refusal:
            st.html(f'<div class="risk-notice">疑似过度拒答 · {escape(risk.over_refusal_reason)}</div>')
        if risk.large_box:
            st.warning("证据框过大 · 有证据框覆盖超过 90% 的画面，请核查它能否指明具体线索。")
        if risk.check:
            st.caption(risk.check)
        if risk.disagreement:
            st.caption("两路候选对地点或层级的判断不同，可展开「对照候选、译名与模型评审」查看。")


def fusion_panel(row, image):
    """详情与常规审核共用。模型的逐框判断不用于预填人工审核。"""
    audit = json.loads(row["fusion_audit"])
    if audit.get("carried_from"):
        source = "定位和评审复用自" if audit.get("retranslated") else "完整复用自"
        st.text(f"{source} {audit['carried_from']} · {audit.get('source_image_name', row['image_name'])}")
    candidates = [json.loads(row.get("fusion_" + k) or "{}") for k in ("a", "b")]
    cards = []
    labels = [f"{role} · {c.get('model') or '独立定位'}" for role, c in zip("AB", candidates)]
    for label, prediction in zip([*labels, "结果 · " + audit["decision"]], [*candidates, row]):
        place, original = "未返回结果", ""
        if prediction and not prediction["reasoning"].startswith("技术失败"):
            place = f"{prediction['country']} / {prediction['city']}　{prediction['confidence']:.0%}"
            original = original_names(prediction)
        cards.append(f"<div><small>{escape(label)}</small><b>{escape(place)}</b>{original}</div>")
    st.html('<div class="scores comparisons">' + "".join(cards) + "</div>")
    validation_log(row)
    if audit.get("candidate") == "补充" and audit.get("country_clue"):
        st.text(f"两路均未给出国家。评审依据盲读原文和现场环境补充国家，来源为 {audit['country_clue']}。")
    visual = audit.get("observations") or {}
    observations = {obs["ref"]: obs["observation"] for obs in visual.get("observations", [])}
    reviews = {(entry["source"], entry["id"]): entry for entry in audit.get("reviews", [])}
    with st.expander("对照候选、译名与模型评审", icon=":material/compare:"):
        judge_label = JUDGE_LABELS.get(audit.get("version"))
        st.caption("评审配置 C · " + gpt_label(audit["judge"], audit.get("effort"), audit.get("backend", "api"))
                   + (f" · 评审提示词 {judge_label}" if judge_label else ""))
        if visual.get("scene"):
            st.subheader("第一阶段 · 匿名看图")
            st.text(visual["scene"])
        st.subheader("第二阶段 · 核对两组预测" if reviews else "独立预测")
        if reviews:
            st.caption("每条先展示模型原始描述，再列出评审模型首次看图的观察和对照后的判断。人工意见单独保存。")
        for role, prediction, column in zip(("A", "B"), candidates, st.columns(2, gap="medium")):
            with column:
                st.subheader(f"{role} · {prediction.get('model') or '无记录'}")
                if not prediction:
                    continue
                if prediction.get("reused"):
                    st.caption("复用历史预测")
                if hint := place_hint(prediction):
                    st.html(hint)
                translation_info(prediction, role=f"候选 {role}", warnings=row.get("translation_warning"))
                st.text(prediction["reasoning"])
                items = json.loads(prediction.get("evidence_details") or "[]")
                if items and image is not None:
                    show_preview(draw_boxes(image, items), width="stretch")
                for item in items:
                    entry = reviews.get((role, item["id"]))
                    st.divider()
                    st.text(f"{role}{item['id']} 原始描述 · {item['description']}")
                    if entry:
                        ref = entry["ref"]
                        if ref in observations:
                            st.text(f"匿名逐框观察 {ref} · {observations[ref]}")
                        st.text(f"评审模型判断 · {entry['verdict']} · {entry['reason']}")
                        if ref in (selected := audit.get("selected", [])):
                            st.caption(f"已采用为融合证据 {selected.index(ref) + 1}")
                    else:
                        st.caption("没有对应的评审记录。")


def verified_evidence(row, items, audit):
    """最终框按 selected 顺序重新编号。只对能回溯到同一原框的 V6 核验说明标注来源。"""
    selected = audit.get("selected") or []
    if (row.get("prompt_version") != V6_VERSION or len(selected) != len(items)
            or audit.get("decision", "").startswith("降级")):
        return {}
    original = {}
    for role in "AB":
        candidate = json.loads(row.get("fusion_" + role.lower()) or "{}")
        for item in json.loads(candidate.get("evidence_details") or "[]"):
            original[role, item["id"]] = item
    observations = {o["ref"]: o["observation"] for o in (audit.get("observations") or {}).get("observations", [])}
    checks = {r["ref"]: r for r in audit.get("reviews", []) if r["verdict"] in ("支持", "已纠正")}
    matched = {}
    for item, ref in zip(items, selected):
        check = checks.get(ref)
        if not check or not check["reason"] or check["reason"] != item["description"]:
            continue
        source = original.get((check["source"], check["id"]))
        if source and item["bbox"] and source.get("bbox") == item["bbox"]:
            matched[item["id"]] = (ref, check["source"], source["description"], observations.get(ref))
    return matched


def evidence_panel(row, image, prefix, key, *, readonly=False, candidate_role="", empty="画面中没有可供定位的证据框。"):
    """预留主图位置，选中证据高亮，核验意见按轮次分别保存。"""
    photo = st.container()
    items = json.loads(row.get(prefix + "evidence_details") or "[]")
    chosen = None
    if items:
        chosen = st.radio("核对证据框", [item["id"] for item in items], horizontal=True,
                          key=key + "focus", format_func=lambda n: f"证据 {n}")
    elif empty:
        st.caption(empty)
    if image is not None:
        with photo:
            marked = items and st.toggle("显示证据框", value=True, key=key + "boxes")
            show_preview(draw_boxes(image, items, chosen) if marked else image, width="stretch")
    saved = json.loads(row.get(prefix + "evidence_review") or "{}")
    audit = json.loads(row["fusion_audit"]) if not prefix and row.get("fusion_audit") else {}
    verified = verified_evidence(row, items, audit) if audit and items else {}
    if candidate_role:
        source = f"候选 {candidate_role} 原始描述"
    elif not audit:
        source = "增强识别原始描述" if prefix else "单模型原始描述"
    elif audit["decision"].startswith("降级"):
        source = f"{audit['decision']} · 单模型原始描述"
    elif row.get("prompt_version") == V6_VERSION:
        source = "已存描述 · 缺少匹配的核验记录"
    else:
        source = "历史候选原始描述"
    decisions = {}
    for item in items:
        number = str(item["id"])
        comparison = verified.get(item["id"])
        label = f"评审核验说明 · {comparison[0]}" if comparison else source
        st.caption(f"证据 {number} · {label}")
        st.text(item["description"])
        if comparison and chosen == item["id"]:
            ref, role, description, observation = comparison
            with st.expander(f"对照原始描述与匿名观察 · {ref}", type="compact"):
                st.text(f"候选 {role} 原始描述 · {description}")
                st.text(f"匿名逐框观察 · {observation or '无对应记录'}")
        if image is not None and chosen == item["id"] and item["bbox"]:
            with st.expander(f"放大证据 {number}"):
                show_preview(crop_box(image, item["bbox"]), caption="证据局部 · 四周保留 15%")
        if not item["bbox"]:
            st.caption("无有效框，请在原图中核查。")
        if readonly:
            if number in saved:
                st.caption("已保存的核验意见 · " + saved[number])
            continue
        decisions[number] = st.radio(
            f"证据 {number} 是否与画面相符？", REVIEW_OPTIONS, horizontal=True, key=key + number,
            index=REVIEW_OPTIONS.index(saved.get(number, "待核验")))
    if decisions:
        st.caption(evidence_summary(Counter(decisions.values())))
    return json.dumps(decisions, ensure_ascii=False)


def image_panel(row, image, key, *, readonly):
    """候选只供查看。切换候选时仍挂载最终证据的核验控件，防止丢失未保存的判断。"""
    if not row.get("fusion_audit"):
        return evidence_panel(row, image, "", key, readonly=readonly)
    candidates = {role: json.loads(row.get("fusion_" + role.lower()) or "{}") for role in "AB"}
    names = {"final": "融合结论"}
    for role, candidate in candidates.items():
        if candidate:
            model = candidate.get("model") or f"候选 {role}"
            names[role] = next((short for short in ("Qwen", "Kimi") if short.lower() in model.lower()), model)
    if len(set(names.values())) != len(names):
        names.update({k: f"{k} · {names[k]}" for k in candidates if k in names})
    focus = st.segmented_control("查看依据", list(names), format_func=names.get, default="final",
                                 key=key + "view", label_visibility="collapsed") or "final"
    if focus != "final":
        candidate = candidates[focus]
        evidence_panel(candidate, image, "", key + focus, readonly=True, candidate_role=focus)
        status = (f"{place_label(candidate)}　{candidate['confidence']:.0%}"
                  if valid_prediction(candidate) else "未返回结果")
        st.html(f'<div class="reason"><b>{escape(names[focus])} · {status}</b>'
                f'<p>{escape(candidate["reasoning"])}</p></div>')
        if hint := place_card(candidate, candidate=True):
            st.html(hint)
        if not readonly and json.loads(row.get("evidence_details") or "[]"):
            with st.expander("核验融合结论采用的证据"):
                return evidence_panel(row, image, "", key)
        return "{}"
    options = [names[k] for k, item in candidates.items() if json.loads(item.get("evidence_details") or "[]")]
    empty = (f"融合未采纳证据框，可切换至 {' 或 '.join(options)} 查看各自依据。" if options
             else "画面中没有可供定位的证据框。")
    return evidence_panel(row, image, "", key, readonly=readonly, empty=empty)


def run_details(row):
    with st.expander("运行详情与用量"):
        if row.get("translation_status") == "无需翻译":
            translation_info(row)
        st.caption(f"{row['model']}　·　{version_label(row['prompt_version'])}　·　首轮耗时 {row['seconds'] or 0:.1f} 秒"
                   f"　·　网络重试 {row.get('network_retries') or 0} 次　·　格式重试 {row.get('format_retries') or 0} 次")
        st.html(token_table([row], "本图 Token 用量"))


def saved_opinion(row):
    if row.get("review_time"):
        label = {"确认首轮": "同意当前结论" if any(location(row)) else "同意无法定位",
                 "修正": "修改地点", "未知": "无法定位", "暂缓": "稍后再看",
                 "采纳增强": "采纳增强结果", "待审核": "暂未判断", "自动完成": "暂未判断"}
        status = row["review_status"]
        place = " / ".join(v for v in (row.get("review_country"), row.get("review_city")) if v)
        st.text("　".join(filter(None, ["已记录 · " + label.get(status, status), place, row.get("review_comment")])))


def detail():
    rows = state.rows
    from_report = state.detail_origin == ANALYSIS
    scope = "全部" if from_report else state.get("result_filter", "全部")
    groups = result_groups(rows)
    queue = groups.get(scope, [])
    if state.detail_index not in queue:
        scope, queue = "全部", groups["全部"]
        state.update(result_filter=scope, result_start=0)
    back, _, edit = st.columns([1, 3, 1.25])
    back.button("返回结果评估" if from_report else "返回结果列表", on_click=go,
                args=(state.detail_origin,), width="stretch")
    if "detail_pick" not in state:
        state.detail_pick = state.detail_index
    title, picker = st.columns([1, 1.6], vertical_alignment="center")
    title.title("定位依据")
    with picker:
        idx = navigate("查看图片", queue, "detail_pick", lambda i: rows[i]["image_name"])
    state.detail_index = idx
    if not from_report:
        state.result_start = queue.index(idx) // PAGE_SIZE * PAGE_SIZE
    row = rows[idx]
    edit.button("人工复核（可选）", key="detail-review", on_click=go,
                args=(REVIEW, RISK if scope == RISK else "全部", idx), width="stretch",
                disabled=row["image_name"] not in state.sources)
    show_detail(row, state.sources, f"read-{state.path.parent.name}-{idx}-", f"{scope} · {queue.index(idx)+1} / {len(queue)}")


def live_detail():
    """按文件名选中已保存的图片。补跑插入新行时，仍留在同一张图上。"""
    folder = state.progress_folder
    active = run_monitor.active(folder)
    run = read_run(folder)
    if run.plan.get("blind_first") or not run.rows:
        go(PROGRESS)
        st.rerun()
    rows = saved_images(run)
    back, info = st.columns([1.1, 3.6], vertical_alignment="center")
    back.button("返回定位进度", icon=":material/arrow_back:", on_click=go, args=(PROGRESS,), width="stretch")
    with info:
        if active:
            live_status(folder, len(rows), run.plan["total"], compact=True)
        else:
            st.caption("本批已完成，返回后可查看整批结果。" if not run.remaining else "后台定位已停止，返回历史运行可继续。")
    title, picker = st.columns([1, 1.6], vertical_alignment="center")
    title.title("定位依据")
    title.caption("已保存的结果 · 只读")
    names = list(rows)
    with picker:
        name = navigate("查看图片", names, "live_pick")
    pos = names.index(name)
    state.progress_start = pos // PAGE_SIZE * PAGE_SIZE
    row = rows[name]
    key = f"live-{folder.name}-{name}-"
    show_detail(row, run.sources(), key, f"已保存 · {pos+1} / {len(names)}", live=True)


def show_detail(row, sources, key, caption, *, live=False):
    try:
        image = load_image(original_bytes(sources, row))
    except ValueError as error:
        st.warning(str(error))
        image = None
    with st.container(key="detail", border=True):
        left, right = st.columns([1.18, 1], gap="medium")
        with left:
            image_panel(row, image, key, readonly=True)
        with right:
            st.caption(caption)
            prediction_panel(row)
            saved_opinion(row)
            if not live:
                assess, export = st.columns(2)
                assess.button("评估准确率", key="detail-report", on_click=go, args=(ANALYSIS,), width="stretch")
                export.button("导出 Excel", key="detail-export", on_click=go, args=(EXPORT,),
                              width="stretch", type="primary")
        if row.get("fusion_audit"):
            fusion_panel(row, image)
        if row["retry_status"] == "成功":
            with st.expander("查看增强结果"):
                prediction_panel(row, "retry_")
                changed = enhance(image, json.loads(row["enhancement"])) if image is not None else None
                evidence_panel(row, changed, "retry_", key + "retry", readonly=True)
        run_details(row)


def save_review(rows, enhancement=None):
    """避免另一个标签页覆盖刚保存的审核记录，增强请求也先检查版本。"""
    with run_lock(state.path.parent):
        if file_hash(state.path) != state.file_version:
            raise ValueError("记录已在其他窗口更新。请从历史运行重新打开该批次。")
        if enhancement:
            retry(*enhancement, output=state.path)
        save_results(rows, state.path)
        state.file_version = file_hash(state.path)


def enhancement_panel(row, image, key):
    st.caption("调整亮度、对比度和锐度，帮助辨认暗处或小字。预览只在本机处理，原图不变。")
    reset = st.button("还原原图", key=key + "reset")
    settings = {}
    for field, label in SLIDERS.items():
        if reset or key + field not in state:
            state[key + field] = 1.0
        settings[field] = st.slider(label, 0.0, 3.0, step=0.1, key=key + field)
    show_preview(enhance(image, settings), width="stretch")
    if row["retry_status"] == "失败":
        st.error(row["retry_reasoning"])
    trigger = st.text_input("重新识别原因", key=key + "trigger", placeholder="例如，夜间站牌偏暗")
    changed = any(value != 1 for value in settings.values())
    if changed:
        request_notice("再次调用定位模型", f"向百炼发送增强后的整张图片。{saved_translation_notice(row)}首轮结果保留供对照。")
    backend = row.get("translation_backend") or "dashscope"
    def submit():
        if backend != "codex" or codex_ready():
            state[key + "enhance"] = True

    confirm_request("使用当前图片重新识别", key=request_key(key + "run", settings, trigger, state.file_version),
                    backend=backend, disabled=not changed or not trigger.strip(), on_confirm=submit)


def save_and_continue(rows, queue, idx):
    save_review(rows)
    pos = queue.index(idx)
    if pos + 1 < len(queue):
        state.next_index = queue[pos + 1]
    else:
        # 走到队尾自动回到结果或评估页，不循环要求处理同一张图片。
        origin = state.get("review_origin", RESULTS)
        go(state.detail_origin if origin == DETAIL else origin)
    state.notice = f"已保存 {rows[idx]['image_name']} 的复核意见。"


def matching_answers(rows):
    """盲审完成或用户进入结果评估后才查找随包答案。原图摘要防止同名图片或子集错配。"""
    if history_demo.matches_dataset(rows):
        return history_demo.ANSWERS
    root = RUNS.parent / "data"
    mismatch = False
    for path in (root / "answers.xlsx", root / "answers.csv"):
        if not path.is_file():
            continue
        answers, _ = read_tables(path, prediction=False)
        if not rows or not rows.keys() <= answers.keys():
            continue

        def matches(name):
            digest = answers[name].get("SHA-256")
            if not digest and Path(name).name == name:
                image = root / "images" / name
                if image.is_file() and not image.is_symlink():
                    digest = file_hash(image)
            return same_image(digest, rows[name].get("image_sha256"))

        if not all(matches(name) for name in rows):
            mismatch = True
            continue
        if answers.keys() == rows.keys():
            return path
        # Only the verified subset belongs in the scoring denominator.
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=["image_name", *next(iter(answers.values()))])
        writer.writeheader()
        writer.writerows(dict(image_name=name, **answers[name]) for name in rows)
        selected = BytesIO(buf.getvalue().encode("utf-8"))
        selected.name = "matched-answers.csv"
        return selected
    if mismatch:
        st.warning("文件名相同，但图片摘要缺失或不匹配，未自动载入答案表。")
    return None


def check_answers(rows, answer):
    answers, _ = read_tables(answer, prediction=False)
    if answers.keys() != rows.keys() or any(a.get("SHA-256") and a["SHA-256"] != rows[n]["image_sha256"]
                                            for n, a in answers.items()):
        raise ValueError("标准答案与本批图片不匹配，请检查文件名、图片摘要和样本数量。")
    return answers


def blind_results():
    st.subheader("盲审完成")
    rows = {row["image_name"]: row for row in state.rows}
    answer = matching_answers(rows)
    if answer:
        st.caption(f"已按文件名和图片摘要匹配 {answer.name}")
    else:
        answer = st.file_uploader("标准答案", type=["csv", "xlsx"], key=f"truth-{state.path.parent.name}")
        if not answer:
            st.info("盲审意见已保存。请上传本批次的标准答案，核对后显示结果。")
            return
    answers = check_answers(rows, answer)
    lines, judgments = refusal_report(rows, answers)
    st.text("\n".join(lines).strip())
    comparison = []
    for name, verdict in judgments.items():
        row, truth = rows[name], answers[name]
        mine = " / ".join(v for v in [row["blind_country"], row["blind_city"]] if v)
        if row["blind_level"] == "仅国家":
            mine += "（仅国家）"
        comparison.append({"图片": name, "我的判断": mine or row["blind_level"],
                           "模型首轮": f"{row['country']} / {row['city']}",
                           "参考答案": f"{truth['country']} / {truth['city']}", "拒答核对": verdict})
    st.dataframe(comparison, hide_index=True)
    st.caption("待定或填写的地名与参考答案不符时，留待复核，暂不计入合理拒答比例。")
    st.subheader("首轮评估")
    report = evaluate_report(state.path, answer)
    metric_cards(list(report.metrics.items()), "outcomes cards main-scores")
    if report.fusion:
        st.dataframe(report.fusion, hide_index=True, width="stretch")
        st.caption(report.judge_info)
    report_details(report, state.rows, False, (str(state.path), answer.name, "本地评分"))
    st.download_button("导出评估报告", report.text, "evaluation.txt", mime="text/plain", on_click="ignore")


def submit_blind(idx, level, key):
    if not level or state.rows[idx].get("blind_level"):
        return
    country = state.get(key + "-country", "").strip() if level in ("城市级", "仅国家") else ""
    city = state.get(key + "-city", "").strip() if level == "城市级" else ""
    if level in ("城市级", "仅国家") and not normalize(country):
        st.error("请填写你能确定的国家。")
        return
    if level == "城市级" and not normalize(city):
        st.error("请填写你能确定的城市。")
        return
    updated = state.rows.copy()
    updated[idx] = dict(updated[idx], blind_level=level, blind_country=country, blind_city=city, blind_time=now())
    try:
        save_review(updated)
    except (OSError, ValueError) as exc:
        st.error(f"盲审保存失败。{exc}")
        return
    state.rows = updated


def blind_review(queue):
    if not queue:
        st.info("本批没有首轮有效拒答。缺失预测和技术失败不参与盲审。")
        return
    rows = state.rows
    remaining = [i for i in queue if not rows[i].get("blind_level")]
    if not remaining:
        blind_results()
        return

    done = len(queue) - len(remaining)
    batch = state.path.parent.name
    idx = remaining[0]
    key = f"blind-{batch}-{done}"
    progress, zoom = st.columns([4, 1], vertical_alignment="center")
    progress.caption(f"匿名图片 {done + 1:02d}　·　已提交 {done} / {len(queue)}　·　整组提交后揭晓结果")
    try:
        image = load_image(original_bytes(state.sources, rows[idx]))
    except ValueError:
        st.error("原图缺失、已改变或无法读取。可先恢复原图，也可将本张留待复核。")
        st.button("记为待定并继续", on_click=submit_blind, args=(idx, "待定", key))
        return

    enlarged = state.get("enlarged") == key
    zoom.button("还原大小" if enlarged else "放大查看", width="stretch", on_click=state.update,
                kwargs={"enlarged": None if enlarged else key})
    if enlarged:
        left, right = st.container(key="blind-zoom"), st.container()
    else:
        left, right = st.columns([1.15, 1], gap="medium", border=True)
    with left:
        show_preview(image, width="stretch")
    with right:
        level = st.radio("只看这张图，能确定到哪一级？", ["城市级", "仅国家", "不可定位", "待定"],
                         index=None, key=key + "-level",
                         captions=["能确定国家和城市", "城市线索不足", "连国家也缺少依据", "拿不准，留待复核"])
        with st.form(key, border=False):
            if level in ("城市级", "仅国家"):
                st.text_input("国家", max_chars=80, key=key + "-country")
            if level == "城市级":
                st.text_input("城市", max_chars=100, key=key + "-city")
            label = "提交并查看结果" if len(remaining) == 1 else "提交并继续"
            st.form_submit_button(label, type="primary", width="stretch", disabled=not level,
                                  on_click=submit_blind, args=(idx, level, key))


def exit_blind():
    # 暂时离开时回到历史列表，避免展示尚未完成盲审的预测。
    for key in ("rows", "path", "sources", "scope", "file_version", "notice", "next_index"):
        state.pop(key, None)
    go(HISTORY)


def review(refusals, locked):
    if locked or state.get("scope") == BLIND:
        heading(BLIND, "仅看原图独立判断。所有盲审意见提交后再查看模型结果。")
        if not locked:
            st.button("返回结果列表", on_click=go, args=(RESULTS,))
        blind_review(refusals)
        return

    rows = state.rows
    origin = state.get("review_origin", RESULTS)
    back = state.detail_origin if origin == DETAIL else origin
    return_link, _, exit_link = st.columns([1, 3, 1])
    return_link.button("返回结果评估" if back == ANALYSIS else "返回结果列表",
                       on_click=go, args=(back,), width="stretch")
    queues = {RISK: [], "待处理": [], "全部": list(range(len(rows))), "已记录": []}
    for i, row in enumerate(rows):
        if screen(row).alerts:
            queues[RISK].append(i)
        if pending(row):
            queues["待处理"].append(i)
        if row.get("review_time"):
            queues["已记录"].append(i)
    alerts = set(queues[RISK])
    queues["待处理"].sort(key=lambda i: i not in alerts)
    names = {RISK: "风险提示", "待处理": "待抽查", "全部": "全部", "已记录": "已记录"}
    title, filters, picker = st.columns([1, 1.25, 2.75], vertical_alignment="center")
    title.title("人工复核")
    scope = filters.selectbox("复核范围", list(queues), key="scope", label_visibility="collapsed",
                              format_func=lambda k: f"{names[k]} · {len(queues[k])}")
    st.caption(f"风险提示 {len(queues[RISK])} 张，优先核对。待抽查 {len(queues['待处理'])} 张，还包括地点不全、低置信度等情况。"
               "两项可重叠，均不影响评估或导出。")
    queue = queues[scope]
    if not queue:
        state.pop("next_index", None)
        exit_link.button("退出复核", on_click=go, args=(origin,), width="stretch")
        st.info("当前范围没有图片。可在上方切换到「全部」。")
        return
    batch = state.path.parent.name
    if "next_index" in state:
        state[batch] = state.pop("next_index")
    with picker:
        idx = navigate("审核队列", queue, batch, format_func=lambda i: rows[i]["image_name"])
    exit_link.button("退出复核", key="exit-review", on_click=go, args=(DETAIL, back, idx), width="stretch",
                     help="返回当前图片的定位依据，不保存本次修改。")
    if state.get("result_filter") == "全部" and back == RESULTS:
        state.result_start = idx // PAGE_SIZE * PAGE_SIZE
    row = rows[idx]
    reasons = review_reasons(row)
    if not any(location(row)) and "证据或框缺失" in reasons:
        reasons.remove("证据或框缺失")
    context = " · ".join(reasons) if reasons else "可选抽查"
    st.caption(f"{queue.index(idx)+1} / {len(queue)}　·　{context}　·　切换图片或退出前请保存需要保留的意见。")
    key = f"{batch}-{idx}-"
    enhance_requested = state.pop(key + "enhance", False)
    try:
        data = original_bytes(state.sources, row)
    except ValueError as error:
        st.warning(str(error))
        return
    try:
        image = load_image(data)
    except ValueError:
        st.error(row["reasoning"])
        st.html(token_table([row], "本图 Token 用量"))
        if st.button("标记无法解码并继续"):
            updated = rows.copy()
            updated[idx] = dict(row, review_status="无法解码", review_time=now())
            save_and_continue(updated, queue, idx)
            state.rows = updated
            st.rerun()
        return

    # 先完成本次识别再绘制两轮结果和用量，避免同次渲染中残留旧的增强控件。
    if enhance_requested and not row.get("fusion_audit"):
        settings = {field: state[key + field] for field in SLIDERS}
        with st.spinner("正在独立识别增强图…"):
            save_review(rows, (row, data, settings, state[key + "trigger"]))
    has_retry = row["retry_status"] == "成功"
    retry_review = None
    with st.container(key="review", border=True):
        left, right = st.columns([1, 1] if has_retry else [1.18, 1], gap="medium")
        if has_retry:
            with left:
                prediction_panel(row)
                original_review = evidence_panel(row, image, "", key + "first")
            with right:
                settings = json.loads(row["enhancement"])
                prediction_panel(row, "retry_")
                retry_review = evidence_panel(row, enhance(image, settings), "retry_", key + "second")
                st.text("触发原因 · " + row["retry_trigger"])
                st.caption("  /  ".join(f"{SLIDERS[k]} {v}" for k, v in settings.items()))
            st.divider()
            decision_area = st.container()
        else:
            with left:
                original_review = image_panel(row, image, key + "first", readonly=False)
                if not row.get("fusion_audit"):
                    with st.expander("图像增强与再次识别", icon=":material/tune:"):
                        enhancement_panel(row, image, key)
            with right:
                prediction_panel(row, reviewing=True)
            decision_area = right
        with decision_area:
            decision_form(row, key, rows, queue, idx, original_review, retry_review)
        if row.get("fusion_audit"):
            fusion_panel(row, image)
        run_details(row)


def decision_form(row, key, rows, queue, idx, original_review, retry_review):
    """仅在主动保存时记录人工判断。内部状态名保持兼容历史工作簿。"""
    options = {}
    refused = valid_prediction(row) and not any(location(row))
    if valid_prediction(row):
        options["确认首轮"] = (("同意无法定位", "现有证据不足，保留未知") if refused else
                              ("同意当前结论", f"{row['country']} / {row['city']}"))
    if row["retry_status"] == "成功":
        options["采纳增强"] = ("采纳增强结果", f"{row['retry_country']} / {row['retry_city']}")
    options["修正"] = ("修改地点", "填写你确认的国家和城市")
    if not refused:
        options["未知"] = ("改为无法定位", "证据不足，人工判定国家和城市均未知")
    options["暂缓"] = ("稍后再看", "留在待抽查列表，之后再决定")

    def commit(undo=False):
        # 回调中读取输入框刚失焦时的最新值，写入成功后才切换会话里的记录。
        if undo:
            updated = dict(row, review_status=None, review_country=None, review_city=None,
                           review_comment=None, review_time=None, evidence_review=None, retry_evidence_review=None)
            route_review(updated)
        else:
            decision = state.get(key + "decision") or row["review_status"]
            if decision == "修正":
                country, city = state[key + "country"].strip(), state[key + "city"].strip()
                if not country or not city:
                    st.error("请填写修正后的国家和城市，不确定可填未知。")
                    return
            elif decision == "未知":
                country = city = "未知"
            elif decision in ("确认首轮", "采纳增强"):
                prefix = "retry_" if decision == "采纳增强" else ""
                country, city = row[prefix + "country"], row[prefix + "city"]
            else:
                country = city = ""
            updated = dict(row, review_status=decision, review_country=country, review_city=city,
                           review_comment=state[key + "comment"], review_time=now(),
                           evidence_review=original_review, retry_evidence_review=retry_review)
        new_rows = rows.copy()
        new_rows[idx] = updated
        try:
            if undo:
                save_review(new_rows)
                for field in list(state):
                    if field.startswith(key):
                        state.pop(field)
                state.notice = f"已撤回 {row['image_name']} 的人工意见。"
            else:
                save_and_continue(new_rows, queue, idx)
        except (OSError, ValueError) as error:
            st.error(f"保存失败，请重试。{error}")
            return
        state.rows = new_rows

    st.subheader("你的判断")
    if row.get("review_time"):
        saved_opinion(row)
        st.button("撤回意见", type="tertiary", key="undo-opinion", on_click=commit, args=(True,),
                  help="清除本图的人工判断、备注与逐框核验，保留原始预测、增强结果和盲审记录。")
    values = list(options)
    current = row["review_status"]
    with st.container(key="opinion"):
        decision = st.radio("选择处理方式", values, format_func=lambda k: options[k][0],
                            captions=[value[1] for value in options.values()],
                            index=values.index(current) if current in values else None,
                            key=key + "decision", width="stretch", label_visibility="collapsed")
    if decision == "修正":
        a, b = st.columns(2)
        a.text_input("修正国家", row.get("review_country") or "", key=key + "country", placeholder="填写国家")
        b.text_input("修正城市", row.get("review_city") or "", key=key + "city", placeholder="不确定填未知")
    note = st.text_area("备注（选填）", row.get("review_comment") or "", key=key + "comment",
                        placeholder="你发现了什么线索？", height=80)
    votes = any(v != "待核验" for data in (original_review, retry_review)
                for v in json.loads(data or "{}").values())
    label = "保存并查看下一张" if idx != queue[-1] else "保存意见"
    st.button(label, type="primary", width="stretch", key="save-opinion", on_click=commit,
              disabled=not (decision or votes or note.strip()))
    st.caption("人工意见单独保存，不改变模型预测、标准五列或评分。可只记录证据核验或备注。")


METRIC_HELP = {
    "完整定位率": "同时给出国家和城市的图片占比。只看是否给出了完整地点，不判断对错。",
    "部分或完全拒答": "有效预测中，只报国家或两级都答未知的占比。不计技术失败。",
    "候选分歧率": "两路都成功作答时，国家、城市或作答层级不同的占比。",
    "疑似过度推断占比": "已筛查且给出地点的融合结果中，有多少可能缺乏充分证据。需再核查原图。",
    "国家准确率": "有国家答案的图片中，国家答对的占比。未知也计作未命中。",
    "城市准确率": "有完整答案的图片中，国家和城市都答对的占比。只报国家也计作未命中。",
    "完整定位精确率": "在报出完整地点且有完整答案的图片中，国家和城市都正确的占比。",
    "正确时平均置信度": "完整地点答对时，系统给出的平均分。与答错时的均分比较，可看出系统是否能区分对错。",
    "错误时平均置信度": "报出了完整地点但国家或城市答错时的平均分。分数高的错误值得优先核查。",
}


def metric_label(label, short=None):
    """同一个提示可用鼠标、触屏或键盘查看。"""
    text = escape(short or label)
    description = escape(METRIC_HELP[label])
    return (f'<small>{text}<button type="button" class="metric-help" aria-label="{text}。{description}">'
            f'ⓘ</button><span role="tooltip">{description}</span></small>')


def metric_cards(metrics, css):
    cards = []
    hints = ["国家判断正确", "国家和城市都正确", "给出了具体城市", "报出的城市中答对"]
    for (label, value), hint in zip(metrics[:4], hints):
        score, _, sample = value.partition(" (")
        sample = sample.rstrip(")")
        cards.append(f'<div title="{escape(value)}">{metric_label(label)}'
                     f'<div class="score-number"><b>{escape(score.replace(".00%", "%"))}</b>'
                     f'<small>{escape(sample)}</small></div><small>{hint}</small></div>')
    confidence = []
    for (label, value), title in zip(metrics[4:], ("答对", "答错")):
        avg, _, sample = value.partition(" (n=")
        score = f"{float(avg):.1%}".replace(".0%", "%") if avg != "N/A" else "—"
        confidence.append(f'<div class="score-pair" title="{escape(value)}">{metric_label(label, title)}'
                          f'<small>{escape(sample.rstrip(")"))} 张</small><strong>{score}</strong></div>')
    st.html(f'<div class="{css}">' + "".join(cards) + '<div><small>平均置信度 · 城市级</small>'
            + "".join(confidence) + '</div></div>')


def _saved_matches(pairs, prediction_hash, answer_hash, cache, source):
    saved = smart_match.sample_matches(prediction_hash, answer_hash, pairs,
                                       rows=read_prediction_rows(source))
    if saved:
        return saved
    for route in ("api", "codex"):
        config = smart_match.settings(route)
        decisions = smart_match.cached_matches(pairs, config, cache)
        if len(decisions) == len(pairs):
            return smart_match.saved_result(config, decisions)
    return None


def _apply_matches(batch, result):
    state.smart_scoring = (batch, result)
    for key in ("local_comparison", "rematch", "confirm_request"):
        state.pop(key, None)


def _toggle_rematch(batch, enabled):
    # 打开的是新请求的设置。保留当前评分，旧确认和所选的 CLI 通道都不能自动沿用。
    state.pop("confirm_request", None)
    state.pop(f"error-backend-{batch}", None)
    state.rematch = batch if enabled else None


def _match_tokens(usage):
    return "　".join(f"{label} {usage[key] if usage[key] is not None else '未知'} Token"
                    for label, key in (("输入", "input_tokens"), ("输出", "output_tokens")))


def smart_panel(report, source, truth):
    """先提示可直接使用的判定。仅在明确确认新请求后发送地名。"""
    pairs = report.pending_pairs
    if state.get("local_only"):
        st.caption("仅本地评分 · 不发送地名，也不使用已有匹配。")
        return None
    if not pairs:
        st.caption("本地评分已完成，没有需要进一步核对的地名。")
        return None

    def identity(file):
        return file_hash(file) if isinstance(file, Path) else hashlib.sha256(file.getbuffer()).hexdigest()

    prediction_hash, answer_hash = identity(source), identity(truth)
    batch = request_key("match", prediction_hash, answer_hash)
    cache = RUNS / ".smart-match"
    previous, smart = state.get("smart_scoring", (None, None))
    if previous != batch:
        smart = None
    if smart and not smart.get("archive") and smart["config"] != smart_match.settings(smart["config"]["backend"]):
        smart = None
    active = smart if state.get("local_comparison") != batch else None
    saved = smart if smart and len(smart["decisions"]) == len(pairs) else None
    if not smart:
        saved = _saved_matches(pairs, prediction_hash, answer_hash, cache, source)
    if state.get("rematch") != batch or not saved:
        state.pop("rematch", None)
    refresh = state.get("rematch") == batch
    with st.container(border=True, gap="small"):
        heading, selector, action = st.columns([2, 2.6, 1.5], vertical_alignment="center")
        heading.subheader("智能地名匹配", help="只影响评分，不改写预测。")
        if saved and not refresh:
            used = saved["config"]
            origin = "随包记录" if saved.get("archive") else "本机记录"
            if not active:
                heading.caption(f"已有匹配 · {origin} · {len(saved['decisions'])} 组")
                selector.success("可直接使用，无需密钥，不调用模型。")
                action.button("查看智能评分" if smart else "使用已有匹配", width="stretch", type="primary",
                              on_click=_apply_matches, args=(batch, saved))
            else:
                heading.caption(f"已使用{origin} · {len(active['decisions'])} / {len(pairs)} 组")
                with selector:
                    backend_choice(batch=batch, purpose="智能地名匹配", label="匹配调用方式", disabled=True)
                action.button("恢复本地评分", width="stretch", on_click=state.update, kwargs={"local_comparison": batch})
            info, again = st.columns([4.6, 1.5], vertical_alignment="center")
            model = gpt_label(used["model"], used["effort"], used["backend"])
            if active:
                usage = active["usage"]
                reuse = "随包复用" if active.get("archive") else "复用缓存"
                info.caption(f"匹配来源 · {model}　新请求 {usage['requested']} 组　{reuse} {usage['cached']} 组　{_match_tokens(usage)}")
                if usage.get("warning"):
                    st.warning(usage["warning"])
            else:
                info.caption(f"匹配来源 · {model}　当前显示本地评分。")
            again.button("重新匹配", width="stretch", help="先选择调用方式，确认后才会重新核对全部地名。",
                         on_click=_toggle_rematch, args=(batch, True))
            return active

        heading.caption(f"{'重新匹配' if refresh else '本地评分'} · {len(pairs)} 组地名有差异")
        with selector:
            backend = backend_choice(batch=batch, purpose="智能地名匹配", label="匹配调用方式")
        config = smart_match.settings(backend)
        cached = {} if refresh else smart_match.cached_matches(pairs, config, cache)
        missing = [pair for pair in pairs if pair not in cached]
        billing = "使用 ChatGPT 订阅额度" if backend == "codex" else "按 API 用量计费"
        model = config["model"] + strength(config["effort"])
        scope = (f"确认后重新核对全部 {len(pairs)} 组" if refresh else
                 f"可复用 {len(cached)} 组，确认后仅核对剩余 {len(missing)} 组")
        st.caption(f"评审 C · {model}　{scope}预测与答案地名（含原名及备选译名），不发送图片。{billing}。")
        if refresh:
            action.button("取消重新匹配", width="stretch", on_click=_toggle_rematch, args=(batch, False))
        elif active:
            st.caption(f"上次已核对 {len(active['decisions'])} / {len(pairs)} 组　{_match_tokens(active['usage'])}")
            if active["usage"].get("warning"):
                st.warning(active["usage"]["warning"])
            action.button("恢复本地评分", width="stretch", on_click=state.update, kwargs={"local_comparison": batch})
        elif smart and smart["decisions"]:
            action.button("查看智能评分", width="stretch", on_click=_apply_matches, args=(batch, smart))
        blocked = not config["model"] or (backend == "api" and not os.getenv("OPENAI_API_KEY", "").strip())
        if blocked:
            st.caption("新请求需要配置所选模型及凭据。仍可查看本地分数和已有匹配。")
        with action:
            send = confirm_request("开始智能匹配", key=request_key(batch, config, missing, refresh),
                                   backend=backend, disabled=blocked, width="stretch")
        if send:
            with st.spinner(f"正在核对 {len(missing)} 组地名…"):
                decisions, usage = smart_match.resolve(missing, config, cache_dir=cache, refresh=refresh)
            if refresh and usage["failed"]:
                st.warning(f"重新匹配有 {usage['failed']} 组未完成，已保留原有匹配和当前评分。{_match_tokens(usage)}")
                return active
            usage = dict(usage, cached=usage["cached"] + len(cached))
            _apply_matches(batch, dict(config=config, decisions=cached | decisions, usage=usage))
            st.rerun()
    return active


def compare_predictions(matches, rows, current, batch):
    """同一答案的三路记录只展示最终一行。仅别名匹配不计入命中。"""
    labels = {"别名匹配": "城市未匹配", "未匹配": "城市未匹配", "拒答": "未给出城市"}
    groups = {label: [] for label in ("全部", "城市未匹配", "未给出城市", "城市命中")}
    for item in matches:
        if item["方案"] in ("融合", "单模型"):
            result = item["城市匹配"]
            groups["全部"].append(item)
            group = "城市命中" if result in HITS else labels.get(result, result)
            groups.setdefault(group, []).append(item)
    # 对照表按答案顺序排列。回看原图必须按文件名查找，不能用行号猜测。
    indices = {row["image_name"]: i for i, row in enumerate(rows)} if current else {}
    title, selector = st.columns([3, 1.3], vertical_alignment="center")
    title.subheader("逐张对照")
    old_batch, old_filter, start = state.get("comparison_view", (None, "全部", 0))
    if old_batch != batch or old_filter not in groups:
        old_filter, start = "全部", 0
        state.pop("comparison_filter", None)
    if "comparison_filter" not in state:
        state.comparison_filter = old_filter
    chosen = selector.selectbox("评估结果筛选", list(groups), key="comparison_filter",
                                format_func=lambda k: f"{k} · {len(groups[k])}", label_visibility="collapsed")
    data = groups[chosen]
    if chosen != old_filter or start >= len(data):
        start = 0
    state.comparison_view = (batch, chosen, start)
    summary = "，".join(f"{k} {len(v)} 张" for k, v in groups.items() if k != "全部" and v)
    if english():
        summary = " · ".join(f"{tr(k)} {len(v)}" for k, v in groups.items() if k != "全部" and v)
        st.caption(summary + (". Select a filename to see the image and evidence." if current else ""))
    else:
        st.caption(summary + "。" + ("点击文件名查看原图和定位依据。" if current else ""))
    if not data:
        st.caption("当前筛选下没有图片。")
        return
    widths = [1.2, 1.45, 1.45, 1.45, 2.2]
    for col, heading in zip(st.columns(widths), ("图片", "模型结果", "标准答案", "评分", "匹配理由")):
        col.caption(heading)
    size = 10
    for item in data[start:start + size]:
        name = item["图片"]
        photo, predicted, answer, score, reason = st.columns(widths, vertical_alignment="center")
        if name in indices:
            photo.button(name.replace("[", r"\["), type="tertiary", key=f"compare-{indices[name]}",
                         on_click=go, args=(DETAIL, ANALYSIS, indices[name]))
        else:
            photo.text(name)
        predicted.text(item["预测"].replace("/", " / ", 1))
        answer.text(item["参考"].replace("/", " / ", 1))
        badges = []
        for level in ("国家", "城市"):
            status = item[level + "匹配"]
            label = {"直接匹配": "命中", "别名匹配": "仅别名匹配", "拒答": "未作答"}.get(status, status)
            color = "" if status in HITS else "neutral" if status == "无标注" else "warn"
            badges.append(f'<span class="flag {color}">{level} {escape(label)}</span>')
        score.html("<br>".join(badges))
        reason.text(item["匹配理由"])
    if len(data) > size:
        count, prev, nxt = st.columns([4, 1, 1], vertical_alignment="center")
        count.caption(f"第 {start+1}–{min(start+size, len(data))} 张，共 {len(data)} 张")
        for column, label, pos in ((prev, "上一页", start-size), (nxt, "下一页", start+size)):
            column.button(label, disabled=not 0 <= pos < len(data), width="stretch",
                          on_click=state.update, kwargs={"comparison_view": (batch, chosen, pos)})


def inspect_group(group, name=None):
    """保留评分方式和答案，切回逐图对照。"""
    state.evaluation_tabs = SCORES
    state.analysis_pick = (group, name)


def shortcuts(key, groups, labels):
    with st.container(key="jump-" + key, horizontal=True, gap="small"):
        for label, hint in labels:
            count = len(groups.get(label, []))
            st.button(f"{label} · {count} 张", help=hint, key=f"jump-{key}-{label}", disabled=not count,
                      on_click=inspect_group, args=(label,))


def gallery(key, label, groups, rows, sources):
    """仅解码当前选项卡的少量缩略图，图名和模型输出不写入样式。"""
    names = groups.get(label, [])
    if not names:
        return
    indexed = {r["image_name"]: r for r in rows}
    st.markdown(f"**{label}**　·　点图片查看原图和依据")
    styles = []
    with st.container(key="gallery-" + key):
        slots = st.columns(min(len(names), 5))
        for i, (slot, name) in enumerate(zip(slots, names)):
            item = f"picture-{key}-{i}"
            if sources and name in indexed:
                try:
                    photo = load_image(original_bytes(sources, indexed[name]))
                    photo.thumbnail((380, 224))
                    styles.append(f'.st-key-{item} button {{background-image:url("{encode_image(photo)}")}}')
                except (KeyError, OSError, ValueError):
                    pass
            slot.button(name.replace("[", r"\["), key=item, on_click=inspect_group, args=(label, name),
                        width="stretch", help="逐图查看 " + name)
    if styles:
        st.html("<style>" + "".join(styles) + "</style>")


def report_details(report, rows, current, batch):
    if report.matches:
        with st.expander("全部图片的评分明细", icon=":material/table_rows:"):
            with st.container(key="comparison", gap=None):
                compare_predictions(report.matches, rows, current, batch)
    with st.expander("地名匹配与原名、别名"):
        if any(r.get(k) for r in rows for k in ("country_original", "city_original", "country_aliases", "city_aliases")):
            st.caption("仅原名或别名命中不计入主指标。")
            for label, value in report.alias_metrics.items():
                st.caption(f"{label}　主名称　{report.metrics[label]}　·　含别名　{value}")
        st.dataframe(report.matches, hide_index=True, width="stretch")
    if report.scenes:
        with st.expander("分场景表现"):
            st.dataframe(report.scenes, hide_index=True, width="stretch")
    with st.expander("完整报告 · 拒答、证据核验和" + ("融合对比" if report.fusion else "增强对比")):
        st.code(report.text, language=None, wrap_lines=True)


def fusion_comparison(report, rows, sources, groups, active, *, readonly=False):
    st.subheader("两路独立预测与融合，答对了多少？")
    if not report or not report.fusion:
        st.caption("载入标准答案后可比较命中率。可在「逐图对照」切换两路预测和融合结果。")
        return
    st.caption("三组使用同一份标准答案。准确率看全部有答案的图片，精确率只看给出了完整地点的图片。")
    fields = ["方案", "国家准确率", "城市准确率", "完整定位率", "完整定位精确率"]
    st.dataframe(report.fusion, column_order=fields, hide_index=True, width="stretch")
    # 未报城市、技术失败和空标注都不是误报。
    wrong = Counter(m["方案"] for m in report.matches if m["城市匹配"] in ("别名匹配", "未匹配")
                    and m["方案"] in ("定位 A", "定位 B", "融合"))
    if report.errors.fusion:
        st.html('<div class="match-note">在报出城市且有完整标注的图片中，'
                f'未匹配的有 <b>A {wrong["定位 A"]} 张</b>、<b>B {wrong["定位 B"]} 张</b>、'
                f'<b>融合 {wrong["融合"]} 张</b>。可查看下方图片核对异译或真实偏差。</div>')
    if not readonly:
        shortcuts("pair", groups, [("两路命中后未报城市", "两路都答对城市，融合只报国家或拒答。"),
                                   ("候选分歧", "两路给出的地点或作答层级不同。")])
        if active:
            gallery("pair", "两路命中后未报城市", groups, rows, sources)
    if report.errors.fusion:
        with st.expander("按模型查看融合前后的变化"):
            for line in fusion_summary(report.errors.fusion):
                st.text(line)
            st.caption(FUSION_NOTE)
            st.dataframe(report.errors.fusion, hide_index=True, width="stretch")
    with st.expander("模型配置与辅助评分"):
        if report.judge_info:
            st.caption(report.judge_info)
        st.caption("辅助评分还接受原名或别名，不改变主指标。")
        st.dataframe(report.fusion, hide_index=True, width="stretch")


def choose_answers(rows):
    batch = str(state.path)
    indexed = {r["image_name"]: r for r in rows}
    # 单独保存本次上传，离开评估页查看详情后仍能对照同一份答案。
    previous, saved = state.get("uploaded_truth", (None, None))
    if batch != previous:
        saved = None
    key = f"truth-main-{state.path.parent.name}"
    st.caption("自动匹配 data 目录下的答案表，核对文件名和图片摘要。也可以上传本批的 CSV / XLSX。")
    upload = st.file_uploader("标准答案", type=["csv", "xlsx"], key=key,
                              on_change=state.pop, args=("uploaded_truth", None))
    if upload:
        check_answers(indexed, upload)
        state.uploaded_truth = (batch, upload)
        return upload
    if saved:
        check_answers(indexed, saved)
        st.caption(f"当前使用 {saved.name}。")
        st.button("移除上传的答案", on_click=state.pop, args=("uploaded_truth", None))
        return saved
    if st.button("使用匹配的答案表", width="stretch", icon=":material/fact_check:"):
        state.match_batch = True
    if state.get("match_batch"):
        truth = matching_answers(indexed)
        if truth:
            st.button("移除匹配", on_click=state.update, kwargs={"match_batch": False})
        return truth
    return None


def screening_panel(rows, current, *, show_distribution=True):
    metrics = screening_summary(rows)
    st.subheader("自动风险筛查")
    st.caption(f"共 {len(rows)} 张 · 风险提示用于安排复核顺序，不能据此判定定位错误。")
    cards = []
    bases = ("全部图片", "有效预测", "两路均有效", "已筛查且报出地点")
    for (label, (hits, total)), base in zip(metrics.items(), bases):
        rate = f"{hits / total:.1%}" if total else "—"
        sample = f"{hits} / {total} 张 · {base}" if total else "无适用记录"
        cards.append(f"<div>{metric_label(label)}<b>{rate}</b><small>{sample}</small></div>")
    st.html('<div class="outcomes cards screening">' + "".join(cards) + "</div>")
    checks = []
    for label, base in ((OVER_REFUSAL, "两路均有效且融合仅报国家或完全拒答"), (LARGE_BOX, "首轮结果含有效证据框")):
        hits, total = metrics.get(label, (0, 0))
        if total:
            checks.append(f"{base}的 {total} 张中，{hits} 张{label}")
    if checks:
        st.caption("独立复核提示　·　" + "。".join(checks) + "。这些提示不计入疑似过度推断。")
    if show_distribution:
        outcome_chart(rows, stacked=True)
    groups = result_groups(rows)
    if current and (groups[RISK] or groups[DISAGREE]):
        with st.container(horizontal=True):
            for group in (RISK, INFERENCE, OVER_REFUSAL, LARGE_BOX, DISAGREE):
                if group == INFERENCE and groups[RISK] == groups[INFERENCE]:
                    continue
                if groups[group]:
                    label = "风险图片" if group == RISK else group
                    st.button(f"查看{label} · {len(groups[group])}", on_click=go, args=(RESULTS, group))
    elif not current and (groups[RISK] or groups[DISAGREE]):
        notes = []
        for row in rows:
            risk = screen(row)
            if risk.alerts or risk.disagreement:
                notes.append({"图片": row["image_name"], "候选分歧": "有" if risk.disagreement else "—",
                              "风险提示": " · ".join(risk.alerts) or "—", "依据": risk.reason or risk.over_refusal_reason or "—"})
        st.dataframe(notes, hide_index=True, width="stretch")
    if not metrics["疑似过度推断占比"][1]:
        st.caption("本批没有可计算疑似过度推断占比的记录。该项仅统计已筛查且报出地点的融合结果。")


def review_summary(rows):
    with st.expander("用量与审核记录"):
        st.caption(batch_info())
        if rows[0].get("fusion_audit"):
            counts = Counter(json.loads(row["fusion_audit"])["decision"] for row in rows)
            st.subheader("融合裁决")
            st.caption("　·　".join(f"{name} {total} 张" for name, total in counts.items()))
        st.html(token_table(rows, "本批 Token 用量"))
        st.caption("按本批实际请求统计，含重试和增强识别。复用的历史预测不重复计算。")
        translations = Counter(translation_display(r)[0] for r in rows if r.get("translation_status"))
        if translations:
            st.caption("首轮地名翻译　·　" + "　·　".join(f"{status} {n} 张" for status, n in translations.items()))
        count = sum(map(pending, rows))
        checked = sum(bool(r.get("review_time")) for r in rows)
        st.caption(f"已保存人工意见 {checked} 张　·　待抽查 {count} 张（可选）")
    with st.expander("研究工具 · 拒答盲审与外部评估"):
        refusals = [r for r in rows if is_refusal(r)]
        votes = sum(bool(r.get("blind_level")) for r in refusals)
        st.caption(f"已判断 {votes} / {len(refusals)} 张。先隐藏模型答案，独立判断定位层级。已看过结果时可请同事从历史运行进入。")
        label = "查看盲审结果" if votes and votes == len(refusals) else "继续盲审" if votes else "开始盲审"
        with st.container(horizontal=True):
            st.button(label, disabled=not refusals, on_click=go, args=(REVIEW, BLIND))
            st.button("评估外部预测文件", on_click=go, args=(ANALYSIS, "external"))


def inspect_demo(group, name):
    state["demo-tabs"] = SCORES
    state.demo_pick = (group, name)


def demo_page():
    """快速浏览不切换批次。主动进入复核时再读取最新的工作簿。"""
    back, review, download = st.columns([4, 1.4, 1.25], vertical_alignment="center")
    back.button("返回历史运行", type="tertiary", icon=":material/arrow_back:", on_click=go, args=(HISTORY,))
    report, rows, sources = history_demo.summary()
    review.button("人工复核", icon=":material/edit:", width="stretch", type="primary",
                  on_click=review_example)
    with download.popover("导出示例", icon=":material/download:", width="stretch") as menu:
        menu.download_button("下载评估报告", report.text, "evaluation.txt", on_click="ignore")
        menu.download_button("下载完整工作簿", history_demo.TABLE.read_bytes(), "results.xlsx", on_click="ignore")
        menu.download_button("下载答案表", history_demo.ANSWERS.read_bytes(), "answers.csv", on_click="ignore")
        error_download = st.container()
    metric_cards(list(report.metrics.items()), "outcomes cards main-scores")
    scores, errors, fusion, risks, audit, calibration = st.tabs(
        [SCORES, ERRORS, COMPARISON, RISKS, "AI 辅助审核", CALIBRATION], key="demo-tabs", on_change="rerun")
    if scores.open:
        with scores:
            group, focus = state.pop("demo_pick", (None, None))
            image_viewer(rows, report, sources, "demo-v9", key="demo", group=group, focus=focus)
            report_details(report, rows, False, ("demo", report.match_info))
    if errors.open:
        with errors:
            error_panel(report, sources, None, "demo", export=error_download, inspect=inspect_demo, readonly=True)
    if fusion.open:
        with fusion:
            fusion_comparison(report, rows, sources, {}, True, readonly=True)
    if risks.open:
        with risks:
            screening_panel(rows, False)
    if audit.open:
        with audit:
            history_demo.audit(report)
    if calibration.open:
        with calibration:
            history_demo.calibration(report)


def review_example():
    name = state.get("av-demo-name") if state.get("demo-tabs") == SCORES else None
    state.pending = ("review", history_demo.EXAMPLE, name)


def analysis():
    current = "rows" in state and not state.get("external_scoring")
    sources = state.sources if current else {}
    with st.container(key="report-head", gap="small"):
        if "rows" in state:
            title, back, calibrate, settings, export = st.columns([3.6, 1.35, 1.45, 1.2, 1], vertical_alignment="center")
            back.button("返回定位结果", icon=":material/arrow_back:", type="tertiary", on_click=go, args=(RESULTS,))
            if not current:
                back.button("评估当前批次", type="tertiary", on_click=go, args=(ANALYSIS,))
        else:
            title, calibrate, settings, export = st.columns([4, 1.55, 1.3, 1.15], vertical_alignment="center")
        title.title(ANALYSIS if current else "评估外部预测文件")
        if current:
            source, rows = state.path, state.rows
            with settings.popover("评分设置", icon=":material/tune:", width="stretch"):
                with st.expander("更换答案表", expanded=not state.get("match_batch")):
                    truth = choose_answers(rows)
        else:
            st.caption("载入表格后在本机评分，不发送地名。智能地名匹配需单独确认。")
            prediction, answer = st.columns(2)
            source = prediction.file_uploader("预测文件", type=["csv", "xlsx"], key="external-predictions", help="支持标准五列预测表、完整单表和旧版双表 XLSX。")
            truth = answer.file_uploader("标准答案（可选）", type=["csv", "xlsx"], key="external-truth")
            if not source:
                state.pop("smart_scoring", None)
                st.info("请选择预测文件，或从「历史运行」打开已有批次。离线评估无需模型密钥。")
                return
            rows = read_prediction_rows(source)
            if not rows:
                st.warning("预测文件没有数据行。")
                return
        batch = source.parent.name if current else source.file_id
        calibrate.button(CALIBRATION, icon=":material/balance:", key="open-calibration", width="stretch",
                         on_click=state.update, kwargs={"evaluation_tabs": CALIBRATION},
                         help="检查这批分数是否可靠，或生成新图可用的参数。")
        smart = None
        audit_root = source.parent / "ai_review" if current else RUNS / ".ai-review"
        report = evaluate_report(source, truth, audit_root=audit_root) if truth else None
        if report:
            smart = smart_panel(report, source, truth)
            if smart:
                report = evaluate_report(source, truth, smart=smart, audit_root=audit_root)
            text = report.text
            method = "智能地名匹配" if smart and smart["decisions"] else "本地评分"
            title.caption(f"{len(report.answers)} 张　·　{method}　·　已匹配 {truth.name}　·　仅计首轮预测")
        else:
            state.pop("smart_scoring", None)
            st.caption("需要标准答案才能计算准确率。")
            title.caption(f"{len(rows)} 张　·　暂无标准答案，可查看图片、定位层级与风险。")
            text = screening_text(rows) + "\n\n未载入标准答案，不计算定位准确率。"
            if current and (usage := token_report(rows)):
                text += "\n\n本批模型用量\n" + usage
        with export.popover("导出", icon=":material/download:", type="primary", width="stretch") as menu:
            menu.download_button("导出评估报告", text, "evaluation.txt", mime="text/plain", width="stretch",
                               icon=":material/description:", on_click="ignore")
            if report:
                error_download = st.container()
            if current:
                snapshot = [r.copy() for r in rows]
                for label, filename, short in (("完整工作簿", "results.xlsx", False), ("标准五列", "predictions.xlsx", True)):
                    st.download_button(label, lambda mode=short: workbook_bytes(snapshot, standard_only=mode),
                                       filename, mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                       width="stretch", icon=":material/table_view:", on_click="ignore")
            st.caption("导出覆盖整批，不受当前图片筛选或人工复核影响。")
        if report:
            metric_cards(list(report.metrics.items()), "outcomes cards main-scores")
        else:
            outcome_chart(rows)
    tabs = [SCORES, ERRORS, RISKS, CALIBRATION]
    if any(row.get("fusion_audit") for row in rows):
        tabs.insert(2, COMPARISON)
    if state.get("evaluation_tabs") not in tabs:
        default = state.get("report_tab", SCORES)
        state.evaluation_tabs = default if default in tabs else SCORES
    panels = dict(zip(tabs, st.tabs(tabs, key="evaluation_tabs", on_change="rerun")))
    state.report_tab = state.evaluation_tabs
    hint = "在「评分设置 → 更换答案表」上传标准答案。" if current else "请在上方上传标准答案。"
    groups = image_groups(rows, report)
    scope = (batch, getattr(truth, "file_id", getattr(truth, "name", "")))
    with panels[SCORES]:
        if not report:
            st.caption("查看准确率时，" + hint)
        if panels[SCORES].open:
            group, focus = state.pop("analysis_pick", (None, None))
            choice = image_viewer(rows, report, sources, scope, group=group, focus=focus,
                                  on_detail=(lambda idx: go(DETAIL, ANALYSIS, idx)) if current else None)
            selected = next((r for r in rows if r["image_name"] == choice), None)
            if selected:
                validation_log(selected)
                if current and failed_review(selected):
                    st.button("去结果页补跑评审", on_click=go, args=(RESULTS, "技术失败"))

    if COMPARISON in panels:
        with panels[COMPARISON]:
            fusion_comparison(report, rows, sources, groups, panels[COMPARISON].open)
    if report:
        with panels[SCORES]:
            report_details(report, rows, current, (*scope, method))
    with panels[ERRORS]:
        if not report:
            st.info("错误分析需要标准答案。" + hint + "没有答案时可查看「可定位性与风险」。")
        else:
            st.subheader("先看报出城市却未匹配的图片")
            st.caption("异译或行政层级不同也可能导致未匹配。只报国家和完全拒答需结合原图判断。")
            shortcuts("errors", groups, [("城市未匹配", "报出了城市，未匹配标准答案。"),
                       ("仅国家", "只给出了国家。"), ("完全拒答", "国家和城市均未知。"),
                       ("技术失败", "未得到有效结果，不算主动拒答。")])
            if panels[ERRORS].open:
                gallery("cases", "典型案例", groups, rows, sources)
            choice = error_panel(report, sources, RUNS / ".error-analysis", batch, export=error_download, inspect=inspect_group)
            if current and choice:
                index = next((i for i, row in enumerate(rows) if row["image_name"] == choice), None)
                if index is not None:
                    st.button("查看证据", on_click=go, args=(DETAIL, ANALYSIS, index), icon=":material/image_search:")
    with panels[RISKS]:
        if panels[RISKS].open:
            audit_panel(audit_root, {r["image_name"]: r for r in rows}, sources, key="analysis-" + batch,
                        answers=report.answers if report else None)
            st.subheader("人工审核")
            notes = report.refusal_lines if report else []
            if notes:
                st.text("\n".join(notes).strip())
            elif not report:
                st.caption("核对合理拒答比例需要标准答案和独立审核。")
            else:
                st.caption("人工合理拒答比例未测。需要独立盲审或人工可定位性标注。")
            evidence_progress(rows)
            if current:
                st.button("人工复核（可选）", on_click=go, args=(REVIEW,))
        st.subheader("哪些图片值得再看一眼？")
        st.caption("只提示值得核对的线索。风险可重叠，不代表定位错误。")
        shortcuts("risks", groups, [("风险提示", "合并各类风险，同一张图只算一次。"),
                                     (OVER_REFUSAL, "两路有共同线索，融合未报国家或城市。"),
                                     ("依赖可移动线索", "物品来源与现场可能不同。")])
        if report:
            outcome_chart(rows, stacked=True)
        if panels[RISKS].open:
            gallery("risks", "风险提示", groups, rows, sources)
        with st.expander("风险统计、分母与重叠情况"):
            screening_panel(rows, current, show_distribution=False)
        if current:
            review_summary(rows)
    if panels[CALIBRATION].open:
        with panels[CALIBRATION]:
            calibration_tools(source, rows, truth, current, smart=smart,
                              stats=report.calibration if report else None)


def navigation(page, locked, busy):
    with st.container(key="masthead", horizontal=True, vertical_alignment="center", gap="small"):
        st.html('<div class="brand">反诈图像定位</div>')
        for label, target, key, icon in [("新建批次", IMPORT, "nav1", "add"),
                                         (HISTORY, HISTORY, "history-link", "history"),
                                         (SETTINGS, SETTINGS, "settings-link", "settings")]:
            st.button(label, key=key, icon=f":material/{icon}:", type="tertiary",
                      on_click=go, args=(target,), disabled=locked or busy or page == target)
        st.button("中文" if english() else "English", key="switch-language", type="tertiary",
                  icon=":material/language:", on_click=toggle_language, disabled=busy)
    if locked:
        info, leave = st.columns([5, 1], vertical_alignment="center")
        info.caption("已提交的判断自动保存，可从历史运行继续。")
        leave.button("退出盲审", on_click=exit_blind, width="stretch")
        return
    if os.getenv("GEO_TRACE") == "1":
        st.warning("已开启外部追踪，输入和输出可能发送至 LangSmith。")


def main():
    busy = "pending" in state
    page = RESULTS if busy else state.get("page", IMPORT)
    refusals = [i for i, row in enumerate(state.get("rows", [])) if is_refusal(row)]
    if refusals:
        random.Random(state.path.parent.name).shuffle(refusals)
    locked = (page == REVIEW and state.get("scope") == BLIND
              and any(not state.rows[i].get("blind_level") for i in refusals))
    # 表单与运行进度分别占位。长任务期间立即移除前一页，避免残留旧的预览、下载或启动按钮。
    navigation(page, locked, busy)
    # 从页底打开另一视图时回到标题。只在切页时执行，筛选和填写意见保持当前位置。
    anchor = st.empty()
    if state.get("visible_page") != (page, busy) or "next_index" in state:
        state.visible_page = (page, busy)
        # 同一段 HTML 会被前端复用。只附加本机生成的序号，绝不插入文件或模型内容。
        anchor.html(f"""<script>
            // {time.monotonic_ns()}
            requestAnimationFrame(() => document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0))
        </script>""", unsafe_allow_javascript=True)
    page_slot = st.empty()
    with page_slot.container():
        if busy:
            open_batch()
        else:
            show_page(page, refusals, locked)


def show_page(page, refusals, locked):
    if not locked and "notice" in state:
        st.success(state.pop("notice"))
    if page == HISTORY:
        back = heading(HISTORY, "随包示例可离线查看。自己的批次保存在本机，可随时恢复。", "rows" in state)
        if back:
            back.button("返回本批结果", on_click=go, args=(RESULTS,), width="stretch")
        history_panel()
    elif page == history_demo.DEMO:
        history_demo.ensure_example(RUNS)
        demo_page()
    elif page == PROGRESS:
        progress_page()
    elif page == LIVE_DETAIL:
        live_detail()
    elif page == RESULTS:
        overview()
    elif page == EXPORT:
        export_page()
    elif page == DETAIL:
        detail()
    elif page == SETTINGS:
        settings_panel()
    elif page == REVIEW:
        review(refusals, locked)
    elif page == ANALYSIS:
        analysis()
    else:
        batch_form()


try:
    main()
except (ConfigurationError, ValueError, KeyError, BadZipFile, OSError, IndexError) as error:
    st.error(f"操作未完成，请检查文件与配置。{error}")
    st.button("返回历史运行", on_click=go, args=(HISTORY,))
