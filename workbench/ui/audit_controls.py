"""审核操作区。浏览、切换范围和上传材料都只做本地检查。"""

import hashlib
import os
from pathlib import Path
from zipfile import BadZipFile

from workbench.ui.i18n import st

from evaluate import read_tables
from workbench.common.sample_images import same_image
from workbench.common.token_usage import analysis_usage, gpt_label
from workbench.evaluation import audit, audit_model
from workbench.evaluation.place_text import valid_prediction
from workbench.evaluation.review import archive_votes, review_digest
from workbench.location.images import SUPPORTED_EXTENSIONS
from workbench.ui.ai_review import review_panel
from workbench.ui.confirmation import confirm_request
from workbench.ui.error_ui import backend_choice


def _sources(key, records, sources):
    missing = {n for n, row in records.items() if valid_prediction(row)
               and (n not in sources or (isinstance(sources[n], Path) and not sources[n].is_file()))}
    if not missing:
        return sources, records
    files = st.file_uploader("补充同名原图", accept_multiple_files=True,
                             type=sorted(ext[1:] for ext in SUPPORTED_EXTENSIONS), key=key + "-photos")
    if not all(r.get("image_sha256") for r in records.values()):
        st.caption("标准五列没有证据框，只能做盲审。缺少图片摘要时，请一次补齐有效预测的同名原图，以便切换范围时复用。")
    uploaded = {f.name: f.getvalue() for f in files}
    if len(uploaded) != len(files):
        raise ValueError("原图文件名重复，请检查后重新选择。")
    sources, records = dict(sources), dict(records)
    for name in missing.intersection(uploaded):
        row = records[name]
        digest = hashlib.sha256(uploaded[name]).hexdigest()
        if row.get("image_sha256") and not same_image(digest, row["image_sha256"]):
            raise ValueError(f"{name} 与预测时的原图不一致，未送审。")
        sources[name] = uploaded[name]
        records[name] = dict(row, image_sha256=row.get("image_sha256") or digest)
    return sources, records


def _answers(key, records):
    saved = key + "-last-answers"
    upload = st.file_uploader("标准答案（可选，仅本机核对）", type=["csv", "xlsx"], key=key + "-answers",
                              on_change=st.session_state.pop, args=(saved, None),
                              help="使用原来的国家、城市答案表即可。可在判读后补传，无需重跑。")
    if not upload:
        if saved in st.session_state:
            st.button("移除本次会话的答案", key=key + "-clear", on_click=st.session_state.pop, args=(saved, None))
        return st.session_state.get(saved)
    answers, _ = read_tables(upload, prediction=False)
    if records.keys() != answers.keys() or not audit.compatible(records, answers):
        raise ValueError("答案表与本批图片不一致，请核对文件名、图片摘要和样本数。")
    st.session_state[saved] = answers
    return answers


def audit_panel(root, records, sources, *, key, answers=None, overview=False):
    """入口独立于定位、智能地名匹配和人工盲审。"""
    key += "-" + review_digest(records)
    st.subheader("AI 辅助审核")
    last, usage, errors = st.session_state.get("last_ai_audit", (None, "", {}))
    if last == key:
        st.session_state.pop("last_ai_audit")
        st.caption(usage)
        if errors:
            _issues(errors)
    try:
        if overview and not archive_votes(records):
            answers = _answers(key, records)
        if not audit.compatible(records, answers):
            st.warning("标准答案中的图片摘要与预测表不一致，未关联 AI 审核。")
            return
        result = audit.saved_review(root, records, answers)
        # 已完成时先展示已有报告。只在用户选择调整时准备增量审核。
        if (result and len(result["blind"]) == result.get("blind_total", len(result["blind"]))
                and len(result["frames"]) == result.get("frame_total", len(result["frames"]))):
            report = st.container()
            if not st.toggle("调整审核范围或模型", key=key + "-options"):
                with report:
                    review_panel(result, key=key + "-saved")
                return
        sources, bound = _sources(key, records, sources)
        if any(not row.get("image_sha256") and valid_prediction(row) for row in bound.values()):
            st.info("请补充同名原图，系统会在本机核对图片后列出审核范围。")
            return
        if bound is not records:
            result = audit.saved_review(root, bound, answers)
        _controls(root, bound, sources, key, answers, result, last == key and bool(errors))
    except (OSError, ValueError, BadZipFile, KeyError, TypeError) as exc:
        st.error(f"未能完成 AI 审核。{exc}")


def _controls(root, records, sources, key, answers, result, displayed_errors):
    full = st.radio("审核范围", ["标准审核", "全量审核"], horizontal=True, key=key + "-scope",
                    index=int(bool(result and result.get("full"))),
                    on_change=st.session_state.pop, args=("confirm_request", None),
                    captions=["盲审拒答图，核验全部有效证据框", "再盲审已作答图片，检查是否推断过度"]) == "全量审核"
    selected = backend_choice(batch=key, purpose="AI 辅助审核", label="审核调用方式")
    config = audit_model.settings(selected)
    plan = audit.Plan(root, records, config, full=full, answers=answers)
    st.caption("审核模型　" + gpt_label(config["model"], config["effort"], selected))
    n = len(plan.blind)
    all_boxes = sum(map(len, plan.boxes.values()))
    pictures = sum(k == "blind" for k, _ in plan.pending)
    crops = sum(len(plan.boxes[n]) for k, n in plan.pending if k == "evidence")
    st.write(f"盲审 {n} 张　·　核验 {all_boxes} 个框（{len(plan.boxes)} 张）")
    if pictures < n or crops < all_boxes:
        st.caption(f"已复用 {n - pictures} 张盲审、{all_boxes - crops} 个证据框。")
    if plan.errors and not displayed_errors:
        _issues(plan.errors)
    # 只按当前控件的范围和通道展示，切回标准范围不丢弃已完成的全量判断。
    actions = st.container()
    if plan.data["calls"] or plan.archived:
        report = audit.review_for(plan.data, records, answers, full=full)
        if report:
            review_panel(report, key=key + "-selected")
    with actions:
        _launch(plan, result, config, sources, key, pictures, crops, answers)


def _launch(plan, result, config, sources, key, pictures, crops, answers):
    selected = config["backend"]
    if not plan.pending:
        if plan.blind or plan.boxes:
            st.success("所选范围已审核，无需再次调用。")
        else:
            st.info("本范围没有可审核的图片或证据框。")
        return
    if result and result.get("config") and result["config"] != config:
        st.info("此前使用过其他审核配置。新配置下的判读会单独保存。")
    if not answers and not plan.archived:
        st.caption("暂未提供答案，仍可判读和核验。补充标准答案后可计算合理拒答比例。")
    available = {name for name, src in sources.items() if src and (not isinstance(src, Path) or src.is_file())}
    missing = {n for _, n in plan.pending if n not in available}
    if missing:
        st.info(f"还缺 {len(missing)} 张原图，请补齐后开始。")
        return
    charge = "使用订阅额度，不会切换至 API" if selected == "codex" else "可能产生 API 费用"
    st.warning(f"将向 OpenAI 发送 {pictures} 张去除元数据的原图和 {crops} 个裁图及对应描述，"
               f"最多 {len(plan.pending)} 次请求。请确认有权发送这些内容。{charge}。"
               "不发送标准答案或定位结论。")
    disabled = not config["model"] or (selected == "api" and not os.getenv("OPENAI_API_KEY", "").strip())
    if disabled:
        st.caption("请在 .env 配置审核模型和所选方式的凭据，再重启工作台。")
    button = "继续 AI 审核" if plan.data["calls"] else "开始 AI 审核"
    # 请求范围、原图或通道变化后，旧按钮事件不能触发新任务。
    if not confirm_request(button, key=key + plan.identity, backend=selected,
                           disabled=disabled, icon=":material/fact_check:"):
        return
    bar = st.progress(0, text="正在准备 AI 审核")

    def update(index, total, kind):
        bar.progress((index - 1) / total, text=f"{kind}　{index} / {total}　·　逐项保存，请保持页面打开")

    try:
        calls, errors = plan.run(sources, update)
    except BlockingIOError:
        st.warning("本批已有审核正在运行，请稍后查看。")
        return
    finally:
        bar.empty()
    st.session_state["last_ai_audit"] = (key, analysis_usage(calls, "本次 AI 审核"), errors)
    st.rerun()


def _issues(errors):
    st.warning(f"{len(errors)} 项未完成。{next(iter(errors.values()))}")
    if len(errors) > 1:
        st.dataframe([{"任务": k, "原因": v} for k, v in errors.items()], hide_index=True, width="stretch")
