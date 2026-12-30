"""评估完成后的错例页。仅在确认深度分析后发送错例。"""

import hashlib
import json
import os
from pathlib import Path

from workbench.ui.i18n import st

from workbench.evaluation import error_analyst as analyst
from workbench.common.sample_images import image_identity, same_image
from workbench.evaluation.error_report import (
    CHECKS, HYPOTHESIS_NOTE, SCOPE_NOTE, case_context, case_row, markdown_report
)
from workbench.location.images import SUPPORTED_EXTENSIONS
from workbench.ui.confirmation import confirm_request
from workbench.common.token_usage import analysis_usage, gpt_label
from workbench.location.vlm import ConfigurationError


GPT_LABELS = {"api": "OpenAI API", "codex": "本机 Codex CLI"}


def _change_route():
    st.session_state.pop("confirm_request", None)


def backend_choice(*, batch=None, purpose="错误分析", label="GPT 调用方式", disabled=False):
    """每个功能独立选择，默认 API。只在同一表单内保留用户主动选择的通道。"""
    key = "gpt_backend" if batch is None else f"error-backend-{batch}"
    choice = st.radio(label, list(GPT_LABELS.values()), key=key, horizontal=True,
                      on_change=_change_route, disabled=disabled,
                      help=f"仅影响本次{purpose}。" if batch is not None else "用于新批次的地名翻译和融合评审。其他功能单独选择。")
    return "codex" if choice == GPT_LABELS["codex"] else "api"


def codex_notice(config):
    model = config.get("judge") or config["model"]
    name = "GPT-6.3 Astra" if model == "gpt-6.3-astra" else model
    effort = config["effort"].capitalize()
    return f"{name} · {effort} 使用 ChatGPT 订阅额度，由 OpenAI 云端处理，失败时不回退到 API。"


def codex_ready():
    """只检查本机登录状态，不发模型请求。离线浏览和读缓存不依赖登录。"""
    from workbench.common.codex_gpt import check_login

    try:
        check_login()
    except ConfigurationError as exc:
        st.warning(str(exc))
        return False
    return True


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _prepare(selected, sources, config, cache, mode):
    results, pending, issues = {}, [], {}
    fingerprints = []
    for case in selected:
        name, source = case.name, sources.get(case.name)
        recorded = {image_identity(str(h).strip().lower()) for h in
                    (case.row.get("image_sha256"), case.answer.get("SHA-256")) if h}
        if isinstance(source, bytes):
            recorded.add(image_identity(_digest(source)))
        context = case_context(case)
        fingerprints.append((name, sorted(recorded), context))
        if len(recorded) > 1:
            issues[name] = "图片摘要与预测或标准答案不一致"
            continue
        digest = next(iter(recorded), "")
        if digest and (saved := analyst.lookup(cache, config, context, digest)):
            results[name] = saved
        elif source is None or not digest:
            issues[name] = "缺少同名原图"
        else:
            pending.append((name, source, context, digest))
    identity = _digest(json.dumps([mode, config, fingerprints], sort_keys=True).encode())
    return results, pending, issues, identity


def _run(pending, config, cache, results):
    failed, calls = {}, list(results.values())
    progress = st.progress(0, text="正在核对原图")
    for i, (name, source, context, digest) in enumerate(pending, 1):
        progress.progress((i - 1) / len(pending), text=f"正在分析第 {i} / {len(pending)} 张")
        try:
            data = source.read_bytes() if isinstance(source, Path) else source
            if not same_image(_digest(data), digest):
                failed[name] = "原图内容已改变，已跳过"
                continue
            result = analyst.analyze(cache, config, context, data)
            results[name] = result
            calls.append(result)
        except OSError:
            failed[name] = "原图不可读取，已跳过"
        except analyst.AnalysisError as exc:
            failed[name] = str(exc)
            calls.append(dict(input_tokens=exc.input_tokens, output_tokens=exc.output_tokens))
            if exc.stop:
                break
    progress.empty()
    return failed, analysis_usage(calls)


def _deep(mode, selected, sources, cache, batch):
    backend = backend_choice(batch=batch)
    config = analyst.settings(backend)
    cli = config.get("backend", "api") == "codex"
    if cli:
        st.caption(codex_notice(config))
    sources = dict(sources)
    if any(c.name not in sources for c in selected):
        files = st.file_uploader("补充同名原图（仅深度分析需要）", accept_multiple_files=True,
                                 type=sorted(ext[1:] for ext in SUPPORTED_EXTENSIONS), key=f"error-originals-{batch}")
        extra = {file.name: file.getvalue() for file in files}
        if len(extra) != len(files):
            st.warning("请选择文件名不重复的原图。")
            return {}
        if not sources:
            st.caption("有图片摘要时同时校验摘要。仅有文件名时，请确认同名文件就是本次预测的原图。")
        sources = extra | sources
    results, pending, issues, identity = _prepare(selected, sources, config, cache, mode)
    # 仅保存本轮用量与失败提示，成功内容由逐图缓存恢复，换答案或范围后不会串用。
    last, failed, usage = st.session_state.get("last_error_analysis", (None, {}, ""))
    if last != identity:
        failed, usage = {}, ""
    model = gpt_label(config["model"], config["effort"], backend)
    notice = st.empty()
    if pending:
        notice.warning(f"将向 OpenAI（{model}）发送 {len(pending)} 张去除元数据的图片、可用局部图、"
                       "对应国家和城市答案、首轮预测与评审依据。每张最多请求一次。" +
                       ("" if cli else "API 可能产生费用。"))
        configured = bool(config["model"] and (cli or os.getenv("OPENAI_API_KEY", "").strip()))
        if not cli and not configured:
            st.caption("请在 .env 配置 OPENAI_API_KEY 和分析模型，然后重启工作台。本地分析和缓存仍可用。")
        # 复用缓存或补充原图会改变实际发送范围。只允许确认当前批次仍需分析的图片。
        scope = _digest(json.dumps([batch, identity, [item[0] for item in pending]]).encode())
        if confirm_request("开始深度分析", key="analyze-" + scope, backend=backend,
                           icon=":material/psychology:", disabled=not configured):
            notice.empty()
            failed, usage = _run(pending, config, cache, results)
            st.session_state.last_error_analysis = (identity, failed, usage)
            st.rerun()
    errors = {**issues, **{name: reason for name, reason in failed.items() if name not in results}}
    st.caption(f"分析模型 D · {model}　已分析 {len(results)} / {len(selected)} 张，已保存的结果会自动复用。")
    if results and not usage:
        usage = analysis_usage(list(results.values()))
    if usage:
        st.caption(usage)
    if errors:
        message = next(iter(errors.values()))
        st.warning(f"{len(errors)} 张需处理。{message.rstrip('。')}。已完成的结果可直接下载。")
        if len(errors) > 1:
            st.dataframe([{"图片": name, "未完成原因": why} for name, why in errors.items()],
                         hide_index=True, width="stretch")
    if results:
        st.caption(HYPOTHESIS_NOTE)
        st.dataframe([{"图片": name, "推测原因": r["category"], "可能原因": r["reason"],
                       "依据": r["evidence"], "不确定性": r["uncertainty"], "建议": r["suggestion"]}
                      for name, r in results.items()], hide_index=True, width="stretch")
    return dict(mode=mode, model=model, results=results, failures=errors, usage=usage)


def error_panel(report, sources, cache, batch, *, export, inspect, readonly=False):
    """先选图，再按需要展开详细统计或选择深度分析。"""
    data = report.errors
    title, download = st.columns([3, 1.25], vertical_alignment="center")
    title.subheader(f"首轮未命中与异常 · {len(data.cases)} / {data.total} 张")
    options, choice = {}, None
    if data.cases:
        rank = {r["图片"]: i for i, r in enumerate(report.wrong_ranked)}
        ordered = sorted(data.cases, key=lambda c: rank.get(c.name, len(rank)))
        names = {case.name: case for case in ordered}
        selector, jump = st.columns([3, 1], vertical_alignment="bottom")
        choice = selector.selectbox("选择需要核查的图片", list(names), key=f"error-detail-{batch}",
                                    format_func=lambda n: f"{n} · {names[n].kind}",
                                    help="优先列出报到城市但未命中的图片，按置信度从高到低排序。")
        case = names[choice]
        jump.button("看图对照", width="stretch", on_click=inspect, args=("全部图片", choice))
        st.caption(CHECKS[case.kind])
        if case.match_reason:
            st.text(f"匹配理由　{case.match_reason}")
        with st.expander("全部错例、分类与分场景统计"):
            st.caption(report.match_info)
            st.caption(SCOPE_NOTE)
            st.dataframe([data.counts], hide_index=True, width="stretch")
            st.dataframe([case_row(c) for c in ordered], hide_index=True, width="stretch")
            if data.scenes:
                st.dataframe(data.scenes, hide_index=True, width="stretch")
            if case.row.get("reasoning"):
                st.text(case.row["reasoning"])
        eligible = [case for case in data.cases if case.analyzable]
        if eligible and not readonly:
            with st.expander("深度分析与报告范围（可选）", icon=":material/psychology:"):
                mode = st.radio("分析方式", ["基础分析", "典型案例", "全部错例"], horizontal=True,
                                key=f"error-mode-{batch}", on_change=st.session_state.pop,
                                args=("confirm_request", None))
                st.caption(f"基础分析在本机完成。深度分析可选典型案例（{len(data.examples)} 张）或全部可分析的错例"
                           f"（{len(eligible)} 张）。技术失败和缺失预测不发送。")
                if mode != "基础分析":
                    selected = data.examples if mode == "典型案例" else eligible
                    st.text("已选图片　" + "、".join(c.name for c in selected[:5]) +
                            (f" 等 {len(selected)} 张" if len(selected) > 5 else ""))
                    options = _deep(mode, selected, sources, cache, batch)
        if result := options.get("results", {}).get(choice):
            for label, key in (("模型推测", "reason"), ("核查依据", "evidence"),
                               ("尚不确定", "uncertainty"), ("改进建议", "suggestion")):
                st.text(f"{label}　{result[key]}")
    else:
        st.info("有标注的层级未发现未命中或技术异常，无需深度分析。")
    content = markdown_report(report, **options)
    for button, label in [(download, "下载错误案例报告"), (export, "错误案例报告")]:
        button.download_button(label, content, "error_report.md", mime="text/markdown",
                               width="stretch", icon=":material/download:", on_click="ignore")
    return choice
