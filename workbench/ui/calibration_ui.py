"""工作台的本地置信度校准。页面不创建模型客户端，不覆盖原始批次。"""

import json
from collections import Counter
from io import BytesIO

from workbench.ui.i18n import st

from calibrate import calibrated_copy, original_rows, profile_bytes
from workbench.evaluation.calibration import (
    FIT_STATUS, MIN_SAMPLES, check_profile, cross_fit, fit, half_fit_names, load_profile, mark_fit_rows,
    profile_id, read_metadata, signature_for, split_summary
)
from evaluate import calibration_lines, calibration_report, match_summary, read_tables
from predict import restore, route_review, translation_config, workbook_bytes


def _summary(profile):
    groups = [name for name, values in profile["groups"].items() if values["offset"] is not None]
    return f"参数 {profile_id(profile)[:8]} · {'、'.join(groups)}"


def status_text(status):
    """区分拟合组的统计结果和新图的判断，保持历史记录原样。"""
    if status in ("已校准", FIT_STATUS):
        return status
    if status in ("全部答对", "全部答错") or status.startswith("有效样本不足"):
        status = f"拟合时该组{status}"
    return f"保留原分 · {status}"


def profile_input(key):
    upload = st.file_uploader("校准参数（JSON）", type="json", key=key)
    if not upload:
        return None
    profile = load_profile(upload.getvalue())
    st.caption(f"{profile['signature']['model']} · {_summary(profile)}")
    return profile


def prediction_options(model, version, config, records, *, backend=None):
    """可以记住参数，但只有本批主动勾选才会提交。历史清单已按时间倒序排列。"""
    state = st.session_state

    def signature_for_profile(profile=None):
        expected = profile["signature"].get("translation_version") if profile else None
        return signature_for(model, version, config, translation_config(version, backend, match_version=expected))

    signature = signature_for_profile()
    key = tuple(sorted(signature.items()))
    upload_key = "new-fusion-calibration" if config else "new-calibration"
    if backend == "codex":
        upload_key += "-codex"
    if state.get("calibration_config") != key:
        state.calibration_config = key
        # 显式同步浏览器的勾选状态。只删会话键时，旧勾选仍会显示。
        state.enable_calibration = False
    library = state.setdefault("chosen_profiles", {})
    profile = library.get(key)
    if key not in library:
        saved = (run.plan.get("calibration") for run in records)
        profile = next((p for p in saved if p and p["signature"] == signature_for_profile(p)), None)

    def select_file():
        upload = state.get(upload_key)
        if upload is None:
            library[key] = None
            state.enable_calibration = False
            return
        try:
            candidate = load_profile(upload.getvalue())
            check_profile(candidate, signature_for_profile(candidate), [])
            library[key] = candidate
        except ValueError as exc:
            # 新文件有误时不能悄悄退回旧参数。
            library[key] = str(exc)

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        enabled = st.checkbox("应用置信度校准", key="enable_calibration", width="stretch",
                              help="在「结果评估」中用历史预测和标准答案拟合参数。新图片不需要答案。")
        with st.popover("更换参数" if isinstance(profile, dict) else "选择参数",
                        icon=":material/tune:", key="pick-profile"):
            st.caption("上传 JSON 后勾选「应用置信度校准」。新图无需答案。")
            st.caption("首次评估请保留原分。请使用你自己拟合的参数，确保模型和提示词配置一致。")
            st.caption("用同配置的历史预测和答案，在「结果评估 → 置信度校准 → 生成校准参数」下载 JSON。")
            if config:
                st.caption("若本批包含拟合图片，请在「复用完整结果」中选择拟合时的批次。")
            else:
                st.caption("单模型校准只用于未参与拟合的新图片。")
            st.file_uploader("校准参数（JSON）", type="json", key=upload_key, on_change=select_file)
    st.caption("用历史命中率调整分数，地点不变，不增加请求。" +
               ("首次试跑可跳过。" if profile is None and not enabled else ""))
    if isinstance(profile, str):
        st.warning(profile)
        return False if enabled else None
    if profile:
        st.caption(("本批启用 · " if enabled else "可用但未启用 · ") + _summary(profile))
        if enabled and profile["signature"] != signature:
            st.caption("本批沿用拟合时的旧翻译规则。地标可能显示原名。")
    elif enabled:
        st.info("请点「选择参数」上传 JSON，或取消勾选以使用原分。")
        return False
    return profile if enabled else None


def _reliability_chart(stats):
    # 用各区间真实的平均置信度作横坐标，小样本用点表示，避免在空区间插值。
    points = [{"分数": row["source"], "样本数": b["n"], "平均置信度": b["mean_confidence"],
               "命中率": b["accuracy"]} for row in stats for b in row["bins"]]
    if not points:
        return

    def axis(name):
        return dict(field=name, type="quantitative", scale=dict(domain=[0, 1]),
                    axis=dict(format=".0%", tickCount=5))

    st.vega_lite_chart({
        "height": 210,
        "layer": [
            {"data": {"values": [{"平均置信度": x, "命中率": x} for x in (0, 1)]},
             "mark": {"type": "line", "strokeDash": [4, 4], "color": "#91a4a1"},
             "encoding": {"x": axis("平均置信度"), "y": axis("命中率")}},
            {"data": {"values": points}, "mark": {"type": "circle", "size": 100, "opacity": 0.86},
             "encoding": {"x": axis("平均置信度"), "y": axis("命中率"),
                          "color": {"field": "分数", "type": "nominal", "title": None,
                                    "scale": {"domain": list(dict.fromkeys(p["分数"] for p in points)),
                                              "range": ["#64748b", "#008978"]}, "legend": {"orient": "top"}},
                          "tooltip": [{"field": "分数", "type": "nominal"}, {"field": "样本数", "type": "quantitative"},
                                      *[{"field": k, "type": "quantitative", "format": ".1%"}
                                        for k in ("平均置信度", "命中率")]]}},
        ]}, width="stretch")


def reliability(stats):
    """先看分数与真实表现之间的差距。保留完整可靠性图与分组数据。"""
    if not stats:
        st.caption("暂无可计算的样本，完全未知或技术失败不参与校准。")
        return
    levels = list(dict.fromkeys(s["level"] for s in stats))
    for column, level in zip(st.columns(len(levels)), levels):
        group = [s for s in stats if s["level"] == level]
        with column.container(border=True, gap="small"):
            st.markdown(f"**{level} · {group[0]['n']} 张有效作答**")
            for item in group:
                if item["n"]:
                    st.text(f"{item['source']}　平均置信度 {item['mean_confidence']:.1%}　"
                            f"实际命中率 {item['accuracy']:.1%}")
            if not group[0]["n"]:
                st.caption("没有可比较的样本。")
            elif len(group) == 2:
                before, after = group
                changes = [after[k] - before[k] for k in ("ece", "brier")]
                if all(abs(d) < 1e-10 for d in changes):
                    verdict = "两项误差基本不变。"
                elif max(changes) <= 1e-10:
                    verdict = "校准后误差减小。"
                elif min(changes) >= -1e-10:
                    verdict = "校准后误差增大，建议保留原分。"
                else:
                    verdict = "两项误差一升一降，效果尚不明确。"
                st.caption(verdict + " 仅反映这批可比较的图片。")
            elif len(group) == 1 and (group[0]["n"] < MIN_SAMPLES or group[0]["accuracy"] in (0, 1)):
                st.caption("有效样本不足或对错不全，拟合时保留原分。")
    with st.expander("专业指标 · ECE、Brier 分数与可靠性图"):
        _technical_stats(stats)


def _technical_stats(stats):
    if not stats:
        st.caption("没有可核对的地点预测。完全未知、技术失败、融合降级和缺少对应答案的图片不参与校准。")
        return
    data = [{"层级": s["level"], "分数": s["source"], "样本": s["n"],
             "平均置信度": f"{s['mean_confidence']:.1%}", "命中率": f"{s['accuracy']:.1%}",
             "ECE": f"{s['ece']:.2%}", "Brier": f"{s['brier']:.4f}"} for s in stats if s["n"]]
    if data:
        st.dataframe(data, hide_index=True, width="stretch", column_config={
            "ECE": st.column_config.TextColumn("ECE ⓘ", help="分组比较平均置信度和命中率，按样本数加权计算绝对偏差。越低越好。"),
            "Brier": st.column_config.TextColumn("Brier ⓘ", help="置信度与真实对错（1 或 0）之间的均方误差。越低越好。"),
        })
        st.caption("ECE 和 Brier 越低越好。样本少时波动较大。")
    for level in dict.fromkeys(s["level"] for s in stats):
        group = [s for s in stats if s["level"] == level]
        if excluded := group[0]["excluded"]:
            st.caption(f"{level} · 校准前后对比已排除与拟合集同城的 {excluded} 张。")
        if group[0]["n"]:
            st.markdown(f"**{level} · 可靠性图**")
            _reliability_chart(group)
        else:
            st.caption(f"{level} · 剔除后暂无可比较的样本。")
    if data:
        st.caption("按 20 个百分点分组，每个点代表一个有样本的区间。越靠近虚线越好，虚线下方表示过度自信。")


def _changes(rows):
    if st.checkbox("查看逐张分数变化"):
        changes = []
        for r in rows:
            meta = read_metadata(r)
            status = meta["status"]
            group = "拟合" if status == FIT_STATUS else "验证"
            if fold := meta.get("fold"):
                group = f"第 {fold} 组 · 参考第 {3 - fold} 组"
            changes.append({"图片": r["image_name"], "分组": group,
                            "原始": f"{float(r['raw_confidence']):.2%}", "最终": f"{float(r['confidence']):.2%}",
                            "处理情况": status_text(status)})
        st.dataframe(changes, hide_index=True, width="stretch")


def _download_report(stats, smart, summary=""):
    text = "\n".join([match_summary(smart), summary, *calibration_lines(stats)]).strip()
    st.download_button("下载校准对照报告", text, "calibration.txt", on_click="ignore",
                       icon=":material/description:", mime="text/plain")


def _validation(rows, profile, answers, *, smart=None, fitting=None):
    if fitting:
        # 只把验证组交给校准程序。拟合组标记后按原顺序合回副本，便于重新载入时排除。
        kept = [dict(r) for r in rows if r["image_name"] in fitting]
        mark_fit_rows(kept, profile, fitting)
        test = [r for r in rows if r["image_name"] not in fitting]
        by_name = {r["image_name"]: r for r in kept + calibrated_copy(test, profile)}
        result = [by_name[r["image_name"]] for r in rows]
    else:
        result = calibrated_copy(rows, profile)
    stats = calibration_report(result, answers, smart=smart) if answers is not None else None
    _results(result, stats, smart, download=True)


def _results(result, stats, smart, *, download=False):
    items = [read_metadata(r) for r in result]
    cross = "fold" in items[0]
    count = sum(m["status"] == "已校准" for m in items)
    summary = split_summary(result) or f"共 {len(result)} 张，已校准 {count} 张，其余保留原分"
    st.markdown(f"**{summary}**")
    if stats is not None:
        paired = sum(s["n"] for s in stats if s["source"] == "校准后")
        excluded = sum(s["excluded"] for s in stats if s["source"] == "校准后")
        note = f"可比较 {paired} 张。只比较已校准且有答案的图片，排除与计算参数的图片同城的记录。"
        if excluded:
            note += f"已排除同城的 {excluded} 张。"
        st.caption(note)
    reasons = Counter(status_text(m["status"]).removeprefix("保留原分 · ") for m in items
                      if m["status"] not in ("已校准", FIT_STATUS))
    if reasons:
        st.caption("保留原分的原因　" + "　·　".join(f"{s} {n} 张" for s, n in reasons.items()))
    with st.container(horizontal=True, gap="small"):
        if download:
            st.download_button("下载交叉校准结果" if cross else "下载校准结果", workbook_bytes(result),
                               "cross-calibrated.xlsx" if cross else "calibrated.xlsx",
                               type="primary", on_click="ignore", icon=":material/download:")
        if stats is not None:
            _download_report(stats, smart, summary)
    if download:
        st.caption(f"Excel 保留全部 {len(result)} 条和原始分数。页首「导出」仍保存原批次。")
    _changes(result)
    if stats is not None:
        reliability(stats)
    if cross:
        with st.expander("两组各有多少有效作答？"):
            for fold in (1, 2):
                item = next(m for m in items if m["fold"] == fold)
                st.markdown(f"**用第 {3 - fold} 组的对错，调整第 {fold} 组**")
                _group_details(item["groups"])


def _group_details(groups):
    for label, g in groups.items():
        message = g["reason"] if g["offset"] is None else f"截距 {g['offset']:+.3f}"
        st.write(f"{label}　有效 {g['n']} 张　命中 {g['hits']} 张　·　{message}")


def _train(selected, answers, source, *, smart=None, holdout=False):
    subset = half_fit_names(selected) if holdout else set()
    train = [r for r in selected if not subset or r["image_name"] in subset]
    profile = fit(train, {r["image_name"]: answers[r["image_name"]] for r in train}, smart=smart)
    st.caption(f"拟合用图 {len(train)} 张。每个层级至少需要 {MIN_SAMPLES} 条有效作答，且有对有错。")
    with st.expander("查看拟合详情"):
        _group_details(profile["groups"])
    if all(g["offset"] is None for g in profile["groups"].values()):
        st.info("本次没有可用参数，全部保留原分，无法比较校准效果。可增加同一配置下有对有错的有效样本。")
        if subset:
            st.download_button("下载原始结果（未校准）", workbook_bytes(selected), "uncalibrated.xlsx",
                               on_click="ignore", icon=":material/download:")
        return
    usable = [label for label, g in profile["groups"].items() if g["offset"] is not None]
    st.markdown("**可调分的作答类型　" + "、".join(usable) + "**")
    st.download_button("下载校准参数", profile_bytes(profile), f"calibration-{source}-{profile_id(profile)[:8]}.json",
                       mime="application/json", icon=":material/download:", on_click="ignore",
                       type="secondary" if subset else "primary")
    if subset:
        _validation(selected, profile, answers, smart=smart, fitting=subset)
    else:
        st.caption("下次导入新图时，点「选择参数」上传 JSON，勾选「应用置信度校准」。请使用相同的模型和配置。")
        if source == "final" and selected[0].get("fusion_audit"):
            st.caption("如需保留本批图片，选「复用完整结果」和本批次。旧图保留原分，仅给新图调分。")


def _actions(n, has_truth, current, scope):
    """只记录本次选择，换批次、答案或校准对象后需重新选择。"""
    state = st.session_state
    minimum = 2 * MIN_SAMPLES
    if not has_truth:
        where = "在「评分设置 → 更换答案表」匹配或上传标准答案" if current else "在上方上传标准答案"
        st.info(f"检查分数或生成参数，请先{where}。已有参数可直接在「更多选项」中应用。")
    elif n < MIN_SAMPLES:
        st.info(f"当前只有 {n} 张图。生成参数至少需要 {MIN_SAMPLES} 张，交叉校准至少需要 {minimum} 张。")
    elif n < minimum:
        st.info(f"交叉校准至少需要 {minimum} 张图。当前有 {n} 张，可尝试用整批生成参数。")

    def button(label, key, icon, disabled=False, primary=False):
        st.button(label, key=key, icon=f":material/{icon}:", width="stretch", disabled=disabled,
                  type="primary" if primary else "secondary", on_click=state.update,
                  kwargs={"calibration_action": (scope, key), "evaluation_tabs": "置信度校准"})

    left, right = st.columns(2)
    with left:
        st.markdown("**检查这批分数是否可靠**")
        button("开始交叉校准", "cross-fit", "swap_horiz", not has_truth or n < minimum, primary=True)
        if n >= minimum:
            st.caption(f"自动分成 {n // 2} 张和 {n - n // 2} 张。两组互换，每张图只用另一组的对错调分。")
        else:
            st.caption(f"两组轮流验证，每组至少需要 {MIN_SAMPLES} 张。")
    with right:
        st.markdown("**为以后的新图准备参数**")
        button("生成校准参数", "generate-profile", "tune", not has_truth or n < MIN_SAMPLES)
        st.caption(f"用全部 {n} 张生成一份 JSON 文件。下次用同样的配置定位新图时加载。")
    with st.expander("更多选项"):
        one, apply = st.columns(2)
        with one:
            button("单向验证", "holdout", "arrow_forward", not has_truth or n < minimum)
            st.caption("只用第 1 组调整第 2 组。第 1 组保留原分。")
        with apply:
            button("应用已有参数", "use-profile", "upload_file")
            st.caption("将已有 JSON 应用到另一批完整预测，无需答案。")
    last, action = state.get("calibration_action", (None, None))
    return action if last == scope else None


def calibration_tools(source, rows, truth, current, *, smart=None, stats=None):
    st.subheader("模型给出 90% 的置信度，实际能答对九成吗？")
    st.caption(f"只调分，地点和证据不变。报出城市和仅报国家分开计算，各需至少 {MIN_SAMPLES} 条有效作答，且有对有错。")
    if rows[0].get("calibration"):
        st.caption("本批已使用校准参数。如需重新计算，请载入未校准的原始记录。")
        _results(rows, stats, smart)
        return
    if not rows[0].get("image_sha256"):
        st.info("校准需要包含模型、提示词版本和图片摘要的完整工作簿。请在「定位结果」导出完整记录。")
        if stats:
            reliability(stats)
        return
    try:
        with st.container(key="calibration-actions", border=True, gap="small"):
            target = "final"
            if rows[0].get("fusion_audit"):
                audit = json.loads(rows[0]["fusion_audit"])
                labels = {"final": "融合结论", "a": f"定位 A · {audit['model_a']}", "b": f"定位 B · {audit['model_b']}"}
                target = st.selectbox("校准对象", list(labels), format_func=labels.get)
                if target != "final":
                    st.caption("只处理这一路独立预测。导出的参数或结果仅对应这个单模型。")
            scope = (str(source) if current else source.file_id, getattr(truth, "file_id", getattr(truth, "name", "")),
                     target, bool(smart))
            action = _actions(len(rows), bool(truth), current, scope)
        if not action:
            if stats and target == "final":
                st.markdown("**本批原始分数**")
                reliability(stats)
            return
        original = rows if current else restore(BytesIO(source.getvalue()))
        answers = read_tables(truth, prediction=False)[0] if truth else None
        if answers is not None:
            if {r["image_name"] for r in original} != answers.keys() or any(
                    answers[r["image_name"]].get("SHA-256") not in ("", None, r["image_sha256"]) for r in original):
                raise ValueError("请核对答案表与预测的文件名、图片摘要和样本数量。")
        selected = original_rows(original, target)
        mode = "智能地名匹配" if smart is not None else "本地地名匹配"
        if answers is not None:
            st.caption(f"按当前的{mode}结果在本机计算。只有别名匹配时不计分。")
        if action == "use-profile":
            if profile := profile_input("apply-calibration"):
                _validation(selected, profile, answers, smart=smart)
        elif answers is not None and action == "cross-fit":
            result = cross_fit(selected, answers, smart=smart)
            for row in result:
                route_review(row)
            _results(result, calibration_report(result, answers, smart=smart), smart, download=True)
        elif answers is not None:
            _train(selected, answers, target, smart=smart, holdout=action == "holdout")
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        st.warning(f"未执行校准。{exc}")
