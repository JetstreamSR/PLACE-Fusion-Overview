"""已完成的 AI 辅助审核，只读展示，不启动评估或模型。"""

from html import escape

from workbench.ui.i18n import st


def _tabs(review):
    title = "全量盲审" if review.get("full") else "拒答盲审"
    return {label: rows for label, rows in ((title, review["blind"]), ("逐框核验", review["frames"])) if rows}


def review_panel(review, *, key):
    cards = []
    for title, hits, total in review["metrics"]:
        rate = f"{hits / total:.2%}" if total else "未测"
        count = f"　<small>{hits}/{total}</small>" if total else ""
        cards.append(f'<div><small>{escape(title)}</small><b>{rate}{count}</b></div>')
    st.html('<div class="scores">' + "".join(cards) + '</div>')
    st.caption("已保存的 AI 辅助结果，与人工审核分开。国家和城市分别看，分母有重叠。")
    if "full" in review:
        # 首行是标题，指标已显示在上方卡片中。保留进度、提示、模型来源和用量。
        notes = review["lines"][1 + len(review["metrics"]):]
        st.write("".join(notes[:2]))
        for note in notes[2:]:
            st.caption(note)
    else:
        st.write(review["lines"][1] + "。" + review["lines"][-1])
    st.caption("盲审待定或地名不符时留待复核。证据只核对框内描述，无法确认也计入分母。")
    tabs = _tabs(review)
    if tabs:
        _details(tabs, key)
    else:
        st.info("暂无可展示的审核明细。")
    st.download_button("下载 AI 辅助审核报告", review_markdown(review), "AI辅助审核.md",
                       key=key + "-download", mime="text/markdown", on_click="ignore", icon=":material/download:")


def _details(tabs, key):
    choose, options = st.columns([1.5, 1], vertical_alignment="center")
    view = next(iter(tabs))
    if len(tabs) > 1:
        view = choose.segmented_control("查看 AI 审核明细", list(tabs), default=view,
                                        key=key + "-kind-" + view, required=True, label_visibility="collapsed")
    else:
        choose.markdown(f"**{view}**")
    details = tabs[view]

    def flagged(item):
        if view != "逐框核验":
            return "过度" in item["核对结果"] or item["核对结果"] == "待复核"
        return item["AI 核验"] != "支持"

    focus = [item for item in details if flagged(item)]
    only = focus and options.checkbox(f"只看需复核的 {len(focus)} 条", value=True, key=key + "-" + view)
    shown = focus if only else details
    st.dataframe(shown, hide_index=True, width="stretch", height=min(380, 40 + 36 * len(shown)),
                 column_config={"判断依据": st.column_config.TextColumn(width="large"),
                                "核验理由": st.column_config.TextColumn(width="large")})
    st.caption("双击单元格查看全文。下载包含全部判断和理由。")


def _cell(value):
    text = " ".join(str(value).splitlines()).replace("|", "｜")
    return escape(text, quote=False).replace("[", "［").replace("]", "］")


def review_markdown(review):
    lines = ["# AI 辅助审核报告", "", *["- " + _cell(v) for v in review["lines"]], ""]
    if "full" in review:
        lines.extend([
            "盲审只看匿名图片，地名由本机对照标准答案。仅报国家时评城市拒答，两级都未知时分别评国家、城市。"
            "缺少相应答案、盲审地名不符、待定和未完成项目不计入该比例。", "",
            "逐框核验只比较首轮有效证据框的裁图和描述。支持率按已核验条数计算，包含无法确认的条目。"
            "框内描述相符也可能推断错地点。", "",
            "AI 判断仅供参考，不能替代独立人工审核。"
            + ("作答层级比盲审更细时提示疑似过度推断，不能据此断定预测错误。" if review["full"]
               else "标准审核只对拒答图做盲审，无法据此判断所有作答是否过度。")])
    else:
        lines.extend([
            "审核者在独立会话看打乱顺序的匿名原图，未获知文件名、预测或答案。全部提交后才用本地地名规则核对。"
            "仅报国家时评城市拒答，两级都未知时分别评国家、城市。地名不符或待定的判断另列待复核。", "",
            "证据审核只比较首轮融合采用的框内裁图与脱敏描述。支持表示主要可见事实相符，"
            "不能证实所有细节、地理推断或最终地点。无法确认计入分母。", "",
            "这是一轮 AI 回顾性判断。AI 可能漏看或误认，不能替代独立人工审核。只审拒答样本也无法衡量所有过度作答。"])
    for title, rows in _tabs(review).items():
        lines.extend(["", "## " + title, "", "| " + " | ".join(rows[0]) + " |", "| " + "--- | " * len(rows[0])])
        for row in rows:
            lines.append("| " + " | ".join(_cell(v) for v in row.values()) + " |")
    return "\n".join(lines) + "\n"
