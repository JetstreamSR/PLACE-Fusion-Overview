"""仅在用户确认当前操作后放行一次模型调用。"""

from workbench.ui.i18n import st


def confirm_request(label, *, key, backend, disabled=False, icon=None, width="content", on_confirm=None):
    """key 绑定当前请求范围。切换通道、取消或确认后都不沿用旧授权。"""
    state = st.session_state
    request = (key, backend, label)
    if state.get("confirm_request") != request or disabled:
        if disabled and state.get("confirm_request") == request:
            state.pop("confirm_request")
        st.button(label, key=key, type="primary", icon=icon, width=width, disabled=disabled,
                  on_click=state.update, kwargs={"confirm_request": request})
        return False
    route = {"api": "OpenAI API · 按用量计费", "codex": "本机 Codex CLI · 使用 ChatGPT 订阅额度",
             "dashscope": "百炼 API · 按用量计费"}[backend]
    # 仅紧接着点确认才继续。其他交互（例如换答案表、改选图片）都会使本次确认失效。
    state.pop("confirm_request", None)
    st.warning(f"请确认「{label}」使用 {route}。")
    with st.container(horizontal=True, gap="small"):
        confirmed = st.button("确认调用", key="confirm-" + key, type="primary",
                              on_click=on_confirm or state.update,
                              kwargs={} if on_confirm else {"confirm_request": request})
        st.button("取消", key="cancel-" + key)
    if confirmed:
        state.pop("confirm_request", None)
    return confirmed
