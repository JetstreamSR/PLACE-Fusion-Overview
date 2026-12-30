"""历史批次的离线概览。编辑与盲审沿用普通批次的入口和保存流程。"""

from io import BytesIO
from hashlib import sha256
import json

from workbench.ui.i18n import st

from evaluate import evaluate_report, read_prediction_rows
from workbench.common.sample_images import DATASET, EXAMPLE, prepare_example, same_image
from workbench.common.run_history import file_hash
from workbench.evaluation import smart_match
from workbench.ui.ai_review import review_panel
from workbench.ui.calibration_ui import reliability


DEMO = "V9 示例"
TABLE = EXAMPLE / "results.xlsx"
ANSWERS = DATASET / "answers.csv"
IMAGES = DATASET / "images"


def ensure_example(runs):
    """Initialize the editable copy only for this installation's history."""
    if runs != EXAMPLE.parent or not (DATASET / "demo.json").is_file():
        return
    try:
        prepare_example(EXAMPLE, DATASET)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        st.warning(f"无法准备离线示例。{exc}")


def matches_dataset(rows):
    """Match immutable demo records even before the history page has been opened."""
    try:
        expected = {r["image_name"]: r["image_sha256"] for r in json.loads((DATASET / "demo.json").read_bytes())}
        recorded = json.loads((DATASET / "matches.json").read_bytes())["answers"]
        return (expected.keys() == rows.keys() and file_hash(ANSWERS) == recorded and
                all(same_image(digest, rows[name].get("image_sha256"))
                    for name, digest in expected.items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def card(go, run, reviewing):
    with st.container(border=True):
        label, quick, results, review, blind = st.columns([3.4, 1.2, 1.2, 1.2, 1.2], vertical_alignment="center")
        label.markdown("**离线示例　·　V9 多模型融合　·　3 张**")
        done = sum(bool(row.get("review_time")) for row in run.rows)
        label.caption(f"无需密钥　·　已复核 {done} 张")
        quick.button("打开示例", key="history-demo", type="primary", width="stretch",
                     on_click=go, args=(DEMO,), disabled=reviewing)
        for column, title, action in ((results, "查看结果", "results"), (review, "人工复核", "review"),
                                      (blind, "继续盲审" if reviewing else "拒答盲审", "blind")):
            column.button(title, key=f"{action}-{run.folder.name}", width="stretch",
                          disabled=reviewing and action != "blind", on_click=st.session_state.update,
                          kwargs={"pending": (action, run.folder, None)})


def _table(path):
    # 使用内存副本，避免评估脚本在工作簿旁查找用户追加的审核记录。
    data = BytesIO(path.read_bytes())
    data.name = path.name
    return data


def load_example(local_only):
    source, answers = _table(TABLE), _table(ANSWERS)
    rows = read_prediction_rows(source)
    report = evaluate_report(source, answers)
    saved = smart_match.sample_matches(sha256(source.getbuffer()).hexdigest(),
                                       sha256(answers.getbuffer()).hexdigest(), report.pending_pairs, rows=rows)
    if not saved or saved["archive"] != "V9 demo":
        raise ValueError("示例预测、答案或地名判定不匹配，请核对 data 目录。")
    if not local_only:
        report = evaluate_report(source, answers, smart=saved)
    # 仅允许示例目录内的普通文件。显示时仍须核对图片内容，不能只信同名文件。
    sources = {p.name: p for p in IMAGES.glob("*.jpg") if p.is_file() and not p.is_symlink()}
    missing = [r["image_name"] for r in rows if r["image_name"] not in sources]
    if missing:
        st.warning(f"缺少 {len(missing)} 张示例图，可继续查看文字结果。请检查「data/images」。")
    return report, rows, sources


def summary():
    title, option = st.columns([4, 1.2], vertical_alignment="center")
    title.title("3 张示例图片的定位结果")
    title.caption("复用 V9 的预测和审核记录，不调用模型。人工意见单独保存，不改首轮评分。")
    locked = st.session_state.get("local_only", False)
    if locked:
        option.caption("设置已开启「仅本地评分」")
    local = locked or option.checkbox("仅看本地评分", key="demo-local",
                                     help="对照只按本地规则评分的结果，不修改已保存的地名判定。")
    report, rows, sources = load_example(local)
    if local:
        st.caption("本地评分　·　未使用智能地名判定。")
    else:
        st.caption(f"已使用示例保存的 {len(report.pending_pairs)} 组地名判定　·　按全部 {len(rows)} 张的首轮预测计分")
    return report, rows, sources


def audit(report):
    st.subheader("AI 辅助审核")
    st.caption("沿用同一批图片和证据框的独立判读。AI 审核与人工意见分开统计。")
    if report.ai_review:
        review_panel(report.ai_review, key="demo-review")
    else:
        st.warning("未找到与示例相符的 AI 审核记录，请核对 data/audit.json。")


def calibration(report):
    st.subheader("原始置信度与实际命中率")
    st.caption("示例只展示原始分数。请使用更大的有标注批次拟合校准参数。")
    reliability(report.calibration)
