"""模拟用户图片，离线检查审核请求、进度、重新计分和两个网页入口。"""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from tests import chinese_ui

from evaluate import evaluate_report, read_prediction_rows, read_tables
from tests import copy_workbench
from tests.test_error_ui import image
from workbench.common.run_history import create_run
from workbench.evaluation import audit, audit_model


class AuditWorkflowTest(TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("禁止网络")))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("禁止模型 CLI")))
        self.enterContext(patch.dict(os.environ, GPT_BACKEND="api", OPENAI_API_KEY="offline",
                                     AI_REVIEW_MODEL="offline", GEO_TRACE="0"))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.photos = {"a.png": image(0), "b.png": image(1)}
        boxes = [dict(id=i, bbox=[0,0,350,450], description="标牌") for i in (1,2)]
        self.rows = {n: dict(image_name=n, country="法国", city="未知" if n=="a.png" else "巴黎",
                             confidence=.9, reasoning="位置依据", model="offline", prompt_version="test",
                             review_status="待审核", timestamp="2026-12-01T11:15:23",
                             evidence_details=json.dumps(boxes,ensure_ascii=False),
                             image_sha256=hashlib.sha256(raw).hexdigest()) for n,raw in self.photos.items()}
        self.truth = self.root / "answers.csv"
        self.truth.write_text("image_name,country,city\na.png,法国,里昂\nb.png,法国,巴黎\n",encoding="utf-8")
        self.answers = read_tables(self.truth, prediction=False)[0]
        self.config = audit_model.settings("api")
        self.usage = dict(input_tokens=20,output_tokens=10)
        self.opinion = dict(level="仅国家", country="法国",city="",reason="只看出国家")
        self.blind = self.enterContext(patch.object(audit_model, "blind", return_value=(self.opinion,self.usage)))
        self.evidence = self.enterContext(patch.object(audit_model, "evidence", return_value=(
            {str(i):dict(label="支持",reason="画面相符") for i in (1,2)}, self.usage)))

    def plan(self, **kwargs):
        return audit.Plan(self.root,self.rows,self.config,**kwargs)

    def test_standard_full_and_answers(self):
        plan = self.plan()
        other = self.plan()
        calls, errors = plan.run(self.photos)
        self.assertEqual((len(calls), errors, self.blind.call_count, self.evidence.call_count), (3,{},1,2))
        self.blind.assert_called_once_with(self.config,self.photos["a.png"])
        with self.assertRaises(ValueError):
            other.run(self.photos)
        result = audit.saved_review(self.root,self.rows)
        self.assertEqual([m[1:] for m in result["metrics"]],[(0,0),(0,0),(4,4)])
        answers = dict(self.answers)
        result = audit.saved_review(self.root,self.rows,answers)
        self.assertEqual(result["metrics"][1][1:],(1,1))
        answers["a.png"] = dict(country="印尼",city="巴淡")
        self.assertEqual(audit.saved_review(self.root,self.rows,answers)["metrics"][1][1:], (0,0))
        self.assertNotIn("里昂",plan.path.read_text("utf-8"))
        self.assertFalse(self.plan().pending)
        self.assertEqual(self.plan(full=True).pending,[("blind","b.png")])
        self.plan(full=True).run(self.photos)
        self.assertEqual(self.evidence.call_count,2)
        self.assertEqual(audit.saved_review(self.root,self.rows,answers)["flags"]["城市"],1)
        self.assertFalse(self.plan(full=True).pending)
        self.config = dict(self.config,version="changed")
        self.assertEqual(len(self.plan().pending),3)
        self.rows["a.png"]["reasoning"] = "changed"
        self.assertIsNone(audit.saved_review(self.root,self.rows))

    def test_retry_isolates_bad_images_and_stopped_calls(self):
        self.blind.side_effect = audit_model.AuditError("额度不足",stop=True,usage=self.usage)
        calls, errors = self.plan().run(self.photos)
        self.assertEqual((len(calls),len(errors),self.evidence.call_count),(1,1,0))
        self.blind.side_effect = None
        calls, errors = self.plan().run({**self.photos,"b.png":b"changed"})
        self.assertEqual((len(calls),len(errors)),(2,1))
        self.assertEqual(self.plan().pending,[("evidence","b.png")])
        self.plan().run(self.photos)
        self.assertIn("80 Token"," ".join(audit.saved_review(self.root,self.rows)["lines"]))
        with self.assertRaises(ValueError):
            self.plan(answers={"a.png":{"SHA-256":"wrong"}})
        self.plan().path.write_text("{",encoding="utf-8")
        self.assertIsNone(audit.saved_review(self.root,self.rows))
        with self.assertRaises(ValueError):
            self.plan().run(self.photos)

    def test_approved_archive_only_requires_missing_full_images(self):
        from workbench.common.sample_images import DATASET, prepare_example
        base = self.root / "runs" / "demo-v9"
        prepare_example(base, DATASET)
        rows = {r["image_name"]:r for r in read_prediction_rows(base/"results.xlsx")}
        self.assertFalse(audit.Plan(self.root,rows,self.config).pending)
        more = audit.Plan(self.root,rows,self.config,full=True)
        self.assertEqual(len(more.pending),1)
        self.assertTrue(all(kind=="blind" for kind,_ in more.pending))
        self.assertEqual(sum(map(len,more.boxes.values())),6)
        name = more.pending[0][1]
        more.data["blind"][name] = self.opinion
        preview = audit.review_for(more.data,rows,full=True)
        self.assertEqual(len(preview["blind"]),3)
        self.assertNotIn("未提供",[item["参考答案"] for item in preview["blind"]])
        self.assertEqual(len(audit.review_for(more.data,rows,full=False)["blind"]),2)
        self.blind.assert_not_called()
        self.evidence.assert_not_called()

    def start(self):
        self.ui = chinese_ui(AppTest.from_file(copy_workbench(self.root),default_timeout=20)).run()
        self.ui.session_state["local_only"]=True

    def click(self, label):
        next(b for b in self.ui.button if b.label==label).click().run()
        self.assertFalse(self.ui.exception or self.ui.error,(self.ui.exception,self.ui.error))

    def confirm_audit(self, label, *, from_analysis=False):
        before = self.blind.call_count, self.evidence.call_count
        self.click(label)
        self.assertEqual((self.blind.call_count, self.evidence.call_count), before)
        if from_analysis:
            self.ui.session_state["evaluation_tabs"] = "可定位性与风险"
        self.click("确认调用")

    def test_history_review_and_full_upgrade(self):
        folder = create_run(self.root/"runs",self.photos,rows=list(self.rows.values()))
        path = folder/"results.xlsx"
        original = path.read_bytes()
        self.start()
        self.click("打开结果")
        self.click("AI 辅助审核")
        self.assertFalse((folder/"ai_review").exists())
        self.ui.file_uploader[0].upload("truth.csv", self.truth.read_bytes(),"text/csv").run()
        self.blind.assert_not_called()
        self.evidence.assert_not_called()
        self.confirm_audit("开始 AI 审核")
        self.assertIn("下载 AI 辅助审核报告",[b.label for b in self.ui.get("download_button")])
        self.assertEqual(evaluate_report(path,self.truth).ai_review["metrics"][1][1:],(1,1))
        self.assertIn("60 Token"," ".join(c.value for c in self.ui.caption))
        self.click("收起 AI 辅助审核")
        self.click("查看 AI 审核结果")
        self.assertEqual(self.blind.call_count,1)
        next(t for t in self.ui.toggle if "调整审核范围" in t.label).set_value(True).run()
        next(r for r in self.ui.radio if r.label=="审核范围").set_value("全量审核").run()
        self.confirm_audit("继续 AI 审核")
        self.assertEqual(self.blind.call_count,2)
        self.assertEqual(self.evidence.call_count,2)
        self.assertEqual(evaluate_report(path,self.truth).ai_review["flags"]["城市"],1)
        self.assertEqual(path.read_bytes(),original)

    def test_stopped_then_resumed_in_new_session_without_truth(self):
        folder = create_run(self.root/"runs",self.photos,rows=list(self.rows.values()))
        self.start()
        self.click("打开结果")
        self.click("AI 辅助审核")
        self.evidence.side_effect = audit_model.AuditError("服务不可用",stop=True)
        self.confirm_audit("开始 AI 审核")
        self.assertIn("服务不可用"," ".join(w.value for w in self.ui.warning))
        self.assertEqual(self.blind.call_count,1)
        self.evidence.side_effect = None
        self.start()
        self.click("打开结果")
        self.click("查看 AI 审核结果")
        self.confirm_audit("继续 AI 审核")
        self.assertEqual(self.blind.call_count,1)
        self.assertEqual(self.evidence.call_count,3)
        self.assertIn("未提供标准答案"," ".join(c.value for c in self.ui.caption))
        self.ui.file_uploader[0].upload("truth.csv", self.truth.read_bytes(),"text/csv").run()
        self.assertIn("1/1","".join(e.proto.body for e in self.ui.get("html")))
        report=evaluate_report(folder/"results.xlsx",self.truth)
        self.assertIn("城市合理拒答比例　100.00% (1/1)",report.text)
        self.assertIn("人工合理拒答比例未测",report.text)
        self.assertEqual(self.blind.call_count,1)

    def test_external_complete_record_with_originals_and_answers(self):
        folder = create_run(self.root/"source",self.photos,rows=list(self.rows.values()))
        self.start()
        self.click("评估已有预测文件")
        ui=self.ui
        ui.file_uploader[0].upload("pred.xlsx",(folder/"results.xlsx").read_bytes(),
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
        ui.file_uploader[1].upload("answers.csv",self.truth.read_bytes(),"text/csv").run()
        ui.session_state["evaluation_tabs"]="可定位性与风险"
        ui.run()
        ui.session_state["evaluation_tabs"]="可定位性与风险"
        photos = [(name, raw, "image/png") for name, raw in self.photos.items()]
        next(e for e in ui.file_uploader if e.label=="补充同名原图").set_value(photos).run()
        self.blind.assert_not_called()
        ui.session_state["evaluation_tabs"]="可定位性与风险"
        self.confirm_audit("开始 AI 审核", from_analysis=True)
        self.assertEqual(self.evidence.call_count,2)
        self.assertEqual(self.blind.call_count,1)
        self.assertTrue((self.root/"runs"/".ai-review").is_dir())
        self.assertNotIn("未提供标准答案"," ".join(c.value for c in ui.caption))
        self.assertIn("下载 AI 辅助审核报告",[b.label for b in ui.get("download_button")])

    def test_external_basic_columns(self):
        self.start()
        self.click("评估已有预测文件")
        data = "image_name,country,city,confidence,reasoning\na.png,法国,未知,0.8,标牌\n"
        self.ui.file_uploader[0].upload("pred.csv",data.encode(),"text/csv").run()
        self.ui.session_state["evaluation_tabs"]="可定位性与风险"
        self.ui.run()
        # AppTest 不回传 Tab 的选中事件，模拟浏览器在上传和提交时保留同一页。
        self.ui.session_state["evaluation_tabs"]="可定位性与风险"
        next(e for e in self.ui.file_uploader if e.label=="补充同名原图").upload("a.png",image(0),"image/png").run()
        self.blind.assert_not_called()
        self.ui.session_state["evaluation_tabs"]="可定位性与风险"
        self.confirm_audit("开始 AI 审核", from_analysis=True)
        self.assertEqual(self.blind.call_count,1)
        self.evidence.assert_not_called()
        self.assertIn("下载 AI 辅助审核报告",[b.label for b in self.ui.get("download_button")])

    def test_old_cli_audit_does_not_select_cli_or_authorize_new_requests(self):
        folder = create_run(self.root/"runs", self.photos, rows=list(self.rows.values()))
        old = audit.Plan(folder/"ai_review", self.rows, audit_model.settings("codex"))
        old.run(self.photos)
        self.blind.reset_mock()
        self.evidence.reset_mock()
        self.start()
        self.click("打开结果")
        self.click("查看 AI 审核结果")
        next(t for t in self.ui.toggle if "调整审核范围" in t.label).set_value(True).run()
        backend = next(r for r in self.ui.radio if r.label=="审核调用方式")
        self.assertEqual(backend.value, "OpenAI API")
        self.click("开始 AI 审核")
        self.click("取消")
        self.assertNotIn("确认调用", [b.label for b in self.ui.button])
        self.click("开始 AI 审核")
        next(r for r in self.ui.radio if r.label=="审核范围").set_value("全量审核").run()
        self.assertNotIn("确认调用", [b.label for b in self.ui.button])
        self.click("开始 AI 审核")
        self.ui.radio(key=backend.key).set_value("本机 Codex CLI").run()
        self.assertNotIn("确认调用", [b.label for b in self.ui.button])
        self.confirm_audit("继续 AI 审核")
        self.blind.assert_called_once()
        self.assertEqual(self.blind.call_args.args[0]["backend"], "codex")
        self.evidence.assert_not_called()
