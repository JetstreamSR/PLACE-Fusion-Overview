"""用合成记录离线验证两版参数的配置、适用层级和拟合图排除规则。"""

import json
import os
import unittest
from hashlib import sha256
from unittest.mock import patch

from workbench.evaluation.calibration import apply, check_profile, fit, load_profile, signature_for
from workbench.location.fusion import fusion_settings, model_label
from predict import translation_config
from workbench.location.vlm import model_settings, prompt_version


def default_signature(backend, profile=None):
    with patch.dict(os.environ, clear=True):
        config = fusion_settings(backend)
        version = prompt_version(model_settings()[1])
        expected = profile["signature"]["translation_version"] if profile else None
        return signature_for(model_label(config), version, config,
                             translation_config(version, backend, match_version=expected))


def synthetic_profile(*, previous_judge=False):
    """Use a historical translation signature with synthetic images and places."""
    signature = default_signature("codex", {"signature": {"translation_version": "ff7f59d4a5e8"}})
    judge = signature.pop("judge_version")
    if previous_judge:
        judge = "d01c9e6f0ff6"
    audit = dict(decision="融合", version=judge, effort=signature.pop("effort"))
    rows = [dict(signature, image_name=f"input-{i}", image_sha256=sha256(f"input-{i}".encode()).hexdigest(),
                 country="法国", city="未知" if i < 10 else "巴黎", confidence=.8,
                 reasoning="合成样例", fusion_audit=json.dumps(audit)) for i in range(20)]
    answers = {r["image_name"]: dict(country="法国", city="巴黎") for r in rows}
    answers["input-0"] = dict(country="泰国", city="曼谷")
    return load_profile(json.dumps(fit(rows, answers)).encode())


class ProfileCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.profile = synthetic_profile(previous_judge=True)
        self.signature = dict(default_signature("codex", self.profile), judge_version="d01c9e6f0ff6")

    def test_reject_v8_profile_for_current_judge(self):
        with self.assertRaisesRegex(ValueError, "评审提示词与校准参数不匹配"):
            check_profile(self.profile, default_signature("codex", self.profile), [])

    def test_v9_cli_only_for_new_photos(self):
        profile = synthetic_profile()
        with self.assertRaisesRegex(ValueError, "翻译配置"):
            check_profile(profile, default_signature("codex"), [])
        sig = default_signature("codex", profile)
        # 走实际新建批次的配置选择，不改动已发布的历史参数。
        from workbench.common.run_history import prediction_plan
        from predict import check_translation
        with patch.dict(os.environ, clear=True):
            plan = prediction_plan({"new.png": b"new"}, sig["model"], sig["prompt_version"],
                                   config=fusion_settings("codex"), calibration=profile)
            self.assertEqual(check_translation(plan)["translation_version"], sig["translation_version"])
        check_profile(profile, sig, [])
        self.assertEqual(len(set(profile["images"])), 20)
        self.assertIsNone(profile["groups"]["城市级"]["offset"])
        self.assertEqual(profile["groups"]["仅国家"]["hits"], 9)
        self.assertEqual(profile["groups"]["仅国家"]["n"], 10)
        self.assertIsNotNone(profile["groups"]["仅国家"]["offset"])
        with self.assertRaisesRegex(ValueError, "重合"):
            check_profile(profile, sig, profile["images"][:1])
        with self.assertRaisesRegex(ValueError, "调用方式"):
            check_profile(profile, default_signature("api"), [])

    def test_portable_profile_contains_only_settings_statistics_and_digests(self):
        self.assertEqual(set(self.profile), {"version", "signature", "groups", "images", "places"})
        self.assertEqual(self.profile["signature"], self.signature)
        self.assertEqual(len(set(self.profile["images"])), 20)
        for field, size in (("images", 64), ("places", 32)):
            for digest in self.profile[field]:
                self.assertEqual(len(digest), size)
                self.assertRegex(digest, r"^[0-9a-f]+$")

    def test_only_country_predictions_change(self):
        fields = self.signature.copy()
        audit = dict(decision="融合", version=fields.pop("judge_version"), effort=fields.pop("effort"))
        rows = [dict(fields, image_sha256=f"{i:064x}", country="泰国", city=city, confidence=.8,
                     reasoning="合成样例", fusion_audit=json.dumps(audit))
                for i, city in enumerate(("曼谷", "未知"))]
        city, country = apply(rows, self.profile)
        self.assertEqual(city["confidence"], .8)
        self.assertEqual(country["raw_confidence"], .8)
        self.assertNotEqual(country["confidence"], .8)

    def test_reject_other_backend(self):
        with self.assertRaisesRegex(ValueError, "调用方式不匹配.*本机 Codex CLI"):
            check_profile(self.profile, default_signature("api"), [])

    def test_explain_configuration_differences(self):
        other = dict(self.signature, judge_version="other", effort="medium")
        with self.assertRaisesRegex(ValueError, "评审提示词、评审推理强度"):
            check_profile(self.profile, other, [])

    def test_reject_fitting_image(self):
        with self.assertRaisesRegex(ValueError, "重合"):
            check_profile(self.profile, self.signature, self.profile["images"][:1])
