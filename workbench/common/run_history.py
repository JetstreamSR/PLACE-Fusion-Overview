"""本地运行记录。清单确定本轮输入，工作簿中的行决定续跑起点。"""

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import BadZipFile

from workbench.evaluation.calibration import FIT_STATUS, check_profile, mark_fit_rows, profile_id, signature_for
from workbench.evaluation.place_text import valid_prediction
from predict import (drop_legacy_fields, now, predict_batch, recorded_translation, restore, route_review,
                     save_results, translation_config, translation_label)
from workbench.common.token_usage import add_translation_tokens, gpt_label, token_report
from workbench.common.sample_images import image_identity, same_image
from workbench.location.vlm import BASELINE, V5_VERSION, V6_VERSION, model_settings, prompt_version, single_models


# 版本对应固定内容，修改 prompt.txt 后不能把旧记录重新标成最新版。
PROMPT_LABELS = {
    "fd36b6c453ec": "V1",
    "5126d6008e81": "V2",
    "57d53f192d74": "V3",
    "348603de2257": "V4",
    V5_VERSION: "V5",
    V6_VERSION: "V6",
    prompt_version(BASELINE): "基线",
}


def version_label(version):
    return PROMPT_LABELS.get(version, "自定义")


def write_progress(folder, plan, completed, status):
    plan.update(completed=completed, status=status, updated_at=now())
    with NamedTemporaryFile(dir=folder, delete=False) as file:
        temp = Path(file.name)
    try:
        temp.write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf-8")
        temp.replace(folder / "progress.json")
    finally:
        temp.unlink(missing_ok=True)


def _check_calibration(plan):
    profile = plan.get("calibration")
    fitting = set(plan.get("fit_names", []))
    if fitting:
        hashes = [item["sha256"] for name, item in plan["images"].items() if name in fitting]
        if (not profile or not plan.get("fusion") or len(fitting) != len(hashes)
                or len(fitting) != len(profile["images"]) or set(hashes) != set(profile["images"])
                or len(fitting) == len(plan["images"])):
            raise ValueError("拟合组必须与参数中的全部原图一一对应，并另有验证图片。")
    if profile is not None:
        signature = signature_for(plan["model"], plan["prompt_version"], plan.get("fusion"), plan.get("translation"))
        # 只对验证组应用参数，仍要检查其中任何一张是否与拟合组重复。
        check_profile(profile, signature, (item["sha256"] for name, item in plan["images"].items()
                                           if name not in fitting))
        return profile_id(profile)
    return None


def prediction_plan(sources, model, version, *, config=None, calibration=None, carried=None,
                    gpt_backend=None, imported=None, history=None):
    """在创建批次和首次调用之前，检查整组图片与本次配置。"""
    images = {}
    for index, (name, source) in enumerate(sources.items()):
        if isinstance(source, bytes):
            path = Path("inputs") / f"{index:05}.img"
            digest = hashlib.sha256(source).hexdigest()
        else:
            path = source.absolute()
            digest = (carried or {}).get(name) or file_hash(path)
        images[name] = dict(path=str(path), sha256=digest)
    plan = dict(model=model, prompt_version=version, total=len(images), images=images)
    if imported:
        translation = recorded_translation(imported[0])
    else:
        reference = (calibration or {}).get("signature") or (history and history.plan.get("translation")) or {}
        translation = translation_config(version, config["backend"] if config else gpt_backend,
                                         match_version=reference.get("translation_version"))
        if translation and not translation["translation_model"]:
            raise ValueError("请在 .env 中填写地名翻译与评审共用的 JUDGE_MODEL。")
    if translation:
        plan["translation"] = translation
    if config:
        plan["fusion"] = config
    if calibration is not None:
        plan["calibration"] = calibration
        if history is not None:
            fit_hashes = set(calibration["images"])
            fitting = [n for n, item in images.items() if item["sha256"] in fit_hashes]
            if fitting:
                # 只有整组复用已完成的原始预测才允许同批展示。也支持从混合批次继续扩充。
                frozen = [r["image_sha256"] for r in history.rows
                          if not r.get("calibration") or r["image_name"] in history.plan.get("fit_names", [])]
                if history.remaining or len(frozen) != len(fit_hashes) or set(frozen) != fit_hashes:
                    raise ValueError("来源批次与校准参数的拟合图片不一致，请选择拟合时使用的完整批次。")
                plan["fit_names"] = fitting
        plan["calibration_id"] = _check_calibration(plan)
    return plan


@dataclass(frozen=True)
class ResultReuse:
    source: Path
    total: int
    matches: dict  # 当前文件名 -> 来源文件名
    mismatched: tuple
    unusable: tuple
    fingerprint: str
    fitting: tuple

    @property
    def remaining(self):
        return self.total - len(self.matches)


def _audit_config(config):
    return dict(model_a=config["a"], model_b=config["b"], judge=config["judge"],
                version=config["version"], effort=config["effort"], backend=config["backend"])


def _match_results(run, plan):
    """只匹配已完成的融合结论。允许改名，同内容有多份记录时用同名消歧。"""
    if run.remaining or not run.plan.get("fusion"):
        raise ValueError("请选择已完成且含配置清单的融合批次。")
    indexed = {}
    for row in run.rows:
        indexed.setdefault(image_identity(row["image_sha256"]), []).append(row)
    config = plan["fusion"]
    expected = _audit_config(config)
    matches, mismatched, unusable = {}, [], []
    fitting = set(plan.get("fit_names", []))
    for name, item in plan["images"].items():
        options = indexed.get(image_identity(item["sha256"]), [])
        if not options:
            continue
        if len(options) > 1:
            options = [r for r in options if r["image_name"] == name]
        if len(options) != 1:
            unusable.append(name)
            continue
        row = options[0]
        audit = json.loads(row["fusion_audit"])
        if (audit["decision"] not in ("采纳 A", "采纳 B", "融合", "仅国家", "拒答")
                or not valid_prediction(row)):
            unusable.append(name)
            continue
        candidates = {role: json.loads(row["fusion_" + role]) for role in ("a", "b")}
        if any(not valid_prediction(c) or not same_image(c.get("image_sha256", item["sha256"]), item["sha256"])
               for c in candidates.values()):
            unusable.append(name)
            continue
        # 补跑批次可能同时含有多种配置，清单相符时仍须检查每一行。
        prior_id = json.loads(row.get("calibration") or "{}").get("id")
        original_fit = name in fitting and not row.get("calibration")
        if (run.plan["fusion"] != config or row["model"] != plan["model"]
                or row["prompt_version"] != plan["prompt_version"]
                or recorded_translation(row) != plan.get("translation")
                or (not original_fit and prior_id != plan.get("calibration_id"))
                or any(audit.get(k) != v for k, v in expected.items())
                or any(c["model"] != config[k] or c.get("prompt_version") != plan["prompt_version"]
                       for k, c in candidates.items())):
            mismatched.append(name)
            continue
        matches[name] = row["image_name"]
    if not fitting <= matches.keys():
        raise ValueError("拟合组无法全部复用。请核对配置，并先处理来源批次的技术失败或降级，再重新拟合。")
    # 保证从预览到点击开始之间，原图、参数、来源结果和人工意见都没有变化。
    snapshot = json.dumps([plan, run.rows], ensure_ascii=False, default=str).encode()
    return ResultReuse(run.folder, plan["total"], matches, tuple(mismatched), tuple(unusable),
                       hashlib.sha256(snapshot).hexdigest(), tuple(plan.get("fit_names", [])))


def preview_result_reuse(sources, run, *, calibration=None, gpt_backend=None):
    from workbench.location.fusion import fusion_settings, model_label
    config = fusion_settings(gpt_backend)
    plan = prediction_plan(sources, model_label(config), prompt_version(model_settings()[1]),
                           config=config, calibration=calibration, history=run)
    return _match_results(run, plan)


def create_run(root, sources, rows=None, *, blind_first=False, fusion=False,
               reuse_a=None, reuse_b=None, reuse_results=None, directory=None, calibration=None, single_model=None,
               gpt_backend=None):
    """首次请求前固定图片顺序。只有上传的字节需要另存原图。"""
    if (reuse_a or reuse_b) and not fusion:
        raise ValueError("只有新建融合批次时可以复用候选结果。")
    if reuse_results is not None and (not fusion or reuse_a or reuse_b or rows):
        raise ValueError("完整结果复用仅适用于新建融合批次，不能同时导入工作簿或复用独立预测。")
    if rows and (fusion or calibration is not None):
        raise ValueError("导入工作簿沿用已保存的结果，请勿同时指定融合或校准。")
    if not sources:
        raise ValueError("没有可处理的图片。")
    if rows:
        model, version = rows[0]["model"], rows[0]["prompt_version"]
        sources = {r["image_name"]: sources[r["image_name"]] for r in rows}
    else:
        model, prompt = model_settings()
        version = prompt_version(prompt)
    if single_model is not None:
        if fusion or rows or single_model not in single_models():
            raise ValueError("请选择已配置的单模型，或刷新页面后重试。")
        model = single_model
    config, borrowed = None, {}
    if fusion:
        from workbench.location.fusion import fusion_settings, model_label, read_candidates
        config = fusion_settings(gpt_backend)
        model = model_label(config)
        for role, previous in (("a", reuse_a), ("b", reuse_b)):
            if previous:
                borrowed[role] = read_candidates(previous, role, config[role], version, sources)
    history = read_run(reuse_results.source) if reuse_results is not None else None
    plan = prediction_plan(sources, model, version, config=config, calibration=calibration,
                           gpt_backend=gpt_backend, imported=rows, history=history)
    if single_model is not None:
        plan["selected_model"] = True
    if reuse_results is not None:
        from workbench.location.fusion import carry_result
        preview = _match_results(history, plan)
        if preview != reuse_results:
            raise ValueError("原图、配置或来源结果已变化，请重新预览后再开始。")
        if not preview.matches:
            raise ValueError("没有可复用的完整结果，请重新选择来源批次。")
        original = {r["image_name"]: r for r in history.rows}
        rows = [carry_result(original[old], history.folder.name, image_name=name)
                for name, old in preview.matches.items()]
        if preview.fitting:
            mark_fit_rows(rows, calibration, set(preview.fitting))
        plan["result_reuse"] = dict(source=history.folder.name, matches=preview.matches,
                                    blind_reviewed=[r["image_name"] for r in rows if r.get("blind_level")])
    elif rows:
        # 补跑工作簿可含不同的评审与翻译配置，按图保存实际使用的模型。
        for row in rows:
            audit = json.loads(row.get("fusion_audit") or "{}")
            if audit.get("carried_from") or audit.get("repair_from"):
                item = plan["images"][row["image_name"]]
                if row["model"] != model:
                    item["saved_model"] = row["model"]
                if recorded_translation(row) != plan.get("translation"):
                    item["saved_translation"] = recorded_translation(row)
    # 已保存的记录沿用预测时的摘要。只允许经图片校验表确认的副本。
    for row in rows or ():
        item = plan["images"][row["image_name"]]
        if not same_image(row["image_sha256"], item["sha256"]):
            raise ValueError("历史结果与所选图片不匹配。")
        item["sha256"] = row["image_sha256"]
    return _save_run(root, sources, plan, rows, borrowed, blind_first, directory)


def _save_run(root, sources, plan, rows, borrowed, blind_first=False, directory=None):
    stamp = datetime.now().astimezone()
    plan.update(started_at=stamp.isoformat(timespec="seconds"), blind_first=blind_first)
    prefix = "补跑_" if plan.get("repair") else "融合_" if plan.get("fusion") else ""
    tag = ("重译_" if plan.get("retranslated_from") else prefix) + version_label(plan["prompt_version"])
    folder = directory or root / f"{stamp:%Y%m%d-%H%M%S}_{tag}_{uuid4().hex[:6]}"
    folder.mkdir(mode=0o700, parents=True)
    for name, source in sources.items():
        if isinstance(source, bytes):
            # 文件名来自上传端，落盘时只使用本地生成的序号。
            (folder / "inputs").mkdir(exist_ok=True)
            (folder / plan["images"][name]["path"]).write_bytes(source)
    if borrowed:
        # 固定复用的首轮结果，不依赖之后的人工审核或外部工作簿变化。
        snapshot = folder / "candidates.json"
        snapshot.write_text(json.dumps(borrowed, ensure_ascii=False), "utf-8")
        plan["reuse_sha256"] = file_hash(snapshot)
        plan["reused"] = list(borrowed)
    if rows:
        save_results(rows, folder / "results.xlsx")
    count = len(rows or [])
    write_progress(folder, plan, count, "已完成" if count == plan["total"] else "待运行")
    return folder


def can_retranslate(rows):
    """仅处理保存了原名和独立评审的完整原分记录，避免将旧译名误作输入。"""
    from workbench.location.translate import FIELDS

    if not rows or not all(row.get("fusion_audit") and row.get("prompt_version") == V6_VERSION
                           and not row.get("calibration") for row in rows):
        return False
    for row in rows:
        for key in (None, "fusion_a", "fusion_b"):
            record = row if not key else json.loads(row.get(key) or "{}")
            if not all(isinstance(record.get(k + "_original"), str) and record[k + "_original"].strip()
                       for k in FIELDS):
                return False
    return True


def create_retranslation_run(folder, *, expected_hash, config, notify=None):
    """只向翻译器提供首轮与候选的原名。新批次没有待定位的图片，不能触发定位或评审。"""
    from workbench.location.fusion import carry_result
    from workbench.location.translate import translate_rows

    with run_lock(folder):
        run = read_run(folder)
        if run.legacy or run.remaining or file_hash(run.path) != expected_hash:
            raise ValueError("请重新打开已完成的原批次，核对后再重译。")
        if not can_retranslate(run.rows):
            raise ValueError("请选择保留原名、未经校准的完整 V6 融合记录。")
        version = run.plan["prompt_version"]
        if not config.get("translation_model") or config != translation_config(version, config["translation_backend"]):
            raise ValueError("翻译配置已变化，请重新核对模型。")
        # 上传时的相对路径仍归原批次所有。沿用路径和摘要，重译不读取图片内容。
        paths = run.sources()
        images = {name: dict(path=str(path.absolute()), sha256=run.plan["images"][name]["sha256"])
                  for name, path in paths.items()}
        rows = [carry_result(r, folder.name, image_name=r["image_name"], retranslated=True) for r in run.rows]
        for row in rows:
            audit = json.loads(row["fusion_audit"])
            images[row["image_name"]].update(saved_model=row["model"], saved_backend=audit.get("backend", "api"))

    translate_rows(rows, version=version, config=config, fresh=True, notify=notify)
    for row in rows:
        add_translation_tokens(row, row)
        row["seconds"] = row["translation_seconds"]
        route_review(row)
    plan = dict(model=run.plan["model"], prompt_version=version, total=len(rows), images=images,
                translation=config, retranslated_from=folder.name)
    if run.plan.get("fusion"):
        plan["fusion"] = run.plan["fusion"]
    return _save_run(folder.parent, paths, plan, rows, {})


def failed_review(row):
    """只收两路定位均有效的评审失败。正常拒答、单路降级和图片损坏均排除。"""
    reason = row.get("reasoning") or ""
    if not reason.startswith("技术失败"):
        return False
    audit = json.loads(row.get("fusion_audit") or "{}")
    # 旧批次未保存失败阶段字段，兼容其固定提示；排除复用两路时原图解码失败的情况。
    if (audit.get("validation_stage") not in ("visual", "decision")
            and not reason.startswith(("技术失败 · 视觉盲审", "技术失败 · 融合裁决"))):
        return False
    return audit.get("decision") == "技术失败" and all(
        valid_prediction(json.loads(row.get(key) or "{}")) for key in ("fusion_a", "fusion_b"))


def create_review_repair_run(folder, names, *, expected_hash):
    """保持来源配置，只重新评审失败的图片。新批次合并未选行，可继续补跑。"""
    return _create_repair_run(folder, names, expected_hash, review_only=True)


def create_repair_run(folder, names, *, gpt_backend, expected_hash):
    return _create_repair_run(folder, names, expected_hash, gpt_backend=gpt_backend)


def _create_repair_run(folder, names, expected_hash, *, gpt_backend=None, review_only=False):
    """将未选行和成功候选冻结到新批次，原始预测与人工记录留在原处。"""
    from workbench.location.fusion import (
        carry_result, failed_candidates, fusion_settings, model_label, reuse_candidate
    )

    with run_lock(folder):
        run = read_run(folder)
        if run.remaining or file_hash(run.path) != expected_hash:
            raise ValueError("批次尚未完成或结果已更新，请重新打开后再补跑。")
        original_config = run.plan.get("fusion")
        if review_only:
            if not original_config or run.plan.get("status") != "已完成":
                raise ValueError("请从已完成且含配置清单的融合批次补跑评审。")
            gpt_backend = original_config["backend"]
            # 空列表表示没有缺失的定位模型，补跑阶段强制复用 A、B。
            eligible = {r["image_name"]: [] for r in run.rows if failed_review(r)}
        else:
            eligible = {r["image_name"]: list(errors) for r in run.rows if (errors := failed_candidates(r))}
        if not names or len(names) != len(set(names)) or any(n not in eligible for n in names):
            raise ValueError("请选择两路定位有效且评审技术失败的图片。" if review_only
                             else "请选择存在定位模型技术失败的图片。")
        targets = {name: eligible[name] for name in names}
        if set(run.plan.get("fit_names", [])) & targets.keys():
            raise ValueError("不能在验证批次补跑拟合图片，请从原批次处理。")
        config = fusion_settings(gpt_backend, recorded=original_config)
        version = prompt_version(model_settings()[1])
        model = model_label(config)
        profile = run.plan.get("calibration")
        translation = translation_config(version, config["backend"],
                                         match_version=(run.plan.get("translation") or {}).get("translation_version"))
        if review_only and (config != original_config or translation != run.plan.get("translation")):
            raise ValueError("评审或翻译配置与来源批次不符，请恢复配置后再补跑。")
        if profile and profile["signature"] != signature_for(model, version, config, translation):
            profile = None
        paths = run.sources()
        if any(row["image_name"] not in paths for row in run.rows):
            raise ValueError("旧记录缺少原图路径，请先导入原图和完整工作簿。")
        sources = {row["image_name"]: paths[row["image_name"]] for row in run.rows}
        # 整行沿用的图片只保留原摘要，补跑不依赖这些原图仍在本机。
        carried = {r["image_name"]: r["image_sha256"] for r in run.rows if r["image_name"] not in targets}
        plan = prediction_plan(sources, model, version, config=config, calibration=profile,
                               carried=carried, history=run)
        plan["repair"] = dict(source=folder.name, targets=targets)
        snapshot = {}
        if review_only:
            plan["repair"]["review_only"] = True
            if run.plan.get("reuse_sha256"):
                data = (folder / "candidates.json").read_bytes()
                if hashlib.sha256(data).hexdigest() != run.plan["reuse_sha256"]:
                    raise ValueError("来源批次的复用候选已变化，请核对原候选记录。")
                snapshot = json.loads(data, object_hook=drop_legacy_fields)
        saved, borrowed = [], {}
        for row in run.rows:
            name = row["image_name"]
            item = plan["images"].get(name)
            if not item or item["sha256"] != row["image_sha256"]:
                raise ValueError(f"{name} 原图缺失或已改变，不能补跑。")
            audit = json.loads(row.get("fusion_audit") or "{}")
            if row["prompt_version"] != version or not audit:
                raise ValueError("定位提示词或融合记录与原批次不符，请恢复配置后再补跑。")
            if name not in targets:
                item.update(saved_model=row["model"], saved_backend=audit.get("backend", "api"))
                if recorded_translation(row) != translation:
                    item["saved_translation"] = recorded_translation(row)
                copied = carry_result(row, folder.name)
                if copied.get("calibration") and not profile:
                    # 旧校准参数不可跨评审配置套用。整张新表统一用原始分。
                    copied["confidence"] = copied.pop("raw_confidence")
                    copied.pop("calibration")
                    route_review(copied)
                saved.append(copied)
                continue
            if review_only and (row["model"] != model or recorded_translation(row) != translation
                                or any(audit.get(k) != v for k, v in _audit_config(config).items())):
                raise ValueError(f"{name} 的评审或翻译配置与来源批次不符。")
            for role in ("a", "b"):
                original = json.loads(row.get("fusion_" + role) or "{}")
                if original.get("model") != config[role] or original.get("prompt_version") != version:
                    raise ValueError(f"{name} 的模型 {role.upper()} 或提示词与原批次不符。")
                if role not in targets[name]:
                    candidate = reuse_candidate(row, role, config[role], version)
                    if review_only and (original.get("image_sha256", item["sha256"]) != item["sha256"]
                                        or snapshot.get(role, {}).get(name, candidate) != candidate):
                        raise ValueError(f"{name} 的候选 {role.upper()} 与原图或候选快照不符。")
                    borrowed.setdefault(role, {})[name] = candidate
        return _save_run(folder.parent, sources, plan, saved, borrowed)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@contextmanager
def run_lock(folder):
    """跨刷新和进程互斥，程序退出后由系统释放锁。"""
    with (folder / ".worker.lock").open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BlockingIOError("该批次正在运行，请刷新历史记录查看进度。") from exc
        yield


def is_running(folder):
    if not (folder / ".worker.lock").exists():
        return False
    try:
        with run_lock(folder):
            return False
    except BlockingIOError:
        return True


@dataclass
class Run:
    folder: Path
    plan: dict
    rows: list

    @property
    def legacy(self):
        return "images" not in self.plan

    @property
    def path(self):
        return self.folder / ("review.xlsx" if self.legacy else "results.xlsx")

    @property
    def remaining(self):
        return self.plan["total"] - len(self.rows)

    def sources(self, *, verify=False):
        """历史结果可单独阅读。续跑校验本次请求的原图，审核时另行逐张校验。"""
        if self.legacy:
            project = self.folder.parent.parent
            roots = [project / "data" / "images", project / "test-images"]
            sources = {}
            for row in self.rows:
                name = row["image_name"]
                for root in roots:
                    path = root / Path(name).name
                    if path.is_file() and file_hash(path) == row["image_sha256"]:
                        sources[name] = path
                        break
            return sources
        sources = {}
        for name, item in self.plan["images"].items():
            path = self.folder / item["path"]
            if verify and "saved_model" not in item and (not path.is_file() or not same_image(file_hash(path), item["sha256"])):
                raise ValueError(f"原图缺失或内容已改变，请恢复 {name} 后继续。原路径为 {path}")
            sources[name] = path
        return sources


def read_run(folder):
    manifest = folder / "progress.json"
    path = folder / "results.xlsx"
    if not manifest.exists():
        # 老版本没有清单，只恢复已知的结果，不能把其他样图当成漏跑。
        review = folder / "review.xlsx"
        rows = restore(review if review.exists() else path)
        plan = dict(started_at=rows[0]["timestamp"], model=rows[0]["model"],
                    prompt_version=rows[0]["prompt_version"], total=len(rows))
    else:
        plan = json.loads(manifest.read_text("utf-8"))
        if plan.get("fusion"):
            drop_legacy_fields(plan["fusion"])
            if plan["fusion"].setdefault("backend", "api") not in ("api", "codex"):
                raise ValueError("本批次的 GPT 通道无效，请核对批次文件。")
        images = plan["images"]
        rows = restore(path) if path.exists() else []
        if not images or len(images) != plan["total"] or len(rows) < plan["completed"]:
            raise ValueError("输入清单或工作簿缺行，请检查批次文件。")
        identifier = _check_calibration(plan)
        if identifier != plan.get("calibration_id"):
            raise ValueError("本批校准参数已更改，请恢复原始参数。")
        reused = plan.get("result_reuse")
        fitting = set(plan.get("fit_names", []))
        saved_names = {r["image_name"] for r in rows}
        if fitting:
            frozen = reused["matches"].keys() if reused else set()
            if plan.get("repair"):
                frozen = images.keys() - plan["repair"]["targets"].keys()
            if not fitting <= frozen or not fitting <= saved_names:
                raise ValueError("拟合组复用记录缺失，已停止恢复，避免重复发送。")
        if plan.get("retranslated_from") and saved_names != images.keys():
            raise ValueError("重译记录缺行，已停止恢复，避免重新定位。")
        if reused and not reused["matches"].keys() <= saved_names:
            raise ValueError("完整复用的记录有缺失，已停止恢复以免重复提交。")
        for row in rows:
            item = images.get(row["image_name"])
            if not item or row["image_sha256"] != item["sha256"] or row["prompt_version"] != plan["prompt_version"] or (
                    row["model"] != item.get("saved_model", plan["model"])):
                raise ValueError("工作簿与本轮清单不匹配，已停止恢复。")
            if recorded_translation(row) != item.get("saved_translation", plan.get("translation")):
                raise ValueError("工作簿与本批翻译配置不一致。")
            if plan.get("fusion"):
                if not row.get("fusion_audit"):
                    raise ValueError("工作簿缺少本批融合记录，已停止恢复。")
                audit = json.loads(row["fusion_audit"])
                if audit.get("backend", "api") != item.get("saved_backend", plan["fusion"]["backend"]):
                    raise ValueError("工作簿与本批 GPT 通道不一致，已停止恢复。")
                if reused and row["image_name"] in reused["matches"] and (
                        audit.get("carried_from") != reused["source"]
                        or audit.get("source_image_name") != reused["matches"][row["image_name"]]):
                    raise ValueError("完整复用的来源与清单不一致，已停止恢复。")
            # 单独导入已完成的工作簿不需要校准文件。续跑必须匹配原参数。
            if identifier or len(rows) < plan["total"]:
                metadata = json.loads(row.get("calibration") or "{}")
                if metadata.get("id") != identifier:
                    raise ValueError("工作簿与批次的校准参数不一致，已停止恢复。")
                if (metadata.get("status") == FIT_STATUS) != (row["image_name"] in fitting):
                    raise ValueError("工作簿与清单中的拟合组不一致，已停止恢复。")
    if not all(isinstance(plan.get(key), str) and plan[key] for key in ("started_at", "model", "prompt_version")):
        raise ValueError("运行记录缺少时间、模型或提示词版本。")
    for row in rows:
        if not isinstance(row["reasoning"], str) or not isinstance(row["image_name"], str):
            raise ValueError("工作簿缺少图片名或定位依据。")
        route_review(row)
    return Run(folder, plan, rows)


def list_runs(root):
    records, errors, seen = [], [], set()
    for folder in sorted(root.glob("*/")):
        if not folder.is_dir():
            continue
        try:
            digest = None
            if not (folder / "progress.json").exists():
                path = folder / "results.xlsx"
                if not path.is_file():
                    continue
                digest = file_hash(path)
                if digest in seen:
                    continue
            record = read_run(folder)
            datetime.fromisoformat(record.plan["started_at"])
            if digest:
                seen.add(digest)
            records.append(record)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, BadZipFile) as exc:
            errors.append(f"{folder.name} 无法读取，{exc}")
    return sorted(records, key=lambda r: r.plan["started_at"], reverse=True), errors


def continue_run(folder, notify=None):
    """工作线程独立写进度。即使浏览器离开，已保存的行也不会被重复提交。"""
    with run_lock(folder):
        run = read_run(folder)
        if not run.remaining:
            return run.rows
        plan = run.plan
        pause = folder / ".pause"
        pause.unlink(missing_ok=True)
        sources = run.sources(verify=True)
        write_progress(folder, plan, len(run.rows), "运行中")

        def saved(count, name):
            status = "已完成" if count == plan["total"] else "运行中"
            if status == "运行中" and pause.exists():
                status = "已暂停"
            write_progress(folder, plan, count, status)
            return status != "已暂停"

        try:
            runner = predict_batch
            if plan.get("fusion"):
                from workbench.location.fusion import fuse_batch
                runner = fuse_batch
            return runner(sources, run.path, saved=run.rows, plan=plan,
                          notify=notify, progress=saved)
        except Exception:
            write_progress(folder, plan, plan["completed"], "已中断")
            raise


def fusion_cli(files, output, args, *, calibration=None):
    """以同名 .fusion 目录独立保存阶段进度，完成后导出用户指定的工作簿。"""
    folder = output.with_suffix(".fusion")
    backend = args.gpt_backend or "api"
    if args.resume:
        if args.reuse_a or args.reuse_b or calibration is not None:
            raise ValueError("续跑会沿用原候选和校准参数。请去掉 --reuse_a、--reuse_b 和 --calibration 及其值。")
        run = read_run(folder)
        if not run.plan.get("fusion") or run.sources() != {n: p.absolute() for n, p in files.items()}:
            raise ValueError("输入目录或图片清单与待续跑的融合批次不符。")
        original = run.plan["fusion"]["backend"]
        if backend != original:
            raise ValueError(f"续跑不能切换 GPT 通道，请指定 --gpt-backend {original} 确认使用原通道，或新建批次。")
    else:
        if folder.exists():
            raise ValueError(f"{folder} 已存在，请使用 --resume 续跑或换一个输出文件名。")
        create_run(output.parent, files, fusion=True, directory=folder,
                   reuse_a=args.reuse_a, reuse_b=args.reuse_b, calibration=calibration,
                   gpt_backend=backend)
        run = read_run(folder)
    resume = "--resume --gpt-backend codex" if backend == "codex" else "--resume"
    print(f"进度保存在 {folder}。中断后请保留此目录，沿用原输入和输出，加 {resume} 续跑。"
          "若用过 --reuse_a、--reuse_b 或 --calibration，请去掉这些参数及其值。")
    config = run.plan["fusion"]
    method = gpt_label(config["judge"], config["effort"], config["backend"])
    billing = "使用 ChatGPT 订阅额度" if config["backend"] == "codex" else "按 API 用量计费"
    print(f"评审配置 C · {method}，{billing}。百炼另计。", flush=True)
    if translation := run.plan.get("translation"):
        print(translation_label(translation), flush=True)

    def show_stage(label, value=None):
        if label == "已保存":
            print(f"已保存 {value['image_name']}\n{token_report([value])}", flush=True)
        elif value is None:
            print(label, flush=True)

    rows = continue_run(folder, show_stage)
    save_results(rows, output)
    return rows
