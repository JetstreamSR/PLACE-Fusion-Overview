"""独立审核的本地进度。模型只获得图片或裁图描述，答案仅交给汇总器。"""

import hashlib
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

from workbench.common.run_history import run_lock
from workbench.common.sample_images import same_image
from workbench.common.token_usage import analysis_usage, gpt_label, token_counts
from workbench.evaluation import audit_model
from workbench.evaluation.audit_summary import evidence_boxes, summarize
from workbench.evaluation.place_text import is_refusal, valid_prediction
from workbench.evaluation.review import archive_answers, archive_votes, review_digest, saved_ai_review


def _key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _save(path, data):
    # 锁只保护本批审核目录，不改变首轮工作簿和定位任务的运行状态。
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        tmp = Path(target.name)
    try:
        tmp.write_text(json.dumps(dict(data=data, checksum=_key(data)), ensure_ascii=False), "utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _read(path):
    try:
        raw = json.loads(path.read_bytes())
        data = raw["data"]
        if (raw["checksum"] == _key(data) and data["digest"] == path.parent.name
                and _key(data["config"]) == path.stem and data["config"]["backend"] in ("api", "codex")
                and all(isinstance(data[k], dict) for k in ("blind", "evidence", "errors"))
                and isinstance(data["calls"], list)):
            return data
    except (TypeError, KeyError, ValueError, OSError, RecursionError):
        pass
    return None


def compatible(records, answers):
    """真值可缺行；带图片摘要的答案必须对应本批。"""
    return not answers or all(not (a.get("SHA-256") and records[n].get("image_sha256")) or
                              a["SHA-256"].lower() == records[n]["image_sha256"].lower()
                              for n, a in answers.items() if n in records)


def _latest(folder):
    try:
        for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            if data := _read(path):
                return data
    except OSError:
        pass
    return None


def saved_review(root, records, answers=None):
    """浏览、评估、导出共用本地判断。换答案时只在本机重新核对，不复用原分数。"""
    if not compatible(records, answers):
        return None
    data = _latest(root / review_digest(records)) if root else None
    if not data:
        return saved_ai_review(records, answers)
    return review_for(data, records, answers)


def review_for(data, records, answers=None, *, full=None):
    """只用所选配置下的判断。已核实的 V9 旧实验可用于补充全量盲审。"""
    if data.get("digest") != review_digest(records) or not compatible(records, answers):
        return None
    try:
        archived = archive_votes(records, answers) if data["seeded"] else None
        if data["seeded"] and not archived:
            return None
        blind, evidence = _votes(data, archived)
        if archived and answers is None:
            answers = archive_answers(archived)
        if full is None:
            full = data["full"]
        result = summarize(records, blind, evidence, answers=answers, full=full)
        config = data["config"]
        result["config"] = config
        result["lines"].extend([
            "审核模型　" + gpt_label(config["model"], config["effort"], config["backend"]),
            analysis_usage(data["calls"], "本配置累计用量（含重试）"),
        ])
        if archived:
            result["lines"].append("拒答和证据沿用 V9 已保存的 AI 审核。上方模型和用量仅指补充审核。")
        return result
    except (ValueError, TypeError, AttributeError, KeyError, IndexError):
        return saved_ai_review(records, answers)


def _votes(data, archived):
    return tuple({**(archived[k] if archived else {}), **data[k]} for k in ("blind", "evidence"))


class Plan:
    """标准和全量按同一批图片、模型与提示词共享已完成的独立判读。"""

    def __init__(self, root, records, config, *, full=False, answers=None):
        if not compatible(records, answers):
            raise ValueError("标准答案的图片摘要与预测表不一致，请核对后重试。")
        digest = review_digest(records)
        self.folder = root / digest
        self.path = self.folder / (_key(config) + ".json")
        self.config = config
        self.archived = archive_votes(records, answers)
        self.records = records
        self.full = full
        self.blind = [n for n, row in records.items() if valid_prediction(row) and (full or is_refusal(row))]
        self.boxes = {n: boxes for n, row in records.items() if (boxes := evidence_boxes(row))}
        self.data = _read(self.path) or dict(digest=digest, config=config, blind={}, evidence={}, full=False,
                                              errors={}, calls=[], seeded=bool(self.archived))
        if self.data["seeded"] and not self.archived:
            raise ValueError("本次答案与原 V9 审核不匹配，请核对答案表。")
        known, checked = _votes(self.data, self.archived)
        self.pending = [("blind", n) for n in self.blind if n not in known]
        self.pending += [("evidence", n) for n in self.boxes if n not in checked]

    @property
    def identity(self):
        return _key([self.path.name, self.folder.name, self.full, self.pending])

    @property
    def errors(self):
        return {key: msg for key, msg in self.data["errors"].items()
                if key.startswith("证据核验 · ") or key.removeprefix("匿名判读 · ") in self.blind}

    def run(self, sources, notify=None):
        """在每次请求结束后落盘。失败不作为拒答或证据投票，下次只补未完成的项。"""
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        data = self.data
        calls = []
        skipped = {}
        queue = list(self.pending)
        random.SystemRandom().shuffle(queue)
        # 先独立看完原图，证据核验始终使用另一条全新的请求。
        queue.sort(key=lambda t: t[0])
        with run_lock(self.folder):
            previous = _read(self.path)
            if ((previous is not None and previous != data) or (previous is None and data["calls"])
                    or review_digest(self.records) != data["digest"]):
                raise ValueError("审核进度已更新，请刷新后继续。")
            if self.path.exists() and previous is None:
                raise ValueError("本批审核记录损坏，请先备份并移走损坏的记录。")
            if any(name in data[kind] for kind, name in queue):
                raise ValueError("审核已保存，请刷新查看进度。")
            data["full"] |= self.full
            for index, (kind, name) in enumerate(queue, 1):
                label = "匿名判读" if kind == "blind" else "证据核验"
                if notify:
                    notify(index, len(queue), label)
                key = label + " · " + name
                source = sources.get(name)
                try:
                    raw = source.read_bytes() if isinstance(source, Path) else source
                except OSError:
                    raw = None
                if not raw or not same_image(hashlib.sha256(raw).hexdigest(), self.records[name].get("image_sha256")):
                    skipped[key] = "原图缺失或内容不一致"
                    continue
                stop = False
                try:
                    if kind == "blind":
                        vote, stats = audit_model.blind(self.config, raw)
                    else:
                        vote, stats = audit_model.evidence(self.config, raw, self.boxes[name])
                    data[kind][name] = vote
                    data["errors"].pop(key, None)
                except audit_model.AuditError as exc:
                    stats, stop = exc.usage, exc.stop
                    data["errors"][key] = str(exc)
                calls.append(token_counts(stats))
                data["calls"].append(calls[-1])
                _save(self.path, data)
                if stop:
                    break
        return calls, {**self.errors, **skipped}
