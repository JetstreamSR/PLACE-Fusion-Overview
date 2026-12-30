"""The bundled photos and their local, editable demo run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from workbench import PROJECT_ROOT

DATASET = PROJECT_ROOT / "data"
EXAMPLE = PROJECT_ROOT / "runs" / "demo-v9"


def image_identity(digest):
    """Match the same hexadecimal file digest in lowercase and uppercase workbooks."""
    return digest.lower() if isinstance(digest, str) else digest


def same_image(actual, expected):
    """A filename alone cannot establish identity."""
    return bool(actual and expected and image_identity(actual) == image_identity(expected))


def prepare_example(folder, dataset):
    """Create a local workbook once. Never overwrite edits or resume a partial run."""
    from predict import now, recorded_translation, save_results

    if folder.exists() or folder.is_symlink():
        return
    rows = json.loads((dataset / "demo.json").read_bytes())
    images = {}
    audit = rows[0]["fusion_audit"]
    for row in rows:
        name = row["image_name"]
        if not name or name != Path(name).name or name in images:
            raise ValueError("Invalid demo image name")
        images[name] = {"path": f"../../data/images/{name}", "sha256": row["image_sha256"]}
        for key in ("fusion_a", "fusion_b", "fusion_audit"):
            row[key] = json.dumps(row[key], ensure_ascii=False, separators=(",", ":"))
    fusion = {key: audit[key] for key in ("version", "judge", "effort", "backend")}
    fusion.update(a=audit["model_a"], b=audit["model_b"])
    plan = dict(model=rows[0]["model"], prompt_version=rows[0]["prompt_version"], images=images,
                translation=recorded_translation(rows[0]), fusion=fusion, started_at=now(),
                total=len(rows), completed=len(rows), status="已完成", blind_first=False)
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Build outside the history directory. Concurrent sessions only see complete runs.
    with TemporaryDirectory(dir=folder.parent.parent) as temp:
        stage = Path(temp) / "demo"
        save_results(rows, stage / "results.xlsx")
        (stage / "progress.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf-8")
        try:
            stage.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
