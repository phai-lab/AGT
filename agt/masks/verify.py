from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image

from .sheets import page_candidates, render_candidate_sheets


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def validate_verdicts(answer: dict, schema: dict, template_id: str, page_index: int, expected_ids: list[int]) -> None:
    errors = sorted(Draft202012Validator(schema).iter_errors(answer), key=lambda e: list(e.path))
    if errors:
        raise ValueError("schema: " + "; ".join(f"{'/'.join(str(p) for p in e.path)}: {e.message}" for e in errors[:5]))
    if answer["template_id"] != template_id or answer["page_index"] != page_index:
        raise ValueError("task identity was not returned verbatim")
    ids = [v["candidate_id"] for v in answer["verdicts"]]
    if sorted(ids) != sorted(expected_ids) or len(ids) != len(set(ids)):
        raise ValueError(f"candidate numbers must match the attachments exactly once: got {sorted(ids)}, expected {sorted(expected_ids)}")


def read_proposals(frame_dir: Path) -> dict:
    directory = frame_dir / "proposals"
    proposals = json.loads((directory / "proposals.json").read_text())
    with np.load(directory / "raw_candidates.npz", allow_pickle=False) as handle:
        raw = handle["masks"]
    kept = sorted((d for d in proposals["decisions"] if d["kept"]), key=lambda d: d["candidate_id"])
    return {"proposals": proposals, "raw": raw, "kept": kept}


def build_pages(frame_dir: Path, template_id: str, rgb: np.ndarray, per_page: int) -> list[Path]:
    proposals = read_proposals(frame_dir)
    directory = frame_dir / "verify"
    directory.mkdir(parents=True, exist_ok=True)
    pages = page_candidates(proposals["kept"], per_page)
    page_dirs = []
    for index, page in enumerate(pages):
        page_dir = directory / f"page_{index:02d}"
        page_dir.mkdir(exist_ok=True)
        Image.fromarray(rgb).save(page_dir / "source.png")
        for k, sheet in enumerate(render_candidate_sheets(rgb, proposals["raw"], page)):
            sheet.save(page_dir / f"candidates_{k:02d}.png")
        write_json(page_dir / "candidates.json", {"template_id": template_id, "page_index": index,
                   "candidates": [{k: d[k] for k in ("candidate_id", "index", "phrase", "role", "score", "box_xyxy_pixels", "area_fraction")} for d in page]})
        page_dirs.append(page_dir)
    write_json(directory / "pages.json", {"pages": len(pages)})
    return page_dirs


def send_page(verifier, page_dir: Path, prompt: str, schema: dict, maximum_retries: int) -> dict:
    if (page_dir / "verdicts.json").exists():
        return json.loads((page_dir / "verdicts.json").read_text())
    candidates = json.loads((page_dir / "candidates.json").read_text())
    record = verifier.send_page(page_dir, prompt, schema, maximum_retries)
    if record["status"] != "ready":
        return record
    answer = {k: record[k] for k in ("template_id", "page_index", "verdicts")}
    answer["schema_version"] = schema["properties"]["schema_version"]["const"]
    validate_verdicts(answer, schema, candidates["template_id"], candidates["page_index"],
                      [c["candidate_id"] for c in candidates["candidates"]])
    record = {k: v for k, v in record.items() if k != "reused"}
    write_json(page_dir / "verdicts.json", record)
    return record


def read_verdicts(frame_dir: Path, kept: list[dict]) -> dict[int, dict]:
    directory = frame_dir / "verify"
    pages = json.loads((directory / "pages.json").read_text())["pages"]
    verdict_of = {}
    for index in range(pages):
        page = json.loads((directory / f"page_{index:02d}/verdicts.json").read_text())
        if page.get("status") != "ready":
            raise ValueError(f"{directory}/page_{index:02d}: page is not ready")
        for verdict in page["verdicts"]:
            if verdict["candidate_id"] in verdict_of:
                raise ValueError(f"candidate {verdict['candidate_id']} answered twice")
            verdict_of[verdict["candidate_id"]] = verdict
    expected = {d["candidate_id"] for d in kept}
    if set(verdict_of) != expected:
        raise ValueError(f"verdicts cover candidates {sorted(verdict_of)} but proposals kept {sorted(expected)}")
    return verdict_of
