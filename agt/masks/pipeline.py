from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from .postprocess import assemble_entities, grid_masks, panel_edge_settings
from .proposals import filter_proposals, iou, proposal_settings, validate_vocabulary
from .sheets import outline
from .verify import build_pages, read_proposals, read_verdicts, send_page, write_json

SCHEMA = "clip_masks_v1"
CONTEXT_POSITIONS = [0, 5, 10, 15]
GRID = (518, 294)
OVERLAY_COLOUR = (255, 0, 255)


def load_config(path) -> dict:
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    sam3, verify, post = config["sam3"], config["verify"], config["postprocess"]
    sam3["proposal_filter"] = proposal_settings(sam3["proposal_filter"])
    validate_vocabulary(sam3["vocabulary"])
    post["panel_edge"] = panel_edge_settings(post["panel_edge"])
    verify["prompt"] = (path.parent / verify["prompt_file"]).read_text(encoding="utf-8")
    verify["schema"] = json.loads((path.parent / verify["schema_file"]).read_text())
    return config


def read_export(export, clips=None) -> list[dict]:
    export = Path(export)
    frames = []
    for cid in json.loads((export / "manifest.json").read_text())["clips"]:
        if clips and cid not in clips:
            continue
        clip = json.loads((export / cid / "clip.json").read_text())
        if clip["context_positions"] != CONTEXT_POSITIONS:
            raise ValueError(f"{cid}: expected input frames at positions {CONTEXT_POSITIONS}")
        for pos in CONTEXT_POSITIONS:
            frames.append({"clip_id": cid, "position": pos, "path": export / cid / clip["frame_files"][pos],
                           "template_id": f"{cid}_frame_{pos:02d}"})
    return frames


def frame_dir(out, frame) -> Path:
    return Path(out) / "work" / frame["template_id"]


def read_rgb(path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def select_candidates(directory: Path, frame: dict, config: dict) -> int:
    proposals = directory / "proposals"
    with np.load(proposals / "raw_candidates.npz", allow_pickle=False) as handle:
        raw = handle["masks"]
    sam3_out = json.loads((proposals / "sam3_candidates.json").read_text())
    decisions, summary = filter_proposals(raw, sam3_out["candidates"], config["sam3"]["proposal_filter"])
    write_json(proposals / "proposals.json", {"template_id": frame["template_id"], "summary": summary,
                                              "decisions": decisions, "resolution": sam3_out["resolution"]})
    pages = build_pages(directory, frame["template_id"], read_rgb(frame["path"]), config["verify"]["candidates_per_request"])
    return len(pages)


def propose(export, out, config: dict, checkpoint: str | None = None, device: str = "cuda", clips=None) -> dict:
    from .sam3_proposer import Sam3Proposer
    frames = [f for f in read_export(export, clips) if not (frame_dir(out, f) / "verify/pages.json").exists()]
    if not frames:
        return {"stage": "propose", "frames": 0}
    sam3 = config["sam3"]
    proposer = Sam3Proposer(checkpoint, sam3["confidence_threshold"], device)
    queries = [{"phrase": e["phrase"], "role": e["role"]} for e in sam3["vocabulary"]]
    pages = 0
    for frame in frames:
        directory = frame_dir(out, frame) / "proposals"
        directory.mkdir(parents=True, exist_ok=True)
        masks, candidates, size = proposer.run(frame["path"], queries)
        np.savez_compressed(directory / "raw_candidates.npz", masks=masks)
        write_json(directory / "sam3_candidates.json", {"candidates": candidates, "resolution": list(size)})
        pages += select_candidates(frame_dir(out, frame), frame, config)
        print(json.dumps({"frame": frame["template_id"], "raw_candidates": len(candidates)}), flush=True)
    import torch
    del proposer
    torch.cuda.empty_cache()
    return {"stage": "propose", "frames": len(frames), "pages": pages}


def verify(export, out, config: dict, verifier, clips=None) -> dict:
    settings = config["verify"]
    failed, sent = [], 0
    for frame in read_export(export, clips):
        directory = frame_dir(out, frame) / "verify"
        for index in range(json.loads((directory / "pages.json").read_text())["pages"]):
            page = directory / f"page_{index:02d}"
            record = send_page(verifier, page, settings["prompt"], settings["schema"], settings["maximum_retries"])
            sent += 1
            if record["status"] != "ready":
                failed.append({"page": str(page), "errors": record.get("errors")})
            print(json.dumps({"page": f"{frame['template_id']}/page_{index:02d}", "status": record["status"]}), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} page(s) failed verification; rerun verify to retry only those: {failed}")
    return {"stage": "verify", "pages": sent}


def frame_mask(directory: Path, config: dict) -> dict:
    post = config["postprocess"]
    p = read_proposals(directory)
    verdict_of = read_verdicts(directory, p["kept"])
    a = assemble_entities(p["raw"], p["kept"], verdict_of, post)
    target = grid_masks(a["repaired"], a["roles"], GRID, bottom_ratio=post["bottom_opaque_ratio"], edge_settings=post["panel_edge"])
    overlay_indices = [i for i, entity in enumerate(a["entities"]) if entity["category"] == "overlay"]
    overlay = np.any(target["entities"][overlay_indices], axis=0).astype(np.uint8)
    np.savez_compressed(directory / "frame_mask.npz", solid_mask_hard=target["mask"], overlay_hard=overlay)
    return {"mask": target["mask"], "overlay": overlay,
            "stats": {"raw_candidates": len(p["raw"]), "candidates": len(p["kept"]), "overlay_yes": len(overlay_indices),
                      "no_candidates": not p["kept"], **a["summary"]}}


def vote_masks(per_frame: np.ndarray, vote_min: int = 3) -> tuple[np.ndarray, np.ndarray]:
    if per_frame.dtype != np.uint8 or per_frame.shape != (4, GRID[1], GRID[0]):
        raise ValueError("per_frame must be uint8 [4,294,518]")
    votes = per_frame.sum(axis=0, dtype=np.uint8)
    return (votes >= vote_min).astype(np.uint8), votes


def finish(export, out, config: dict, clips=None) -> dict:
    out = Path(out)
    vote_min = config["vote"]["min_votes"]
    frames = read_export(export, clips)
    done, stats = [], {}
    (out / "qc").mkdir(parents=True, exist_ok=True)
    for cid in dict.fromkeys(f["clip_id"] for f in frames):
        clip_frames = [f for f in frames if f["clip_id"] == cid]
        results = [frame_mask(frame_dir(out, f), config) for f in clip_frames]
        per_frame = np.stack([r["mask"] for r in results])
        occluder, votes = vote_masks(per_frame, vote_min)
        np.savez_compressed(out / f"{cid}.npz", solid_mask_hard=occluder, per_frame=per_frame, votes=votes)
        frame_stats = [r["stats"] for r in results]
        stats[cid] = {"area_fraction": float(occluder.mean()),
                      "per_frame_area_fraction": [float(m.mean()) for m in per_frame],
                      "frame_vote_iou": [iou(m, occluder) for m in per_frame],
                      "no_candidate_positions": [f["position"] for f, s in zip(clip_frames, frame_stats) if s["no_candidates"]],
                      "no_accepted_positions": [f["position"] for f, s in zip(clip_frames, frame_stats) if s["yes"] == 0],
                      "verified_yes": sum(s["yes"] for s in frame_stats),
                      "verified_overlay_yes": sum(s["overlay_yes"] for s in frame_stats), "per_frame": frame_stats}
        qc_image(out / "qc" / f"{cid}.png", cid, clip_frames, occluder, per_frame, [r["overlay"] for r in results], frame_stats)
        done.append(cid)
    write_json(out / "stats.json", stats)
    write_json(out / "manifest.json", {"schema": SCHEMA, "grid_hw": [GRID[1], GRID[0]], "context_positions": CONTEXT_POSITIONS,
                                       "vote_min": vote_min, "clips": done})
    return {"stage": "finish", "clips": len(done), "out": str(out)}


def qc_image(path: Path, cid: str, frames: list[dict], occluder, per_frame, overlays, frame_stats) -> None:
    edge = outline(occluder.astype(bool))
    canvas = Image.new("RGB", (2 * GRID[0], 2 * (GRID[1] + 26) + 26), "#101820")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), f"{cid} | RED: per-frame; GREEN: vote; MAGENTA: accepted overlay", fill="white")
    for i, frame in enumerate(frames):
        with Image.open(frame["path"]) as im:
            rgb = np.asarray(im.convert("RGB").resize(GRID, Image.Resampling.BICUBIC)).copy()
        mask = per_frame[i].astype(bool)
        rgb[mask] = (rgb[mask] * .55 + np.array([255, 0, 0]) * .45).astype(np.uint8)
        rgb[edge] = [0, 255, 0]
        rgb[outline(overlays[i].astype(bool))] = OVERLAY_COLOUR
        x, y = (i % 2) * GRID[0], 26 + (i // 2) * (GRID[1] + 26)
        s = frame_stats[i]
        draw.text((x + 6, y + 6), f"pos {frame['position']:02d} | candidates {s['candidates']} | yes {s['yes']} | overlay {s['overlay_yes']}"
                  + (" | NO CANDIDATES" if s["no_candidates"] else ""), fill="white")
        canvas.paste(Image.fromarray(rgb), (x, y + 26))
    canvas.save(path)
