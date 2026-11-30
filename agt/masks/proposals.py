from __future__ import annotations

import math
import numpy as np

ROLES = {"dashboard", "hood", "pillar", "object"}
PANEL_ROLES = {"dashboard", "hood"}
DEFAULT_PROPOSAL_FILTER = {"max_area_fraction": 0.6, "dedup_iou": 0.9, "min_area_pixels": 64,
                           "min_score_by_role": None,
                           "max_candidates_by_role": None,
                           "panel_bottom_reach_fraction": None,
                           "hood_min_width_fraction": None}


def proposal_settings(params: dict | None) -> dict:
    merged = {**DEFAULT_PROPOSAL_FILTER, **(params or {})}
    if set(merged) != set(DEFAULT_PROPOSAL_FILTER):
        raise ValueError("unknown proposal filter parameter")
    if merged["max_candidates_by_role"] is None or set(merged["max_candidates_by_role"]) != ROLES:
        raise ValueError("max_candidates_by_role must give a cap for every role")
    return merged


def validate_vocabulary(vocabulary: list[dict]) -> list[dict]:
    if not isinstance(vocabulary, list) or not vocabulary:
        raise ValueError("vocabulary must be a nonempty list")
    seen = set()
    for entry in vocabulary:
        phrase, role = entry.get("phrase"), entry.get("role")
        if not isinstance(phrase, str) or not phrase.strip() or role not in ROLES:
            raise ValueError("vocabulary entries need a phrase and a known role")
        if phrase in seen:
            raise ValueError(f"duplicate vocabulary phrase: {phrase}")
        seen.add(phrase)
    return vocabulary


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def filter_proposals(masks: np.ndarray, candidates: list[dict], settings: dict) -> tuple[list[dict], dict]:
    settings = proposal_settings(settings)
    if masks.ndim != 3 or len(candidates) != len(masks):
        raise ValueError("candidates must align with [N,H,W] masks")
    height, width = masks.shape[1:]
    total = height * width
    decisions = []
    for candidate in candidates:
        mask = masks[candidate["index"]].astype(bool)
        area = int(mask.sum())
        reasons = []
        if area < settings["min_area_pixels"]:
            reasons.append("too small or empty")
        if area / total > settings["max_area_fraction"]:
            reasons.append("excessive area")
        if candidate.get("role") not in ROLES:
            raise ValueError("unknown proposal role")
        if not np.isfinite(candidate.get("score", np.nan)):
            reasons.append("invalid score")
        floor = (settings["min_score_by_role"] or {}).get(candidate["role"])
        if floor is not None and not reasons and candidate["score"] < floor:
            reasons.append(f"score below {candidate['role']} floor {floor}")
        decisions.append({**candidate, "area_pixels": area, "area_fraction": area / total, "reasons": reasons, "kept": False})
    reach, min_width = settings["panel_bottom_reach_fraction"], settings["hood_min_width_fraction"]
    if reach is not None:
        band_top = height * (1 - reach) - 1
        for decision in decisions:
            if decision["reasons"] or decision["role"] not in PANEL_ROLES:
                continue
            mask = masks[decision["index"]].astype(bool)
            bottom = int(np.flatnonzero(mask.any(axis=1)).max())
            if bottom >= band_top:
                continue
            if decision["role"] == "hood" and min_width is not None and mask.any(axis=0).mean() >= min_width:
                continue
            decision["reasons"].append(f"{decision['role']} candidate does not reach the bottom {reach:g} of the frame"
                                       + (f" and spans less than {min_width:g} of its width" if decision["role"] == "hood" and min_width is not None else ""))
    survivors = sorted([d for d in decisions if not d["reasons"]], key=lambda d: -d["score"])
    kept = []
    for decision in survivors:
        duplicate = next((k for k in kept if iou(masks[k["index"]], masks[decision["index"]]) > settings["dedup_iou"]), None)
        if duplicate is not None:
            decision["reasons"].append(f"duplicate of candidate {duplicate['index']} (IoU > {settings['dedup_iou']})")
            continue
        kept.append(decision)
    by_role = settings["max_candidates_by_role"]
    counts, capped = {}, []
    for decision in kept:
        cap = by_role[decision["role"]]
        counts[decision["role"]] = counts.get(decision["role"], 0) + 1
        if counts[decision["role"]] > cap:
            decision["reasons"].append(f"beyond top-{cap} {decision['role']} candidates by score")
        else:
            capped.append(decision)
    truncated, kept = len(kept) - len(capped), capped
    for position, decision in enumerate(kept):
        decision["kept"] = True
        decision["candidate_id"] = position
    summary = {"raw_candidates": len(candidates), "kept": len(kept), "truncated_by_cap": truncated,
               "rejected": len(candidates) - len(kept), "settings": settings}
    return decisions, summary
