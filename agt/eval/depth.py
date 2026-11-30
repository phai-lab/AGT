from __future__ import annotations

from pathlib import Path

import numpy as np

Z_MAX_M = 75.0
SKY_THRESHOLD = 128
MAX_TIME_OFFSET_MS = 50.0
MIN_NATIVE_CELLS = 2000
GRID = (518, 294)
DEPTH_FILE = 'depth.h5'
SKY_FILE = 'sky.h5'


def eval_mask(gt, valid, sky=None, z_max=Z_MAX_M):
    gt = np.asarray(gt)
    mask = np.asarray(valid, bool) & np.isfinite(gt)
    with np.errstate(invalid='ignore'):
        mask &= (gt > 0) & (gt <= z_max)
    if sky is not None:
        mask &= ~np.asarray(sky, bool)
    return mask


def missing_mask(pred, alpha, eps):
    missing = ~np.isfinite(pred)
    if alpha is not None:
        alpha = np.asarray(alpha, np.float64)
        with np.errstate(invalid='ignore'):
            missing |= ~(np.isfinite(alpha) & (alpha > eps))
    return missing


def frame_drmse(pred, gt, mask, *, alpha=None, eps):
    mask = np.asarray(mask, bool)
    n = int(mask.sum())
    if n == 0:
        raise ValueError('Frame has no valid GT pixel; it must be excluded')
    g = np.asarray(gt, np.float64)[mask]
    g_mean = float(g.mean())
    sigma = float(np.sqrt(np.mean((g - g_mean) ** 2)))
    if pred is None:
        missing = np.ones(n, bool)
        p = np.zeros(n)
    else:
        p = np.asarray(pred, np.float64)[mask]
        missing = missing_mask(p, None if alpha is None else np.asarray(alpha)[mask], eps)
    fit = ~missing
    n_fit = int(fit.sum())
    a, b, rank = 0., g_mean, 0
    if n_fit == 0:
        status = 'all_missing'
        sq_fit = 0.
    else:
        pf, gf = p[fit], g[fit]
        if n_fit >= 2:
            design = np.stack([pf, np.ones_like(pf)], axis=1)
            coef, _, rank, _ = np.linalg.lstsq(design, gf, rcond=None)
            rank = int(rank)
        if n_fit >= 2 and rank == 2:
            a, b = float(coef[0]), float(coef[1])
            status = 'fit'
        else:
            a, b = 0., float(gf.mean())
            status = 'degenerate'
        sq_fit = float(np.sum((a * pf + b - gf) ** 2))
    sq_missing = float(np.sum((g[missing] - g_mean) ** 2))
    value = float(np.sqrt((sq_fit + sq_missing) / n))
    return {'value': value, 'a': a, 'b': b, 'rank': rank, 'status': status, 'n_valid': n,
            'n_missing': int(missing.sum()), 'n_fit': n_fit, 'sigma_gt': sigma, 'gt_mean': g_mean,
            'a_nonpositive': bool(status == 'fit' and a <= 0)}


def frame_metrics(pred, gt, mask, *, alpha=None, eps, regions=None):
    mask = np.asarray(mask, bool)
    fit = frame_drmse(pred, gt, mask, alpha=alpha, eps=eps)
    gt = np.asarray(gt, np.float64)
    missing = np.ones(mask.shape, bool) if pred is None else missing_mask(np.asarray(pred), alpha, eps)
    prediction = np.zeros_like(gt) if pred is None else np.asarray(pred, np.float64)
    aligned = fit['a'] * np.where(missing, 0., prediction) + fit['b']
    global_mean = float(gt[mask].mean())
    squared = np.where(missing, (gt-global_mean)**2, (aligned-gt)**2)
    relative = np.abs(aligned-gt) / np.where(mask, gt, 1.)
    out = {}
    for name, region in {'full': np.ones(mask.shape, bool), **(regions or {})}.items():
        valid = mask & np.asarray(region, bool)
        present = valid & ~missing
        n, n_pred = int(valid.sum()), int(present.sum())
        value = float(np.sqrt(squared[valid].mean())) if n else None
        if name == 'full':
            value = fit['value']
        out[name] = dict(drmse=value, absrel=float(relative[present].mean()) if n_pred else None,
                         n_valid=n, n_pred=n_pred, n_missing=int((valid & missing).sum()))
    return dict(fit=fit, regions=out)


def aggregate(frames, positions):
    selected = [frames[i] for i in positions if frames[i] is not None]
    keys = sorted({key for frame in selected for key in frame['regions']})
    out = {}
    for key in keys:
        items = [frame['regions'][key] for frame in selected]
        entry = {field: sum(item[field] for item in items) for field in ('n_valid', 'n_pred', 'n_missing')}
        for metric in ('drmse', 'absrel'):
            values = [item[metric] for item in items if item[metric] is not None]
            entry[metric] = sum(values)/len(values) if values else None
            entry['n_frames_'+metric] = len(values)
        out[key] = entry
    return out


def upsample_index(src: int, dst: int) -> np.ndarray:
    return np.minimum(np.floor(np.arange(dst) * (src / dst)).astype(np.int64), src - 1)


def upsample_nearest(quarter: np.ndarray, width=GRID[0], height=GRID[1]) -> np.ndarray:
    iy, ix = upsample_index(quarter.shape[-2], height), upsample_index(quarter.shape[-1], width)
    return quarter[..., iy[:, None], ix[None, :]]


def native_cells_in_v(V, native_shape) -> int:
    h, w = native_shape
    iy, ix = upsample_index(h, V.shape[-2]), upsample_index(w, V.shape[-1])
    return int(len(np.unique((iy[:, None] * w + ix[None, :])[V])))


def frame_reasons(offset_us, cells) -> list:
    reasons = []
    if abs(offset_us) / 1e3 > MAX_TIME_OFFSET_MS:
        reasons.append(f'time_offset_ms={offset_us / 1e3:.2f}')
    if cells < MIN_NATIVE_CELLS:
        reasons.append(f'native_cells_in_V={cells}')
    return reasons


class DepthLabels:
    def __init__(self, root, sky_root, sources):
        self.root, self.sky_root = Path(root), Path(sky_root)
        self.sources = tuple(sources)
        self._source_of = {}

    def source_of(self, scene_id):
        if scene_id not in self._source_of:
            found = [s for s in self.sources if (self.root / s / scene_id / DEPTH_FILE).is_file()]
            if len(found) > 1:
                raise ValueError(f'scene {scene_id} labelled under several sources {found}')
            self._source_of[scene_id] = found[0] if found else None
        return self._source_of[scene_id]

    def path(self, scene_id):
        return self.root / self.source_of(scene_id) / scene_id / DEPTH_FILE

    def sky_path(self, scene_id):
        return self.sky_root / self.source_of(scene_id) / scene_id / SKY_FILE

    def has_scene(self, scene_id):
        source = self.source_of(scene_id)
        return source is not None and (self.sky_root / source / scene_id / SKY_FILE).is_file()

    @staticmethod
    def _rows(f, indices):
        stored = f['frame_indices'][:]
        lookup = {int(k): i for i, k in enumerate(stored)}
        return [lookup[int(i)] for i in indices]

    def read(self, scene_id, indices) -> dict:
        import h5py
        indices = [int(i) for i in indices]
        with h5py.File(self.path(scene_id), 'r') as f:
            rows = self._rows(f, indices)
            native = np.stack([f['depth'][r] for r in rows]).astype(np.float32)
            offset = np.asarray([f['scan_time_offset_us'][r] for r in rows], np.float64)
        with h5py.File(self.sky_path(scene_id), 'r') as f:
            rows = self._rows(f, indices)
            sky = np.stack([f['sky'][r] for r in rows]) >= SKY_THRESHOLD
        depth = upsample_nearest(native, GRID[0], GRID[1])
        valid = np.isfinite(depth) & (depth > 0)
        V = np.stack([eval_mask(depth[k], valid[k], sky[k]) for k in range(len(indices))])
        return {'native': native, 'depth_z_m': depth, 'valid': valid, 'eval_valid': V, 'sky': sky,
                'scan_time_offset_us': offset}
