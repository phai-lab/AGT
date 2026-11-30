from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FRAMES = 20
CONTEXT = [0, 5, 10, 15]
GRID_HW = (294, 518)
DEPTH_SEMANTICS = 'normalized_expected_camera_z'


def png_name(k: int) -> str:
    return f'frame_{k:02d}.png'


def check_positions(positions) -> list:
    positions = list(range(FRAMES)) if positions is None else [int(k) for k in positions]
    if not positions or positions != sorted(set(positions)) or positions[0] < 0 or positions[-1] >= FRAMES:
        raise ValueError(f'Bad positions {positions}: need ascending unique values in 0..{FRAMES - 1}')
    return positions


def select_scored(output, n_samples, scored_positions):
    rgb = output['rgb']
    positions = [int(p) for p in output.get('positions', range(n_samples))]
    if len(positions) != len(rgb) or len(set(positions)) != len(positions):
        raise ValueError(f'{len(rgb)} renders for positions {positions}')
    missing = [p for p in scored_positions if p not in positions]
    if missing:
        raise ValueError(f'Prediction lacks scored protocol samples {missing}')
    return rgb[[positions.index(p) for p in scored_positions]]


def checked_map(kind, array, positions):
    if array.shape != (len(positions), *GRID_HW):
        raise ValueError('auxiliary map grid mismatch')
    if kind == 'online_v':
        if not np.isin(array, (0, 1)).all():
            raise ValueError('online_v must be binary')
        return array.astype(bool)
    if kind == 'opacity':
        if array.dtype == np.uint8:
            return array.astype(np.float32)/255
        if array.dtype.kind != 'f' or not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
            raise ValueError('opacity must be finite [0,1] or uint8')
    return array


class MethodDirectory:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'meta.json').read_text())
        self.positions = check_positions(self.meta.get('positions'))
        path = self.root / 'depth_meta.json'
        self.depth = json.loads(path.read_text()) if path.is_file() else None
        if self.depth is not None and self.depth.get('semantics') != DEPTH_SEMANTICS:
            raise ValueError(f'{path}: depth semantics must be {DEPTH_SEMANTICS!r}')
        self.has_input_depth = any(self.root.glob('*/input_depth.json'))

    def predict(self, clip: dict) -> dict:
        entry = self.meta['files'].get(clip['clip_id'])
        if entry is None:
            raise ValueError(f'{self.root}: no renders for {clip["clip_id"]}')
        directory = self.root / clip['clip_id']
        if entry['format'] == 'npz':
            with np.load(directory / 'frames.npz', allow_pickle=False) as f:
                rgb = f['rgb']
        else:
            from PIL import Image
            rgb = np.stack([np.asarray(Image.open(directory / png_name(k)).convert('RGB')) for k in self.positions])
        if rgb.shape[0] != len(self.positions) or tuple(rgb.shape[2:0:-1]) != tuple(self.meta['native_resolution']):
            raise ValueError(f'{directory}: renders {rgb.shape} != {len(self.positions)} x {self.meta["native_resolution"]}')
        if rgb.dtype == np.float16:
            rgb = rgb.astype(np.float32)
        return {'rgb': rgb, 'positions': self.positions}

    def predict_depth(self, clip: dict) -> dict | None:
        if clip['clip_id'] not in self.depth['files']:
            return None
        path = self.root / clip['clip_id'] / 'depth.npz'
        with np.load(path, allow_pickle=False) as f:
            depth, alpha = f['depth'], f['alpha']
        positions = check_positions(self.depth['positions'])
        if depth.shape[0] != len(positions) or tuple(depth.shape[2:0:-1]) != tuple(self.depth['native_resolution']):
            raise ValueError(f'{path}: depth {depth.shape} != {len(positions)} x {self.depth["native_resolution"]}')
        return {'depth': depth, 'alpha': alpha, 'positions': positions}

    def input_depth(self, clip_id: str):
        root = self.root / clip_id
        if not (root / 'input_depth.json').is_file():
            return None
        with np.load(root / 'input_depth.npz', allow_pickle=False) as z:
            depth = z['depth']
        if depth.dtype != np.float16 or depth.ndim != 3 or depth.shape[0] != 4:
            raise ValueError(f'{root}: input depth must be float16 [4,H,W]')
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError(f'{root}: input depth must be finite and positive')
        return depth

    def aux(self, clip, *, pass_number=1):
        path = self.root / clip['clip_id'] / 'ab_maps.npz'
        if not path.is_file():
            return [], dict(status='N/A', reason='method supplied no auxiliary maps')
        with np.load(path, allow_pickle=False) as handle:
            positions = handle['positions'].tolist(); contexts = handle['context_positions'].tolist()
            if positions != list(range(16)) or contexts != CONTEXT:
                raise ValueError('auxiliary maps protocol positions mismatch')
            maps = [dict(kind=kind, **{'pass': pass_number}, positions=ps, array=checked_map(kind, handle[kind], ps))
                    for kind, ps in [('opacity', positions), ('online_v', contexts)]]
        return maps, dict(status='ok', positions=positions, context_positions=contexts)
