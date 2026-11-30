from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from .rgb import mean, number, scalar

SPLITS = ('all', 'day', 'night')
FRAME_SET_NAMES = {'interp': 'nvs12', 'recon': 'recons4'}
COLLECTION_METRICS = ('kid', 'fid')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def valid_value(value):
    if value is None:
        return False
    value = number(value)
    return isinstance(value, (int, float, np.floating)) and not math.isnan(value) and value != -float('inf')


def aggregate_rows(rows, key):
    values = [row['values'].get(key) for row in rows if valid_value(row['values'].get(key))]
    return dict(value=scalar(mean(values)) if values else None, n_valid=len(values), n_total=len(rows))


def build_columns():
    cols = []

    def add(new, tab, fs, old):
        cols.append((new, tab, fs, old))
    for fs in ('interp', 'recon'):
        pre = 'interp_' if fs == 'interp' else 'recon_'
        for m in ('psnr', 'ssim', 'lpips'):
            add(pre + m, 'A1', fs, m)
    for fs in ('interp', 'recon'):
        pre = 's_' if fs == 'interp' else 's_recon_'
        for m in ('psnr', 'ssim', 'lpips'):
            add(pre + m, 'A2', fs, 'S_' + m)
    for fs in ('interp', 'recon'):
        pre = 'u_' if fs == 'interp' else 'u_recon_'
        for m in ('psnr', 'ssim', 'lpips'):
            add(pre + m, 'B', fs, m)
    for fs in ('interp', 'recon'):
        pre = 'depth_render_' if fs == 'interp' else 'depth_render_recon_'
        add(pre + 'drmse', 'depth_render', fs, 'full_drmse')
        add(pre + 'absrel', 'depth_render', fs, 'full_absrel')
    add('depth_input_drmse', 'depth_input', 'recon', 'pass1_full_drmse')
    add('depth_input_absrel', 'depth_input', 'recon', 'pass1_full_absrel')
    for fs in ('interp', 'recon'):
        f = FRAME_SET_NAMES[fs]
        for m in ('psnr', 'ssim', 'lpips'):
            add(f'e_{f}_{m}', 'A2', fs, 'E_' + m)
        for reg in ('semi', 'sky', 'depth_invalid', 'observed', 'scene', 'void'):
            old = 'diagnostic_' + reg if reg in ('semi', 'sky', 'depth_invalid') else reg
            for m in ('psnr', 'ssim', 'lpips'):
                add(f'a2_{f}_{reg}_{m}', 'A2', fs, f'{old}_{m}')
        for m in ('dists', 'kid', 'seam_gradient'):
            add(f'u_{f}_{m}' if m != 'seam_gradient' else f'u_{f}_seam', 'B', fs, m)
        add(f'u_{f}_fid', 'B', fs, 'fid')
        for p in ('pass1', 'pass2'):
            for s in ('mean', 'median', 'p10', 'p90', 'precision', 'recall'):
                add(f'b_{f}_{p}_opacity_{s}', 'B', fs, f'{p}_opacity_{s}')
            for s in ('precision', 'recall'):
                add(f'b_{f}_{p}_onlinev_{s}', 'B', fs, f'{p}_online_v_{s}')
        for reg in ('U', 'semi', 'sky', 'depth_invalid', 'observed', 'scene', 'void'):
            old = 'diagnostic_' + reg if reg in ('semi', 'sky', 'depth_invalid') else reg
            for m in ('drmse', 'absrel'):
                add(f'depth_render_{f}_{reg}_{m}', 'depth_render', fs, f'{old}_{m}')
    for reg in ('U', 'semi', 'sky', 'depth_invalid', 'observed', 'scene', 'void'):
        old = 'diagnostic_' + reg if reg in ('semi', 'sky', 'depth_invalid') else reg
        for m in ('drmse', 'absrel'):
            add(f'depth_input_{reg}_{m}', 'depth_input', 'recon', f'pass1_{old}_{m}')
    return cols


COLUMNS = build_columns()


def table_statistics(per_clip, collections):
    tables = {}
    for key in sorted({(r['table'], r['frame_set']) for r in per_clip}):
        rows = [r for r in per_clip if (r['table'], r['frame_set']) == key]
        keys = sorted({k for r in rows for k in r['values']} | {k for (t, f, _), v in collections.items()
                                                               if (t, f) == key for k in v})
        split, counts, coll = {}, {}, {}
        for group in SPLITS:
            group_rows = [r for r in rows if group == 'all' or r['group'] == group]
            split[group], counts[group] = {}, {}
            for k in keys:
                stat = aggregate_rows(group_rows, k)
                split[group][k], counts[group][k] = stat['value'], stat['n_valid']
            split[group]['n'] = len(group_rows)
            coll[group] = collections.get((*key, group), {})
            for k, value in coll[group].items():
                split[group][k] = value['value']
                counts[group][k] = None
        tables[key] = dict(split=split, valid_clip_counts=counts, collection_statistics=coll)
    return tables


def summary(tables):
    out = {s: {} for s in SPLITS}
    counts = {s: {} for s in SPLITS}
    for new, tab, fs, old in COLUMNS:
        src = tables.get((tab, fs))
        if src is None:
            continue
        for s in SPLITS:
            out[s][new] = src['split'][s].get(old)
            counts[s][new] = src['valid_clip_counts'][s].get(old)
    first = tables.get(('A1', 'interp')) or next(iter(tables.values()))
    for s in SPLITS:
        out[s]['n'] = first['split'][s]['n']
    return dict(split=out, valid_clip_counts=counts)


def export(per_clip, collections, destination):
    destination = Path(destination)
    tables = table_statistics(per_clip, collections)
    write_json(destination / 'per_clip.json', per_clip)
    write_json(destination / 'tables.json', {f'{t}/{f}': v for (t, f), v in tables.items()})
    result = summary(tables)
    write_json(destination / 'summary.json', result)
    return result
