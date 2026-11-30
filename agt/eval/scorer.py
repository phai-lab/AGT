from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agt.data.protocol import ClipProtocol
from agt.data.reader import open_reader
from agt.data.store import LabelsUnavailable
from .depth import DepthLabels, aggregate, frame_metrics, frame_reasons, native_cells_in_v
from .hole import HoleScorer
from .labels import CONTEXT, MaskProvider, VisibilityProvider, source_of
from .method_dir import MethodDirectory, select_scored
from .output_grid import depth_to_scoring_grid, to_scoring_grid
from .regional import RegionScorer
from .regions import partition
from .rgb import RGBScorer
from .summary import export, write_json

ALL_TABLES = ('A1', 'A2', 'B', 'depth_render', 'depth_input')
DEFAULTS = dict(protocol='partial', map_version='v2', source='waymo', scoring_mask='ground_truth',
                visibility='gt_visibility_v2', tables=list(ALL_TABLES), hole_metrics=['lpips', 'dists', 'kid'],
                void_width=3, min_pixels=49, depth_alpha_eps=1e-3, device='cuda', clips=None)


def score_depth(labels, clip, output, regions, frame_sets, *, eps, positions=None, declared=False):
    positions = list(range(16)) if positions is None else list(positions)
    depth_keys = ('full',)+tuple(name for name in regions.masks if name in ('scene', 'observed', 'U', 'void') or name.startswith('diagnostic_'))
    empty = {name: {metric: None for metric in ('drmse', 'absrel')} for name in depth_keys}
    if labels is None or not labels.has_scene(clip['scene_id']):
        return dict(status='no_gt_labels', sets={fs: empty for fs in frame_sets}, frames=[])
    if output is None and not declared:
        return dict(status='no_depth_product', sets={fs: empty for fs in frame_sets}, frames=[])
    data = labels.read(clip['scene_id'], [clip['frame_indices'][p] for p in positions])
    native_shape = data['native'].shape[1:]
    if output is None:
        pred, alpha, output_positions = None, None, []
    else:
        from agt.data.grid import ScoringGrid
        pred, alpha = depth_to_scoring_grid(output['depth'], output.get('alpha'), ScoringGrid())
        output_positions = output['positions']
    frames = []
    for i, p in enumerate(positions):
        mask = data['eval_valid'][i]
        reasons = frame_reasons(data['scan_time_offset_us'][i], native_cells_in_v(mask, native_shape))
        if reasons or not mask.any():
            frames.append(None)
            continue
        j = output_positions.index(p) if p in output_positions else None
        frame = frame_metrics(None if j is None else pred[j], data['depth_z_m'][i], mask,
                              alpha=None if j is None or alpha is None else alpha[j], eps=eps,
                              regions={key: regions.masks[key][p] for key in depth_keys if key != 'full'})
        frame['position'] = p
        frames.append(frame)
    return dict(status='ok', frames=frames,
                sets={fs: aggregate(frames, [positions.index(p) for p in ps if p in positions])
                      for fs, ps in frame_sets.items()})


def flatten_depth(result, fs):
    return {region+'_'+metric: values.get(metric)
            for region, values in result['sets'].get(fs, {}).items() for metric in ('drmse', 'absrel')}


def unavailable_rows(meta, frame_sets, *, tables):
    depth = {region+'_'+metric: None for region in ('full', 'scene', 'observed', 'U', 'void')
             for metric in ('drmse', 'absrel')}
    for fs in frame_sets:
        for table, values in [('A2', {r+'_'+m: None for r in ('scene', 'observed', 'S', 'E', 'void')
                                      for m in ('psnr', 'ssim', 'lpips')}),
                              ('B', {m: None for m in ('psnr', 'ssim', 'lpips', 'dists', 'seam_gradient')}),
                              ('depth_render', depth)]:
            if table in tables:
                yield {**meta, 'table': table, 'frame_set': fs, 'values': values, 'status': 'visibility_unavailable'}
        if fs == 'recon' and 'depth_input' in tables:
            yield {**meta, 'table': 'depth_input', 'frame_set': fs,
                   'values': {'pass1_'+k: None for k in depth}, 'status': 'visibility_unavailable'}


def load_diagnostics(data_root, reader, clip):
    from agt.data.labels import CleanSkyStore, MotionStore
    src = reader.source(clip['sample_id'])
    frames = clip['frame_indices']; source = source_of(clip)
    alpha = src.template().layers['effective_alpha']
    arrays = {'alpha': np.broadcast_to(alpha, (len(frames), *alpha.shape))}
    for kind, version, store_class, field in [('sky', 'sky_v1', CleanSkyStore, 'sky'),
                                              ('motion', 'motion_v2', MotionStore, 'motion_mask')]:
        root = Path(data_root)/'labels'/version/source
        if not (root/'label_manifest.json').is_file():
            continue
        store = store_class(root)
        try:
            values = store.read(clip['scene_id'], frames, src.record.frame_count, src.timestamps_start_us[frames])[field]
        except LabelsUnavailable:
            continue
        arrays[kind] = values >= 128 if kind == 'sky' else values.astype(bool)
    return arrays


def score(config: dict) -> dict:
    cfg = {**DEFAULTS, **config}
    tables = frozenset(cfg['tables'])
    if not tables or not tables <= set(ALL_TABLES):
        raise ValueError('tables must be a nonempty subset of ' + ', '.join(ALL_TABLES))
    data_root, source, device = Path(cfg['data_root']), cfg['source'], cfg['device']
    protocol = ClipProtocol.load(cfg['protocol'])
    positions = sorted(set(protocol.frame_set_positions('interp')+protocol.frame_set_positions('recon')))
    frame_sets = {fs: protocol.frame_set_positions(fs) for fs in ('interp', 'recon')}
    local_sets = {fs: [positions.index(p) for p in ps] for fs, ps in frame_sets.items()}
    scorer = RegionScorer(device, min_pixels=cfg['min_pixels'])
    rgb = RGBScorer(device)
    hole_metrics = set(cfg['hole_metrics'])
    hole = HoleScorer(scorer, dists='dists' in hole_metrics, kid='kid' in hole_metrics,
                      fid='fid' in hole_metrics) if 'B' in tables else None
    eps = cfg['depth_alpha_eps']

    inputs = Path(cfg['export'])
    manifest = json.loads((inputs/'manifest.json').read_text())
    split = cfg.get('split') or manifest['scoring_subset']['split']
    reader = open_reader(data_root, split, protocol, map_version=cfg['map_version'], sources=[source], time_of_day='both')
    canonical = {c['clip_id']: c for c in reader.clips()}
    mask_provider = MaskProvider(data_root, cfg['scoring_mask'])
    visibility = VisibilityProvider(data_root, cfg['visibility'])
    labels = None
    if (data_root/'labels/lidar_dggt_single_v2').is_dir():
        labels = DepthLabels(data_root/'labels/lidar_dggt_single_v2', data_root/'labels/sky_v1', [source])
    method = MethodDirectory(cfg['method'])

    per_clip, evidence, collection_members = [], [], {}
    for cid in cfg['clips'] or manifest['clips']:
        if cid not in manifest['clips'] or cid not in canonical:
            raise ValueError(f'clip {cid} is outside the export / the protocol clips of the data root')
        clip = json.loads((inputs/cid/'clip.json').read_text()); selected = canonical[cid]
        for key in ('frame_indices', 'roles', 'scene_id'):
            if clip[key] != selected[key]:
                raise ValueError(f'{cid}: export vs data-root clip {key} mismatch (export built from other data?)')
        if source_of(clip) != source:
            raise ValueError('clip/export source mismatch')
        data = reader.load(selected, rgb=('clean',))
        masks, mask_id = mask_provider.load(clip)
        try:
            visible, v_id = visibility.load(clip)
        except LabelsUnavailable:
            visible, v_id = None, visibility.unavailable(clip)
        diagnostics = load_diagnostics(data_root, reader, clip) if visible is not None else {}
        if visible is not None and labels and labels.has_scene(clip['scene_id']):
            label_data = labels.read(clip['scene_id'], clip['frame_indices'])
            diagnostics.update(sky=label_data['sky'], depth_valid=label_data['eval_valid'])
        regions = None if visible is None else partition(masks[:16], visible[:16], width=cfg['void_width'],
            **{k: np.broadcast_to(v, masks.shape)[:16] for k, v in diagnostics.items()})
        output = method.predict(selected)
        prediction = to_scoring_grid(select_scored(output, len(clip['frame_indices']), positions), reader.grid)
        gt = data['rgb_clean'][positions]
        a1 = rgb.score(prediction, gt, local_sets) if 'A1' in tables else None
        meta = dict(source_id=source, scene_id=clip['scene_id'], clip_id=cid, group=clip['group'])
        if visible is None:
            for fs in frame_sets:
                if 'A1' in tables:
                    per_clip.append({**meta, 'table': 'A1', 'frame_set': fs, 'values': {
                        m.replace('rgb_', ''): a1[m][fs]['value'] for m in ('rgb_psnr', 'rgb_ssim', 'rgb_lpips')}})
                if 'B' in tables:
                    for group in ('all', clip['group']):
                        collection_members.setdefault(('B', fs, group), [])
            per_clip.extend(unavailable_rows(meta, frame_sets, tables=tables))
            evidence.append({**meta, 'A1': a1, 'regions': {'status': 'visibility_unavailable'}, 'visibility': v_id})
            continue
        a2 = scorer.score(prediction, gt, regions, local_sets) if tables & {'A2', 'B'} else {}
        aux, aux_status = method.aux(clip) if 'B' in tables else ([], {'status': 'N/A'})
        b = hole.score(prediction, gt, regions, local_sets, key=cid, score_mask=masks[:16], visible=visible[:16],
                       aux=aux) if 'B' in tables else None
        depth_declared = 'depth_render' in tables and method.depth is not None
        depth_output = method.predict_depth(clip) if depth_declared else None
        depth = score_depth(labels, clip, depth_output, regions, local_sets, eps=eps,
                            declared=depth_declared) if 'depth_render' in tables else None
        input_depth = None
        if 'depth_input' in tables:
            arrays = method.input_depth(cid)
            input_output = None if arrays is None else dict(depth=arrays, positions=list(CONTEXT))
            input_depth = score_depth(labels, clip, input_output, regions, {'recon': list(CONTEXT)}, eps=eps,
                                      positions=CONTEXT, declared=method.has_input_depth)
        for fs in frame_sets:
            if 'A1' in tables:
                full = {metric.replace('rgb_', ''): a1[metric][fs]['value'] for metric in ('rgb_psnr', 'rgb_ssim', 'rgb_lpips')}
                per_clip.append({**meta, 'table': 'A1', 'frame_set': fs, 'values': full})
            if 'A2' in tables:
                values = {region+'_'+metric: entry['sets'][fs].get(metric)
                          for region, entry in a2.items() if region != 'decomposition' and region != 'U'
                          for metric in ('psnr', 'ssim', 'lpips')}
                per_clip.append({**meta, 'table': 'A2', 'frame_set': fs, 'values': values,
                                 'decomposition': a2['decomposition'][fs]})
            if 'B' in tables:
                holes = {k: b[fs].get(k) for k in ('lpips', 'dists', 'seam_gradient')}
                holes.update({metric: a2['U']['sets'][fs].get(metric) for metric in ('psnr', 'ssim')})
                for pass_number in (1, 2):
                    for statistic in ('mean', 'median', 'p10', 'p90'):
                        holes[f'pass{pass_number}_opacity_{statistic}'] = b[fs]['opacity'].get(f'pass{pass_number}_opacity', {}).get(statistic) if b[fs]['opacity'].get(f'pass{pass_number}_opacity') else None
                    for kind in ('opacity', 'online_v'):
                        for stat in ('precision', 'recall'):
                            holes[f'pass{pass_number}_{kind}_{stat}'] = b[fs]['coverage'].get(f'pass{pass_number}_{kind}', {}).get(stat)
                per_clip.append({**meta, 'table': 'B', 'frame_set': fs, 'values': holes, 'status': b[fs]['status'],
                                 'auxiliary': aux_status})
                for group in ('all', clip['group']):
                    collection_members.setdefault(('B', fs, group), []).append((cid, fs))
            if 'depth_render' in tables:
                per_clip.append({**meta, 'table': 'depth_render', 'frame_set': fs,
                                 'values': flatten_depth(depth, fs), 'status': depth['status']})
            if fs == 'recon' and 'depth_input' in tables:
                per_clip.append({**meta, 'table': 'depth_input', 'frame_set': fs,
                                 'values': {'pass1_'+k: v for k, v in flatten_depth(input_depth, fs).items()},
                                 'status': input_depth['status']})
        evidence.append({**meta, 'A1': a1, 'regions': a2, 'B': b, 'depth_render': depth, 'depth_input': input_depth,
                         'mask': mask_id, 'visibility': v_id})
        print(json.dumps(dict(scored_clip=cid)), flush=True)
    reader.close()
    collections = {}
    if hole is not None:
        collections = {key: {'kid': hole.collection_kid(members)} for key, members in collection_members.items()}
        if 'fid' in hole_metrics:
            for key, members in collection_members.items():
                collections[key]['fid'] = hole.collection_fid(members)
    out = Path(cfg['out'])
    write_json(out/'evidence.json', evidence)
    write_json(out/'config.json', {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()})
    return export(per_clip, collections, out)
