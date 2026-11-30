from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

SCHEMA = 'clip_inputs_v1'
CAMERA_AXES = 'x right, y down, z forward (OpenCV)'


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _write_json(path: Path, value) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')
    temp.replace(path)


def _reader(data_root, split, protocol_json, sources, time_of_day):
    from agt.data.protocol import ClipProtocol
    from agt.data.reader import open_reader
    return open_reader(data_root, split, ClipProtocol.from_dict(json.loads(protocol_json)), sources=sources,
                       time_of_day=time_of_day, thread_count=2)


def _export_sample(job):
    data_root, split, protocol_json, sources, time_of_day, sample_id, clip_ids, out = job
    from PIL import Image
    reader = _reader(data_root, split, protocol_json, sources, time_of_day)
    clips = {c['clip_id']: c for c in reader.clips_for(sample_id)}
    src = reader.source(sample_id)
    eval_set = reader.index.eval_set_id
    rows = {}
    for clip_id in clip_ids:
        clip = clips[clip_id]
        data = reader.load(clip, rgb=())
        frames = src.rgb('dirty', clip['frame_indices'])
        directory = Path(out) / clip_id
        directory.mkdir(parents=True, exist_ok=True)
        names = []
        for k, frame in enumerate(frames):
            name = f'frame_{k:02d}.png'
            Image.fromarray(frame).save(directory / name)
            names.append(name)
        record = {'schema': SCHEMA, 'clip_id': clip_id, 'sample_id': clip['sample_id'], 'scene_id': clip['scene_id'],
                  'sample_key': dict(clip['sample_key']), 'group': clip['group'], 'eval_set': eval_set,
                  'protocol_id': reader.protocol.protocol_id, 'window_start_s': clip['window_start_s'],
                  'window_start_frame': clip['window_start_frame'],
                  'frame_files': names, 'frame_kind': 'dirty', 'frame_size': [int(frames.shape[2]), int(frames.shape[1])],
                  'frame_indices': [int(i) for i in clip['frame_indices']], 'roles': list(clip['roles']),
                  'is_keyframe': [bool(x) for x in data['is_keyframe']],
                  'context_positions': [k for k, r in enumerate(clip['roles']) if r == 'context'],
                  'timestamps_us': data['timestamps_us'].tolist(),
                  'timestamps_start_us': data['timestamps_start_us'].tolist(),
                  't_norm': data['t_norm'].tolist(), 'c2w': data['c2w'].tolist(),
                  'pose': 'exposure midpoint, camera-to-world (column vectors), relative to the first context frame',
                  'camera_axes': CAMERA_AXES, 'pixel_centers': 'integer coordinates, origin top-left',
                  'camera_native': data['native_camera'], 'camera_grid': data['camera_params'],
                  'calibration_profile': data['metadata']['calibration_profile']}
        _write_json(directory / 'clip.json', record)
        rows[clip_id] = {'clip_json_sha256': sha256_file(directory / 'clip.json'),
                         'frames_sha256': [sha256_file(directory / n) for n in names]}
    reader.close()
    return rows


def default_out(data_root, eval_set: str, protocol, sources, time_of_day) -> Path:
    return Path(data_root) / 'exports' / eval_set / f"{'+'.join(sources)}__{time_of_day}" / protocol.short_id


def export_clip_inputs(data_root, split: str, protocol='partial', out=None, *, sources=('waymo',),
                       time_of_day: str = 'both', workers: int = 8, scene_ids=None) -> dict:
    from agt.data.protocol import ClipProtocol
    from agt.data.reader import open_reader
    protocol = protocol if isinstance(protocol, ClipProtocol) else ClipProtocol.load(protocol)
    sources = sorted(sources)
    reader = open_reader(data_root, split, protocol, sources=sources, time_of_day=time_of_day)
    clips = reader.clips()
    eval_set = reader.index.eval_set_id
    reader.close()
    if scene_ids:
        clips = [c for c in clips if c['scene_id'] in set(scene_ids)]
    out = Path(out) if out is not None else default_out(data_root, eval_set, protocol, sources, time_of_day)
    out.mkdir(parents=True, exist_ok=True)
    by_sample = {}
    for c in clips:
        by_sample.setdefault(c['sample_id'], []).append(c['clip_id'])
    jobs = [(str(data_root), split, protocol.canonical_json(), sources, time_of_day, s, ids, str(out))
            for s, ids in by_sample.items()]
    files = {}
    with ProcessPoolExecutor(workers) as pool:
        for rows in pool.map(_export_sample, jobs):
            files.update(rows)
    manifest = {'schema': SCHEMA, 'eval_set': eval_set, 'split': split, 'protocol_id': protocol.protocol_id,
                'protocol': protocol.to_dict(), 'clips': [c['clip_id'] for c in clips], 'files': files,
                'scoring_subset': {'eval_set': eval_set, 'split': split, 'sources': sources, 'time_of_day': time_of_day,
                                   'tag': f"{'+'.join(sources)}__{time_of_day}",
                                   'group_rule': 'day = day + dawn; night = every other time of day'},
                'created_utc': datetime.now(timezone.utc).isoformat()}
    manifest['files_sha256'] = json_hash(files)
    _write_json(out / 'manifest.json', manifest)
    return {'out': str(out), 'clips': len(clips), 'samples': len(jobs), 'files_sha256': manifest['files_sha256']}
