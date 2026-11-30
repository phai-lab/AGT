from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXPORT_CONTEXT = [0, 5, 10, 15]
MAX_SOURCES = 8
LEDGER = {'S': 0, 'G': 1, 'R': 2}
CONFIG = Path(__file__).resolve().parents[2] / 'configs' / 'completion.json'


def source_chunks(sources):
    sources = list(sources)
    return [sources[i:i + MAX_SOURCES] for i in range(0, len(sources), MAX_SOURCES)]


def observation_count(depth, K, c2w, mask, context_positions, *, device='cpu'):
    import torch
    from ..model.visibility import visibility_camera
    depth = torch.as_tensor(np.asarray(depth), dtype=torch.float64, device=device)
    t, h, w = depth.shape
    mask_np = np.asarray(mask, bool)
    n = None
    for chunk in source_chunks(context_positions):
        res = visibility_camera(depth[None], torch.as_tensor(np.asarray(K), dtype=torch.float64, device=device)[None],
                                torch.as_tensor(np.asarray(c2w), dtype=torch.float64, device=device)[None],
                                torch.ones((1, t, h, w), dtype=torch.bool, device=device), list(chunk),
                                alpha=torch.as_tensor(mask_np, dtype=torch.float64, device=device)[None])
        b = res['bits'][0].cpu().numpy()
        c = np.unpackbits(b[..., None], axis=-1).sum(-1).astype(np.uint8)
        n = c if n is None else n + c
    for p in context_positions:
        n[p] += (~mask_np[p]).astype(np.uint8)
    valid = (torch.isfinite(depth) & (depth > 0)).cpu().numpy()
    return {'n': n, 'valid': valid}


def compose(n, alpha, sky, taus, mask):
    n, alpha, sky = np.asarray(n), np.asarray(alpha, np.float32), np.asarray(sky, bool)
    U = (n == 0) & ~(sky & ~np.broadcast_to(np.asarray(mask, bool), sky.shape))
    holes = np.stack([(alpha < tau) & ~sky for tau in taus])
    repair = U[None] | holes
    ledger = np.zeros(holes.shape, np.uint8)
    ledger[holes & ~U[None]] = LEDGER['R']
    ledger[np.broadcast_to(U, holes.shape)] = LEDGER['G']
    return {'U': U, 'holes': holes, 'repair_mask': repair, 'ledger': ledger}


def load_pass1(pass1, cid):
    d = Path(pass1) / cid
    with np.load(d / 'depth.npz') as f:
        depth, alpha = f['depth'].astype(np.float32), f['alpha'].astype(np.float32)
    with np.load(d / 'render_cameras.npz') as f:
        cams = {k: f[k] for k in f.files}
    with np.load(d / 'render_sky.npz') as f:
        sky = f['sky'].astype(bool)
    return dict(depth=depth, alpha=alpha, K=cams['K'], c2w=cams['c2w'], w2c=cams['w2c'], sky=sky,
                positions=cams['positions'].tolist(), context_positions=cams['context_positions'].tolist())


def build_clip(pass1, inputs, masks, cid, *, taus, device='cpu'):
    clip = json.loads((Path(inputs) / cid / 'clip.json').read_text())
    if clip['context_positions'] != EXPORT_CONTEXT:
        raise ValueError(f'{cid}: input frames {clip["context_positions"]} of the export')
    p1 = load_pass1(pass1, cid)
    occluder_mask = masks.load(clip)[0]
    mask = np.broadcast_to(np.asarray(occluder_mask, bool), p1['depth'].shape)
    context = p1['context_positions']
    obs = observation_count(p1['depth'], p1['K'], p1['c2w'], mask, context, device=device)
    maps = compose(obs['n'], p1['alpha'], p1['sky'], taus, occluder_mask)
    return dict(n=obs['n'], alpha=p1['alpha'], sky=p1['sky'], depth_valid=obs['valid'], U=maps['U'],
                holes=maps['holes'], repair_mask=maps['repair_mask'], ledger=maps['ledger'],
                taus=np.asarray(taus, np.float32), positions=np.asarray(p1['positions']),
                context_positions=np.asarray(context))


def write_clip(out, cid, arrays):
    d = Path(out) / cid
    d.mkdir(parents=True, exist_ok=True)
    temp = d / '.reliability.npz'
    np.savez_compressed(temp, **arrays)
    temp.replace(d / 'reliability.npz')


def load_repair_mask(rel, cid, tau):
    with np.load(Path(rel) / cid / 'reliability.npz', allow_pickle=False) as h:
        taus = [round(float(x), 6) for x in h['taus']]
        return h['repair_mask'][taus.index(round(float(tau), 6))].astype(bool)


def main(argv=None):
    from ..recon.reconstruct import open_masks
    p = argparse.ArgumentParser(prog='agt.completion.reliability')
    p.add_argument('--pass1', required=True, help='first-pass output directory (reconstruct with '
                                                 '--export-render-cameras --export-render-sky)')
    p.add_argument('--inputs', required=True, help='clip export of the first pass')
    p.add_argument('--out', required=True)
    p.add_argument('--config', default=str(CONFIG), help='completion config (tau)')
    p.add_argument('--masks', choices=('dataset', 'dir', 'images'), default='dataset', help='as in the first pass')
    p.add_argument('--data-root')
    p.add_argument('--mask-dir')
    p.add_argument('--mask-dilate', type=int, default=0)
    p.add_argument('--clips', nargs='+', help='clip ids (default: every clip of the export)')
    p.add_argument('--device', default='cuda')
    a = p.parse_args(argv)
    taus = (json.loads(Path(a.config).read_text())['tau'],)
    masks = open_masks(a)
    cids = a.clips or json.loads((Path(a.inputs) / 'manifest.json').read_text())['clips']
    for cid in cids:
        arrays = build_clip(a.pass1, a.inputs, masks, cid, taus=taus, device=a.device)
        write_clip(a.out, cid, arrays)
        print(json.dumps(dict(clip=cid, U=float(arrays['U'].mean()),
                              repair=[float(r.mean()) for r in arrays['repair_mask']])), flush=True)


if __name__ == '__main__':
    main()
