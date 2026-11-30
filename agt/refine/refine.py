from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..completion.handoff import load_handoff, write_handoff
from ..completion.reliability import load_repair_mask
from .losses import frame_loss, make_lpips
from .scene import SOURCE, FrameScene, frozen_check, logit, zero_step

CONFIG = Path(__file__).resolve().parents[2] / 'configs' / 'refinement.json'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n')
    tmp.replace(path)


def band_weights(mask, band, w_min):
    from scipy.ndimage import distance_transform_edt
    mask = np.asarray(mask, bool)
    d = distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, np.inf)
    w = np.where(mask, 1., np.where(d < band, 1 - (1 - w_min) * d / band, w_min))
    return w, d


def weight_groups(w, mask, d, band, w_min, n_groups):
    mask = np.asarray(mask, bool)
    k = 1 + np.floor((w - w_min) / (1 - w_min) * (n_groups - 2)).astype(np.int64)
    g = np.clip(k, 1, n_groups - 2)
    g = np.where(d >= band, 0, g)
    return np.where(mask, n_groups - 1, g)


def group_lr(w, groups, n_groups):
    w, groups = np.asarray(w).ravel(), np.asarray(groups).ravel()
    return [float(w[groups == k].mean()) if (groups == k).any() else None for k in range(n_groups)]


def optimize(scene, targets, masks, supervised, cfg, lpips_fn, theta_init, color_init, groups, lr_mult):
    import torch
    g = torch.as_tensor(np.asarray(groups).ravel(), device=scene.device)
    sels = [(k, torch.nonzero(g == k).squeeze(1)) for k in range(len(lr_mult)) if lr_mult[k] is not None]
    perm = torch.cat([s for _, s in sels]); inv = torch.argsort(perm)
    thetas = [theta_init[s].clone().requires_grad_(True) for _, s in sels]
    cols = [color_init[s].clone().requires_grad_(True) for _, s in sels]
    pg = []
    for (k, _), th, co in zip(sels, thetas, cols):
        pg += [dict(params=[th], lr=cfg['lr_opacity'] * lr_mult[k]), dict(params=[co], lr=cfg['lr_color'] * lr_mult[k])]
    opt = torch.optim.Adam(pg, eps=cfg['eps'])
    full = lambda xs: torch.cat(xs)[inv]
    sup = set(supervised)
    n = len(scene.calls)
    losses = []
    for step in range(cfg['steps']):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for j in range(n):
            out, _, _ = scene.render(j, full(cols), full(thetas))
            loss, _ = frame_loss(out, targets[j], masks[j], j in sup, lpips_fn, cfg['w_lpips'])
            (loss / n).backward()
            total += float(loss.detach()) / n
        opt.step()
        losses.append(total)
    with torch.no_grad():
        return full(cols).detach(), full(thetas).detach(), losses


def load_cfg(path):
    cfg = json.loads(Path(path).read_text())
    return dict(cfg['optimizer'], tau=cfg['tau'], **cfg['boundary_band'])


def run_clip(cid, a, cfg, lpips_fn, device):
    import torch
    work = Path(a.work)
    cap = torch.load(Path(a.capture) / f'{cid}.pt', map_location='cpu', weights_only=False)
    target0, hmask, _ = load_handoff(Path(a.handoff) / f'{cid}.npz', [SOURCE])
    target0, hmask = target0[0], hmask[0]
    repair = load_repair_mask(a.rel, cid, cfg['tau'])
    if not np.array_equal(repair[SOURCE], hmask):
        raise ValueError(f'{cid}: hand-off mask != repair mask of frame 0')
    scene = FrameScene(cap, device)
    context = scene.context
    w, d = band_weights(hmask, cfg['band_px'], cfg['w_min'])
    groups = weight_groups(w, hmask, d, cfg['band_px'], cfg['w_min'], cfg['n_groups'])
    lr_mult = group_lr(w, groups, cfg['n_groups'])
    is_u = scene.is_u
    captured_u = max(float(c['opacities'][scene.touched(j).cpu()][is_u[scene.param[j]].cpu()].max())
                     if is_u[scene.param[j]].any() else 0. for j, c in enumerate(cap['rgb_calls']))
    z = zero_step(scene, cap)
    diag = dict(clip_id=cid, n_open=scene.hw, n_U=int(is_u.sum()), n_by_group=[int((groups == k).sum()) for k in range(cfg['n_groups'])],
                lr_mult=lr_mult, repair_p0_pixels=int(hmask.sum()), tracking_fallback=cap['tracking_fallback'],
                captured_U_opacity_max=captured_u, zero_step=z)
    if z['rgb_max_abs'] != 0 or z['merged_colors_max_abs'] != 0 or z['merged_opacities_max_abs'] != 0 or captured_u != 0:
        write_json(work / 'diag' / f'{cid}.json', diag)
        raise RuntimeError(f'{cid}: zero-step check failed {z}, captured U opacity {captured_u}')
    targets = cap['rgb_final'].numpy().copy(); targets[SOURCE] = target0
    targets = torch.from_numpy(targets).to(device)
    masks = torch.from_numpy(repair).to(device)
    tgt = torch.from_numpy(target0).to(device).reshape(-1, 3)
    color_init = torch.where(is_u[:, None], tgt, scene.head_colors())
    theta_init = torch.where(is_u, torch.full_like(scene.theta0, logit(cfg['opacity_init'])), scene.theta0)
    start = time.perf_counter()
    colors, theta, losses = optimize(scene, targets, masks, [SOURCE], cfg, lpips_fn, theta_init, color_init, groups, lr_mult)
    seconds = time.perf_counter() - start
    fz = frozen_check(scene, cap['rgb_calls'], colors, theta)
    if not fz['ok']:
        raise RuntimeError(f'{cid}: frozen check failed {fz}')
    with torch.no_grad():
        views = [scene.render(j, colors, theta)[0].clamp(0, 1).float().cpu().numpy() for j in context]
    write_handoff(work / 'views' / f'{cid}.npz', np.stack(views), repair[list(context)], context,
                  dict(clip_id=cid, content='renders of the input frames after scene optimization', tau=cfg['tau']))
    (work / 'params').mkdir(parents=True, exist_ok=True)
    torch.save(dict(colors=colors.cpu(), theta=theta.cpu(), den=scene.den.cpu(), is_u=is_u.cpu()), work / 'params' / f'{cid}.pt')
    diag.update(seconds=seconds, frozen=fz, loss_first=losses[0], loss_last=losses[-1])
    write_json(work / 'diag' / f'{cid}.json', diag)
    print(json.dumps(dict(clip=cid, seconds=round(seconds, 1), loss_first=losses[0], loss_last=losses[-1], n_U=diag['n_U'])), flush=True)


def transplant_render(cap, pr, device, positions):
    import torch
    scene = FrameScene(cap, device, den=pr['den'])
    if not torch.equal(scene.is_u.cpu(), pr['is_u']):
        raise ValueError('U set (gate V of frame 0) differs between the refined capture and this capture')
    colors, theta = pr['colors'].to(device), pr['theta'].to(device)
    with torch.no_grad():
        frames = [scene.render(j, colors, theta)[0].clamp(0, 1).float().cpu().numpy() for j in positions]
    return np.stack(frames), scene, colors, theta


def final_clip(cid, a, device):
    import torch
    from ..recon.outputs import write_clip
    work = Path(a.work)
    pr = torch.load(work / 'params' / f'{cid}.pt', map_location='cpu', weights_only=False)
    cap = torch.load(Path(a.capture) / f'{cid}.pt', map_location='cpu', weights_only=False)
    positions = list(cap['positions'])
    frames, scene, colors, theta = transplant_render(cap, pr, device, positions)
    fz = frozen_check(scene, cap['rgb_calls'], colors, theta)
    if not fz['ok']:
        raise RuntimeError(f'{cid}: frozen check (final) failed {fz}')
    line = dict(final=cid, tracking_fallback=cap['tracking_fallback'])
    if a.check_capture:
        cap0 = torch.load(Path(a.check_capture) / f'{cid}.pt', map_location='cpu', weights_only=False)
        views, _, _, _ = transplant_render(cap0, pr, device, cap0['context_positions'])
        with np.load(work / 'views' / f'{cid}.npz', allow_pickle=False) as h:
            ref = h['rgb']
        line['transplant_bitwise'] = bool(views.tobytes() == ref.astype(np.float32).tobytes())
        if not line['transplant_bitwise']:
            raise RuntimeError(f'{cid}: transplant check failed, max abs {float(np.abs(views - ref).max())}')
    write_clip(a.out, cid, frames, positions=positions)
    print(json.dumps(line), flush=True)
    return positions


def _clips(a):
    return a.clips or sorted(p.stem for p in Path(a.capture).glob('*.pt') if not p.name.startswith('.'))


def main(argv=None):
    p = argparse.ArgumentParser(prog='agt.refine.refine')
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('run', help='scene optimization on the first capture; writes the input-frame renders')
    s.add_argument('--capture', required=True, help='capture of the first pass')
    s.add_argument('--handoff', required=True, help='output of the generative completion (agt.completion.flux_fill)')
    s.add_argument('--rel', required=True, help='reliability maps')
    s.add_argument('--work', required=True, help='refinement directory (views/, params/, diag/)')
    s.add_argument('--config', default=str(CONFIG))
    s.add_argument('--clips', nargs='+')
    s = sub.add_parser('final', help='apply the optimized Gaussians to the second capture and render')
    s.add_argument('--capture', required=True, help='capture with --repaired <work>/views')
    s.add_argument('--work', required=True)
    s.add_argument('--out', required=True, help='final render directory')
    s.add_argument('--check-capture', default=None, help='first capture: the transplant must reproduce the views')
    s.add_argument('--clips', nargs='+')
    a = p.parse_args(argv)
    if a.cmd == 'run':
        cfg = load_cfg(a.config)
        device = 'cuda'
        lpips_fn = make_lpips(device)
        for cid in _clips(a):
            run_clip(cid, a, cfg, lpips_fn, device)
    else:
        from ..recon.outputs import write_meta
        positions = None
        for cid in _clips(a):
            positions = final_clip(cid, a, 'cuda')
        done = sorted(d.name for d in Path(a.out).iterdir() if (d / 'frames.npz').is_file())
        write_meta(a.out, done, positions, {'method': 'agt'})


if __name__ == '__main__':
    main()
