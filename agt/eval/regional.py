from __future__ import annotations

import math
import numpy as np

from .rgb import gt_float, scalar

MIN_PIXELS = 49


def weighted_mean(values, weight):
    import torch
    weight = weight.expand_as(values)
    total_weight = weight.sum()
    ones = torch.ones((), dtype=weight.dtype, device=weight.device)
    safe = torch.where(total_weight > 0, total_weight, ones)
    return (values * weight).sum() / safe


def pixel_errors(pred, gt):
    pred, gt = np.clip(np.asarray(pred, np.float32), 0, 1), np.clip(np.asarray(gt, np.float32), 0, 1)
    if pred.shape != gt.shape or pred.ndim not in (3, 4) or pred.shape[-1] != 3:
        raise ValueError('regional RGB expects matching HWC / NHWC three-channel arrays')
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError('nonfinite RGB')
    return np.mean(np.square((pred - gt).astype(np.float64)), axis=-1)


def psnr(mse):
    return scalar(float('inf') if mse == 0 else -10 * math.log10(mse))


def ssim_map(pred, gt):
    from skimage.metrics import structural_similarity
    _, values = structural_similarity(pred, gt, channel_axis=2, data_range=1., full=True,
                                      win_size=7, gaussian_weights=False, sigma=1.5, use_sample_covariance=True)
    return values.mean(axis=-1)


def aggregate_region(frames, positions, *, min_pixels=MIN_PIXELS):
    selected = [frames[i] for i in positions]
    pixels = sum(f['pixels'] for f in selected)
    sse = sum(f['sse'] for f in selected)
    out = dict(pixels=pixels, sse=sse, mse=sse / pixels if pixels else None,
               psnr=None, ssim=None, lpips=None,
               status='ok' if pixels >= min_pixels else 'empty' if not pixels else 'below_min_pixels')
    if pixels < min_pixels:
        return out
    out['psnr'] = psnr(sse / pixels)
    for metric in ('ssim', 'lpips'):
        valid = [f for f in selected if f.get(metric) is not None and f['pixels']]
        out[metric] = sum(f[metric] * f['pixels'] for f in valid) / sum(f['pixels'] for f in valid) if valid else None
    return out


def decomposition(errors, masks, positions):
    parts = {}
    E = masks['E'][positions]
    total_pixels, total_sse = int(E.sum()), float(errors[positions][E].sum(dtype=np.float64))
    for name in ('scene', 'observed', 'U'):
        chosen = masks[name][positions]
        pixels, sse = int(chosen.sum()), float(errors[positions][chosen].sum(dtype=np.float64))
        parts[name] = dict(pixels=pixels, sse=sse, area_fraction=pixels / total_pixels if total_pixels else None,
                           error_fraction=sse / total_sse if total_sse else None,
                           mse=sse / pixels if pixels else None)
    return dict(E_pixels=total_pixels, E_sse=total_sse,
                E_mse=total_sse / total_pixels if total_pixels else None, regions=parts)


class RegionScorer:
    def __init__(self, device='cpu', *, min_pixels=MIN_PIXELS):
        self.device, self.min_pixels = device, min_pixels
        self._spatial = {}

    def lpips(self, net='alex'):
        if net not in self._spatial:
            import lpips
            model = lpips.LPIPS(net=net, spatial=True, verbose=False).eval().to(self.device)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self._spatial[net] = model
        return self._spatial[net]

    def lpips_map(self, pred, gt, mask, *, blackout=True, net='alex'):
        import torch
        p = torch.from_numpy(np.ascontiguousarray(pred.transpose(2, 0, 1))).to(self.device)[None]
        g = torch.from_numpy(np.ascontiguousarray(gt.transpose(2, 0, 1))).to(self.device)[None]
        w = torch.as_tensor(mask.copy(), dtype=p.dtype, device=self.device)[None, None]
        if blackout:
            p, g = p * w, g * w
        with torch.inference_mode():
            distance = self.lpips(net)(p * 2 - 1, g * 2 - 1)
            return float(weighted_mean(distance, w).item())

    def score_region(self, pred, gt, mask, *, perceptual=True):
        pred, gt, mask = np.clip(np.asarray(pred, np.float32), 0, 1), np.asarray(gt, np.float32), np.asarray(mask, bool)
        if pred.shape != gt.shape or mask.shape != pred.shape[:-1]:
            raise ValueError('mask shape must match every target frame, without channel axis')
        se = pixel_errors(pred, gt)
        frames = []
        for p, g, m, err in zip(pred, gt, mask, se):
            pixels = int(m.sum())
            f = dict(pixels=pixels, sse=float(err[m].sum(dtype=np.float64)), ssim=None, lpips=None)
            if pixels:
                pm, gm = p * m[..., None], g * m[..., None]
                f['ssim'] = float(ssim_map(pm, gm)[m].mean(dtype=np.float64))
                if perceptual:
                    f['lpips'] = self.lpips_map(p, g, m)
            frames.append(f)
        return frames

    def score(self, pred, gt_u8, regions, frame_sets, *, perceptual=True):
        gt = gt_float(gt_u8)
        result = {}
        for name, mask in regions.masks.items():
            frames = self.score_region(pred, gt, mask, perceptual=perceptual)
            result[name] = dict(frames=frames, sets={fs: aggregate_region(frames, ps, min_pixels=self.min_pixels)
                                                    for fs, ps in frame_sets.items()})
        result['decomposition'] = {fs: decomposition(pixel_errors(pred, gt), regions.masks, ps)
                                   for fs, ps in frame_sets.items()}
        return result
