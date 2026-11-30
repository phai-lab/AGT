from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import find_objects, label

from .rgb import gt_float

MIN_COLLECTION_BOXES = 1000
KID_SEED = 20261029


def component_boxes(mask, expansion=.1):
    mask = np.asarray(mask, bool)
    if mask.ndim != 2:
        raise ValueError('component boxes require a single HW U mask')
    components, _ = label(mask, structure=np.ones((3, 3), bool))
    boxes = []
    for region in find_objects(components):
        y, x = region
        dy, dx = math.ceil((y.stop-y.start)*expansion), math.ceil((x.stop-x.start)*expansion)
        boxes.append((max(0, y.start-dy), min(mask.shape[0], y.stop+dy),
                      max(0, x.start-dx), min(mask.shape[1], x.stop+dx)))
    return boxes


def seam_residual(pred, gt, U):
    total, count = 0., 0
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = a.copy()
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        crossing = U[a] ^ U[b]
        error = np.abs((pred[b] - pred[a]) - (gt[b] - gt[a])).mean(axis=-1)
        total += float(error[crossing].sum(dtype=np.float64))
        count += int(crossing.sum())
    return dict(value=total/count if count else None, edges=count, sum=total)


def coverage(pred, truth, domain):
    pred, truth, domain = np.asarray(pred, bool), np.asarray(truth, bool), np.asarray(domain, bool)
    tp = int((pred & truth & domain).sum())
    positives, actual = int((pred & domain).sum()), int((truth & domain).sum())
    return dict(precision=tp/positives if positives else None, recall=tp/actual if actual else None,
                true_positive=tp, predicted_positive=positives, actual_positive=actual)


def frechet_distance(fake, real):
    import torch
    from torchmetrics.image.fid import _compute_fid
    stats = []
    for features in (real, fake):
        x = torch.as_tensor(features).detach().to('cpu', torch.float64)
        n = x.shape[0]
        mean = (x.sum(dim=0) / n).unsqueeze(0)
        cov = (x.t().mm(x) - n * mean.t().mm(mean)) / (n - 1)
        stats += [mean.squeeze(0), cov]
    return float(_compute_fid(*stats))


class HoleScorer:
    def __init__(self, region_scorer, *, dists=True, kid=True, fid=False):
        self.region = region_scorer
        self.device = region_scorer.device
        self.enable_dists, self.enable_kid, self.enable_fid = dists, kid, fid
        self._dists, self._kid = None, None
        self.features = {}

    def dists(self, pred, gt):
        import torch
        import torch.nn.functional as F
        if self._dists is None:
            from DISTS_pytorch import DISTS
            self._dists = DISTS().eval().to(self.device)
        inputs = []
        for array in (pred, gt):
            x = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).to(self.device)[None]
            if min(x.shape[-2:]) < 32:
                scale = 32 / min(x.shape[-2:])
                x = F.interpolate(x, size=[math.ceil(d*scale) for d in x.shape[-2:]],
                                  mode='bilinear', align_corners=False, antialias=True)
            inputs.append(x)
        with torch.inference_mode():
            return float(self._dists(*inputs).item())

    def kid(self):
        if self._kid is None:
            from torchmetrics.image.kid import KernelInceptionDistance
            self._kid = KernelInceptionDistance().to(self.device)
        return self._kid

    def extract_features(self, pred, gt):
        import torch
        metric = self.kid()
        metric.reset()
        for array, real in ((pred, False), (gt, True)):
            image = np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)
            image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None].to(self.device)
            with torch.inference_mode():
                metric.update(image, real=real)
        return metric.fake_features[-1].cpu(), metric.real_features[-1].cpu()

    def collection_kid(self, keys):
        import torch
        pairs = [pair for key in keys for pair in self.features.get(key, [])]
        if len(pairs) < MIN_COLLECTION_BOXES:
            return dict(value=None, std=None, n_boxes=len(pairs), status='insufficient_samples',
                        required=MIN_COLLECTION_BOXES)
        metric = self.kid()
        metric.reset()
        metric.fake_features = [p.to(self.device) for p, _ in pairs]
        metric.real_features = [g.to(self.device) for _, g in pairs]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(KID_SEED)
            value, std = metric.compute()
        return dict(value=float(value), std=float(std), n_boxes=len(pairs), status='ok')

    def collection_fid(self, keys):
        import torch
        pairs = [pair for key in keys for pair in self.features.get(key, [])]
        if len(pairs) < MIN_COLLECTION_BOXES:
            return dict(value=None, n_boxes=len(pairs), status='insufficient_samples', required=MIN_COLLECTION_BOXES)
        value = frechet_distance(torch.cat([p for p, _ in pairs]), torch.cat([g for _, g in pairs]))
        return dict(value=value, n_boxes=len(pairs), status='ok')

    def score(self, pred, gt_u8, regions, frame_sets, *, key, score_mask, visible, aux=None):
        pred, gt = np.clip(np.asarray(pred, np.float32), 0, 1), gt_float(gt_u8)
        output, features = {}, []
        for fs, positions in frame_sets.items():
            records = []
            for i in positions:
                U = regions.masks['U'][i]
                boxes = component_boxes(U)
                record = dict(position=i, pixels=int(U.sum()), boxes=[list(b) for b in boxes],
                              lpips=None, dists=None, dists_sum=0., n_dists=0, seam=seam_residual(pred[i], gt[i], U))
                if U.any():
                    record['lpips'] = self.region.lpips_map(pred[i], gt[i], U, blackout=False)
                    values = []
                    for y0, y1, x0, x1 in boxes:
                        p, g = pred[i, y0:y1, x0:x1], gt[i, y0:y1, x0:x1]
                        if self.enable_dists:
                            values.append(self.dists(p, g))
                        if self.enable_kid or self.enable_fid:
                            features.append(self.extract_features(p, g))
                    record['dists'] = sum(values)/len(values) if values else None
                    record['dists_sum'], record['n_dists'] = sum(values), len(values)
                records.append(record)
            pixels = sum(r['pixels'] for r in records)
            n_dists = sum(r['n_dists'] for r in records)
            seam_count = sum(r['seam']['edges'] for r in records)
            out = dict(status='ok' if pixels else 'empty_U', n_pixels=pixels,
                       lpips=sum(r['lpips']*r['pixels'] for r in records if r['pixels'])/pixels if pixels else None,
                       dists=sum(r['dists_sum'] for r in records)/n_dists if n_dists else None,
                       seam_gradient=sum(r['seam']['sum'] for r in records)/seam_count if seam_count else None,
                       frames=records, opacity={}, coverage={})
            for attachment in aux or []:
                selected = [p for p in positions if p in attachment['positions']]
                if not selected:
                    continue
                indices = [attachment['positions'].index(p) for p in selected]
                arrays = attachment['array'][indices]
                domain, truth = score_mask[selected], score_mask[selected] & visible[selected]
                name = 'pass' + str(attachment['pass']) + '_' + attachment['kind']
                if attachment['kind'] == 'opacity':
                    values = arrays[regions.masks['U'][selected]]
                    out['opacity'][name] = dict(mean=float(values.mean()), median=float(np.median(values)),
                        p10=float(np.quantile(values, .1)), p90=float(np.quantile(values, .9))) if values.size else None
                    out['coverage'][name] = coverage(arrays >= .5, truth, domain)
                elif attachment['kind'] == 'online_v':
                    out['coverage'][name] = coverage(arrays, truth, domain)
            output[fs] = out
            self.features[(key, fs)] = features
            features = []
        return output
