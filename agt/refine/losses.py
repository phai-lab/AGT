from __future__ import annotations


def make_lpips(device):
    import lpips
    fn = lpips.LPIPS(net='alex').to(device)
    fn.eval()
    for p in fn.parameters():
        p.requires_grad_(False)
    return fn


def frame_loss(out, target, mask, supervised, lpips_fn, w_lpips):
    if supervised:
        l1 = (out - target).abs().mean()
        lp = lpips_fn(out.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]).mean()
        return l1 + w_lpips * lp, dict(l1=float(l1.detach()), lpips=float(lp.detach()))
    l1 = (out - target).abs()[~mask].mean()
    return l1, dict(l1=float(l1.detach()))
