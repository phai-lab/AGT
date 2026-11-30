from .gating import cap_scales, gate_predictions, mask_for_images
from .mask_attention import mask_context
from .visibility import ext_to_c2w, visibility, visibility_camera


def cameras(predictions, images):
    from dggt.utils.pose_enc import pose_encoding_to_extri_intri
    ext, K = pose_encoding_to_extri_intri(predictions['pose_enc'], images.shape[-2:])
    return ext, K


def online_visibility(predictions, images, mask, *, z_tol=.05):
    mask = mask_for_images(mask, images)
    ext, K = cameras(predictions, images)
    t = mask.shape[1]
    if t <= 8:
        return visibility(predictions['depth'][..., 0], K, ext_to_c2w(ext), mask, z_tol=z_tol)
    c2w = ext_to_c2w(ext)
    V = None
    for i in range(0, t, 8):
        v = visibility(predictions['depth'][..., 0], K, c2w, mask, list(range(i, min(i + 8, t))), z_tol=z_tol)['V']
        V = v if V is None else V | v
    return {'V': V}


def online_visibility_camera(predictions, images, mask):
    mask = mask_for_images(mask, images)
    ext, K = cameras(predictions, images)
    t = mask.shape[1]
    if t <= 8:
        return visibility_camera(predictions['depth'][..., 0], K, ext_to_c2w(ext), mask)
    c2w = ext_to_c2w(ext)
    V = None
    for i in range(0, t, 8):
        v = visibility_camera(predictions['depth'][..., 0], K, c2w, mask, list(range(i, min(i + 8, t))))['V']
        V = v if V is None else V | v
    return {'V': V}


def predict(model, images, occluder_mask, *, z_tol=None, attention_mask=None):
    options = model._options
    with mask_context(model, occluder_mask if attention_mask is None else attention_mask, images):
        predictions = model(images)
    visible = online_visibility(predictions, images, occluder_mask, z_tol=options['v_z_tol'] if z_tol is None else z_tol)['V']
    if options['scale_cap'] > 0:
        predictions = cap_scales(predictions, options['scale_cap'])
    if options['observed_only']:
        predictions = gate_predictions(predictions, ~visible)
    return predictions, visible
