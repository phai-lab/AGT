from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DGGT_ROOT = REPO / 'third_party' / 'dggt'
DEFAULT_CONFIG = REPO / 'configs' / 'model.json'


def add_dggt_to_path():
    if str(DGGT_ROOT) not in sys.path:
        sys.path.insert(0, str(DGGT_ROOT))


def load_config(path=DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def resolve_checkpoint(config, checkpoint=None, checkpoint_dir=None) -> Path:
    if checkpoint:
        return Path(checkpoint)
    if checkpoint_dir:
        return Path(checkpoint_dir) / Path(config['checkpoint']).name
    return REPO / config['checkpoint']


def build_model(config=None, checkpoint=None, checkpoint_dir=None):
    from safetensors.torch import load_file
    from .mask_attention import install
    config = load_config() if config is None else config
    add_dggt_to_path()
    from dggt.models.vggt import VGGT
    model = VGGT(img_size=config['img_size'], patch_size=config['patch_size'], embed_dim=config['embed_dim'])
    model.track_head = None
    for name in config['removed_heads']:
        setattr(model, name, None)
    state = load_file(str(resolve_checkpoint(config, checkpoint, checkpoint_dir)))
    model.load_state_dict(state, strict=True)
    del state
    install(model)
    model._options = {'observed_only': bool(config['visibility_gating']), 'scale_cap': float(config['scale_cap']),
                      'v_z_tol': float(config['visibility_depth_tolerance'])}
    return model.cuda().eval().requires_grad_(False)
