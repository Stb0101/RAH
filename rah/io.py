from pathlib import Path

import torch
import webdataset as wds
from torch import nn
from safetensors.torch import load_file

from .model_rah_v4 import BrainRAHX_v4
from .roi_utils import build_region_indices

SUBJECTS = (1, 2, 5, 7)
N_TEST = 982


def test_shards(root, subject):
    directory = Path(root) / "webdataset_avg_split" / "test"
    paths = [directory / f"test_subj{subject:02d}_{i}.tar" for i in (0, 1)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return list(map(str, paths))


def samples(shards, images=False):
    fields = ["__key__", "nsdgeneral.npy"]
    if images:
        fields.append("jpg;png")
    return wds.WebDataset(shards, shardshuffle=False).decode("torch").to_tuple(*fields)


def load_encoder(path, root, task, device):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        if (f.metadata() or {}).get("task") != task:
            raise ValueError(f"Expected a {task} encoder, not another task's weights.")
    state = load_file(str(path))
    indices = {s: {} for s in SUBJECTS}
    for key in list(state):
        if key.startswith("roi."):
            _, subject, factor = key.split(".")
            indices[int(subject)][factor] = state.pop(key)
    if not any(indices.values()):
        indices = {s: build_region_indices(root, s) for s in SUBJECTS}
    from .roi_utils import get_region_config
    if any(set(v) != set(get_region_config()) for v in indices.values()):
        raise ValueError("Incomplete factor indices in the encoder checkpoint")
    weights = {k[6:]: v for k, v in state.items() if k.startswith("brain.")}
    model = BrainRAHX_v4(indices)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), {k[5:]: v for k, v in state.items() if k.startswith("head.")}


def retrieval_head(state, device):
    model = nn.Module()
    model.projector = nn.Sequential(
        nn.LayerNorm(1024), nn.GELU(), nn.Linear(1024, 2048),
        nn.LayerNorm(2048), nn.GELU(), nn.Linear(2048, 2048),
        nn.LayerNorm(2048), nn.GELU(), nn.Linear(2048, 1024))
    model.load_state_dict(state, strict=True)
    return model.projector.to(device).eval()
