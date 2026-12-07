"""RAH retrieval from the NSD test shards, in both directions."""
import argparse
from itertools import islice
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from transformers import CLIPVisionModel
import webdataset as wds

from .io import N_TEST, SUBJECTS, load_encoder, retrieval_head, samples, test_shards


def image_tokens(vision, pixels):
    # Match the evaluation interface's CLS cast before adding positional embeddings.
    patches = vision.embeddings.patch_embedding(pixels).flatten(2).transpose(1, 2)
    cls = vision.embeddings.class_embedding.to(patches.dtype).expand(len(patches), 1, -1)
    tokens = torch.cat([cls, patches], dim=1)
    positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
    x = vision.pre_layrnorm(tokens + vision.embeddings.position_embedding(positions))
    return vision.encoder(x, output_hidden_states=True).hidden_states[-2][:, 1:]


def top1(sim):
    # Rows are brain queries, columns are image queries in the transpose.
    labels = torch.arange(len(sim), device=sim.device)
    return torch.stack([(sim.T.topk(1, dim=1).indices[:, 0] == labels).float().mean(),
                        (sim.topk(1, dim=1).indices[:, 0] == labels).float().mean()])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--clip", default="openai/clip-vit-large-patch14")
    p.add_argument("--subject", type=int, choices=SUBJECTS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64, help="Encoding batch, independent of candidate pool size")
    p.add_argument("--pools", type=Path, help="Replay pools saved in an earlier output JSON for this subject")
    p.add_argument("--smoke", action="store_true", help="Encode only 10 samples; no benchmark scores")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("Batch size must be positive")
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = torch.device("cuda")
    encoder, state = load_encoder(args.checkpoint, args.data, "retrieval", device)
    head = retrieval_head(state, device)
    clip = CLIPVisionModel.from_pretrained(args.clip).to(device).eval()
    preprocess = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                            T.CenterCrop((224, 224)),
                            T.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])
    shards = test_shards(args.data, args.subject)
    n = 10 if args.smoke else N_TEST
    dataset = samples(shards, images=True).slice(n if args.smoke else N_TEST+1)
    keys, brains, images = [], [], []
    for batch_keys, voxels, pixels in torch.utils.data.DataLoader(dataset, batch_size=args.batch_size):
        with torch.autocast("cuda", dtype=torch.float16):
            z, _ = encoder(voxels.mean(1).float().to(device), subj_id=args.subject)
            patches = image_tokens(clip.vision_model, preprocess(pixels.to(device)))
            brains.append(F.normalize(head(z).flatten(1).float()).cpu())
            images.append(F.normalize(patches.flatten(1).float()).cpu())
        keys.extend(batch_keys)
    if len(keys) != n or len(set(keys)) != n:
        raise ValueError(f"Expected {n} unique test records")
    brains, images = torch.cat(brains), torch.cat(images)
    sim = brains @ images.T
    scores = top1(sim).tolist()
    out = {"subject": args.subject, "sample_count": n, "smoke": args.smoke}
    if not args.smoke:
        out.update(ex_fwd=scores[0], ex_bwd=scores[1])
        if args.pools:
            prior = json.loads(args.pools.read_text())
            if prior["subject"] != args.subject:
                raise ValueError("Pool file belongs to another subject")
            pools = prior["pools"]
        else:
            # As in the main evaluation: resample TAR shards, concatenate their
            # records in order, then batch into thirty pools of 300 candidates.
            stream = iter(wds.WebDataset(shards, resampled=True, shardshuffle=False).to_tuple("__key__"))
            pools = [[key for (key,) in islice(stream, 300)] for _ in range(30)]
        if len(pools) != 30 or any(len(row) != 300 for row in pools):
            raise ValueError("Expected 30 pools of 300 keys each")
        index = {key: i for i, key in enumerate(keys)}
        pooled = []
        for row in pools:
            ids = [index[k] for k in row]
            # The original 300-way similarity ran inside CUDA fp16 autocast;
            # the full exemplar similarity above was computed on CPU in fp32.
            with torch.autocast("cuda", dtype=torch.float16):
                local_sim = brains[ids].to(device) @ images[ids].to(device).T
            pooled.append(top1(local_sim).cpu())
        out["fwd"], out["bwd"] = torch.stack(pooled).mean(0).tolist()
        out["pools"] = pools
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print({k: v for k, v in out.items() if k != "pools"})


if __name__ == "__main__":
    main()
