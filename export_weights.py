"""Offline conversion of a TRUSTED local training artifact; not an inference step."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("retrieval", "caption", "projector"))
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    if args.destination.exists() or args.destination.suffix != ".safetensors":
        p.error("Choose a new .safetensors filename.")
    # Historical training files use pickle. Never use this on an untrusted file.
    d = torch.load(str(args.source), map_location="cpu", mmap=True, weights_only=False)
    if args.task == "projector":
        tensors = d["mm_projector_state_dict"]
        if tensors["weight"].shape != (4096, 1024):
            raise ValueError("Expected the RAH caption linear readout")
    else:
        tensors = {"brain." + k: v for k, v in d["model_state_dict"].items()}
        if args.task == "retrieval":
            tensors.update({"head." + k: v for k, v in d["projector_state_dict"].items()})
        for s, factors in d.get("all_region_indices", {}).items():
            tensors.update({f"roi.{s}.{k}": v for k, v in factors.items()})
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().contiguous() for k, v in tensors.items()},
              str(args.destination), metadata={"task": args.task})


if __name__ == "__main__":
    main()
