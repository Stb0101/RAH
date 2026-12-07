"""Score 982 NSD S1 captions against the original COCO references."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--references", required=True, type=Path)
    args = p.parse_args()
    preds = json.loads(args.predictions.read_text())
    refs = json.loads(args.references.read_text())
    keys = {str(i) for i in range(982)}
    if set(preds) != keys or set(refs) != keys:
        p.error("Expected matching test-order IDs 0 through 981 in both JSON objects")
    if any(not isinstance(v, str) for v in preds.values()):
        p.error("Each prediction must be a string")
    if any(not isinstance(v, list) or not v or not all(isinstance(c, str) for c in v) for v in refs.values()):
        p.error("Each reference entry must be a nonempty list of human captions")
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.cider.cider import Cider
    tokenizer = PTBTokenizer()
    targets = tokenizer.tokenize({k: [{"caption": c} for c in v] for k, v in refs.items()})
    candidates = tokenizer.tokenize({k: [{"caption": v}] for k, v in preds.items()})
    raw, _ = Cider().compute_score(targets, candidates)
    print(f"CIDEr (paper scale): {raw * 100:.2f}  |  {len(keys)} stimuli")


if __name__ == "__main__":
    main()
