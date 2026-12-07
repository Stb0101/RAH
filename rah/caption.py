"""Generate captions from averaged NSD fMRI (no image features at inference)."""
import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import LlamaForCausalLM, LlamaTokenizer

from .io import N_TEST, SUBJECTS, load_encoder, samples, test_shards


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--projector", required=True)
    p.add_argument("--shikra", required=True, help="Local Shikra-7B model and tokenizer")
    p.add_argument("--subject", type=int, choices=SUBJECTS, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=N_TEST, help="Fewer than 982 is a smoke test")
    args = p.parse_args()
    if not 1 <= args.limit <= N_TEST:
        p.error("--limit must be between 1 and 982")
    torch.manual_seed(42)
    device = torch.device("cuda")
    net, _ = load_encoder(args.checkpoint, args.data, "caption", device)
    features = []
    for _, voxels in islice(samples(test_shards(args.data, args.subject)), args.limit):
        x = torch.as_tensor(voxels).mean(0, keepdim=True).float().to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            z, _ = net(x, subj_id=args.subject)
        features.append(z)
    if len(features) != args.limit:
        raise ValueError(f"Expected {args.limit} test samples, found {len(features)}")
    brain_tokens = torch.cat(features)
    del net, features
    torch.cuda.empty_cache()
    projector = torch.nn.Linear(1024, 4096)
    projector.load_state_dict(load_file(args.projector), strict=True)
    projector.to(device).eval()
    # Preserve the original full-set GEMM; a per-image projection can change greedy tokens.
    features = projector(brain_tokens.float())
    del projector, brain_tokens
    torch.cuda.empty_cache()
    tok = LlamaTokenizer.from_pretrained(args.shikra, padding_side="left", local_files_only=True)
    lm = LlamaForCausalLM.from_pretrained(args.shikra, torch_dtype=torch.float16,
                                         local_files_only=True).to(device).eval()
    prefix = ("A chat between a curious user and an artificial intelligence assistant. "
              "The assistant gives helpful, detailed, and polite answers to the user's questions. USER:")
    visual = " <im_start>" + "<im_patch>" * 256 + "<im_end> "
    prompt = prefix + "Describe this image " + visual + " as simply as possible. ASSISTANT:"
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    starts = (ids[0] == 32001).nonzero().flatten()
    if len(starts) != 1:
        raise ValueError("Wrong Shikra tokenizer: expected exactly one image-start token")
    pos = int(starts.item()) + 1
    if not torch.all(ids[0, pos:pos+256] == tok.convert_tokens_to_ids("<im_patch>")):
        raise ValueError("Prompt does not contain 256 Shikra patch tokens")
    base = lm.model.embed_tokens(ids)
    captions = {}
    for i, z in enumerate(features):
        embeds = base.clone()
        embeds[0, pos:pos+256] = z.to(embeds.dtype)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            tokens = lm.generate(inputs_embeds=embeds.float(), do_sample=False,
                                 use_cache=True, pad_token_id=2, bos_token_id=1,
                                 eos_token_id=2, max_new_tokens=512)
        text = tok.batch_decode(tokens)[0]
        for marker in ("<s>", "</s>", "ASSISTANT:"):
            text = text.replace(marker, "")
        captions[str(i)] = text.strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(captions, indent=2))


if __name__ == "__main__":
    main()
