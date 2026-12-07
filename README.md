# RAH: fMRI-to-vision-language decoding

Inference code for **RAH: A Functional Neuroanatomy-Guided Framework for
fMRI-to-Vision-Language Decoding**, accepted to AAAI-27. Given averaged NSD
fMRI, RAH either retrieves the corresponding stimulus in CLIP ViT-L/14 space
or generates a description with Shikra. The two tasks use different RAH weights.

The three RAH inference weights are hosted on [Hugging Face](https://huggingface.co/Stb0101/RAH).
Scoring the 982 included S1 captions does not require any model downloads.
To generate predictions, download the weights to this repository and check
their hashes before running the commands below:

```bash
hf download Stb0101/RAH caption.safetensors projector.safetensors retrieval.safetensors SHA256SUMS --local-dir weights
(cd weights && sha256sum -c SHA256SUMS)
```

## Check the reported S1 CIDEr without a GPU

Use Python 3.10, Java on PATH, and the human references in
`data/caption/fmri_cococap.json` from [BrainHub](https://github.com/weihaox/BrainHub).
Run from the repository root:

```bash
python -m pip install pycocoevalcap==1.2
python -m rah.cider --references /path/to/fmri_cococap.json --predictions reference/s1_captions.json
```

Expected: **82.77 CIDEr** (paper scale, raw score multiplied by 100). IDs
0 through 981 are test positions, not COCO image IDs. The evaluator uses the
complete 982-image corpus for tokenization and CIDEr document frequencies.
This command scores existing captions; it does not regenerate them.

## Inputs for inference

- Python 3.10, a CUDA GPU, and the packages in `requirements.txt`. Install
  CUDA-enabled PyTorch 2.1.0 and torchvision 0.16.0, then run
  `python -m pip install -r requirements.txt`. The original experiments used
  CUDA 12.1. Set `CUDA_VISIBLE_DEVICES` to choose a GPU.
- Use the [MindEye NSD shards](https://huggingface.co/datasets/pscotti/naturalscenesdataset)
  under `$NSD/webdataset_avg_split/test/test_subjXX_{0,1}.tar` for each
  evaluated subject. Preserve shard order. Caption reads fMRI only; retrieval
  also reads paired images. The loader averages stimulus repeats before encoding.
- When an encoder does not contain voxel indices, supply the
  [NSD](https://naturalscenesdataset.org/) subject-native maps for subjects
  01, 02, 05 and 07, under `$NSD/nsddata/ppdata/subjXX/func1pt8mm/roi/`.
  Required names: `nsdgeneral`, `prf-visualrois`, `floc-bodies`, `floc-faces`,
  `floc-places`, `floc-words` (NIfTI .nii.gz or .npy). Missing maps are errors.

| File or model | Used for |
| --- | --- |
| `retrieval.safetensors` | Retrieval RAH encoder and its token projector |
| `caption.safetensors` | Graded-OT RAH caption encoder |
| `projector.safetensors` | RAH-specific fitted linear caption readout; not interchangeable with the stock projector |
| `openai/clip-vit-large-patch14` | Retrieval image targets; use `--clip` for a local copy |
| Shikra-7B language model and tokenizer | Caption decoding, obtained separately following [UMBRAE](https://github.com/weihaox/UMBRAE) |

Raw fMRI, images, human references, and third-party pretrained weights are not
redistributed here. No training or parameter updates are performed by either
inference command. For owners of the original **trusted** training files,
`python export_weights.py --help` describes the offline conversion to a
tensor-only inference file. Do not use that converter on an untrusted pickle.

## Generate captions

```bash
python -m rah.caption --subject 1 --data "$NSD" --shikra "$SHIKRA" \
  --checkpoint weights/caption.safetensors --projector weights/projector.safetensors \
  --output outputs/s1_captions.json
python -m rah.cider --references "$REFERENCES" --predictions outputs/s1_captions.json
```

The default processes all 982 stimuli in test order with greedy decoding.
Use `--limit 2` for a quick check; a partial output is not a benchmark result.

## Evaluate retrieval

```bash
for s in 1 2 5 7; do
  python -m rah.retrieval --subject "$s" --data "$NSD" \
    --checkpoint weights/retrieval.safetensors --output "outputs/retrieval-s$s.json"
done
```

Forward is **image to brain**; backward is **brain to image**. Output accuracy
is a fraction; multiply by 100 for the paper's scale. The paper reports 94.98%
forward and 93.56% backward averaged across four subjects under the 300-way
evaluation. S1 exemplar-forward (all 982 candidates) is 96.44%, versus 90.33%
averaged over subjects. These are published reference values, not scores
computed from a bundled checkpoint.

For each subject the evaluator encodes the test set once. It reports full-set
exemplar accuracy and 30 pools of 300 from the resampled shard stream used by
the original evaluator. Newly sampled pools need not match the historical
ones. The output records their keys; pass that JSON with `--pools` to compare
models using identical candidates. `--batch-size` only controls encoding
memory; `--smoke` reads 10 examples without reporting benchmark scores.

## Attribution

RAH uses the CLIP-token and Shikra interface of [UMBRAE](https://github.com/weihaox/UMBRAE).
The inference and evaluation entry points here are adapted for standalone
checkpoint loading and portable paths. See `third_party/UMBRAE-LICENSE.txt`
for the upstream license. NSD, COCO, CLIP, and Shikra retain their respective
access conditions and licenses.
