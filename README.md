# RAH: A Functional Neuroanatomy-Guided Framework for fMRI-to-Vision-Language Decoding

**AAAI 2027** · [Model weights](https://huggingface.co/Stb0101/RAH) · [Inference](#inference) · [Citation](#citation)

RAH groups visual-cortex voxels using subject-specific functional maps before aligning fMRI with CLIP image tokens. This repository provides inference for two tasks on the Natural Scenes Dataset (NSD): retrieving the viewed image and describing it in natural language.

![RAH architecture: functional voxel groups are encoded as factor tokens and combined for retrieval and captioning.](assets/architecture.png)

## Installation

```bash
git clone https://github.com/Stb0101/RAH.git
cd RAH
conda create -n rah python=3.10 -y
conda activate rah
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Inference uses a CUDA GPU. Install Java to run the COCO caption tokenizer for evaluation.

## Data and checkpoints

- **NSD:** Use the [MindEye test shards](https://huggingface.co/datasets/pscotti/naturalscenesdataset/tree/main/webdataset_avg_split/test) under `$NSD/webdataset_avg_split/test/`, keeping both shards for each subject. Obtain NSD data under the [dataset access terms](https://naturalscenesdataset.org/).
- **Captioning:** Place the subject-native `nsdgeneral`, `prf-visualrois`, and `floc-{bodies,faces,places,words}` maps for S1, S2, S5 and S7 in `$NSD/nsddata/ppdata/subjXX/func1pt8mm/roi/`. Set `SHIKRA` to the local directory containing the complete [Shikra-7B](https://github.com/shikras/shikra) model and tokenizer, not the delta weights alone.
- **Retrieval:** The released encoder includes the voxel indices. Image features come from [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14); use `--clip` to supply a local copy instead.

Download the [RAH checkpoints](https://huggingface.co/Stb0101/RAH) into the cloned repository:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Stb0101/RAH', allow_patterns=['*.safetensors', 'SHA256SUMS'], local_dir='weights')"
(cd weights && sha256sum -c SHA256SUMS)
```

## Inference

### Captioning

Generate captions from the held-out fMRI responses, then score them against the [BrainHub COCO references](https://github.com/weihaox/BrainHub/blob/main/data/caption/fmri_cococap.json):

```bash
export NSD=/path/to/nsd
export SHIKRA=/path/to/shikra-7b
python -m rah.caption --subject 1 --data "$NSD" --shikra "$SHIKRA" \
  --checkpoint weights/caption.safetensors --projector weights/projector.safetensors \
  --output outputs/s1_captions.json

python -m rah.cider --predictions outputs/s1_captions.json \
  --references /path/to/fmri_cococap.json
```

Captions are keyed by test position, not COCO image ID. To evaluate the archived predictions without running the model, use `reference/s1_captions.json` as the predictions file.

### Retrieval

```bash
export NSD=/path/to/nsd
for s in 1 2 5 7; do
  python -m rah.retrieval --subject "$s" --data "$NSD" \
    --checkpoint weights/retrieval.safetensors --output "outputs/retrieval-s$s.json"
done
```

Each output contains image-to-brain (forward) and brain-to-image (backward) accuracy for the full test set and for sampled 300-way pools. Pass `--pools outputs/retrieval-s1.json` on another S1 run to reuse exactly the same candidates.

## Contributors

Zhenxiong Shi, [Haoyu Wang (@yumao22)](https://github.com/yumao22), [Yizhen Li (@ACzhen678)](https://github.com/ACzhen678), Zhiyong Han, Zhaolu Guo, Zixin Hu, Xinyu Xiao, and Xi Chen.

Zhenxiong Shi and Haoyu Wang contributed equally as joint first authors.

## Citation

```bibtex
@inproceedings{shi2027rah,
  title     = {{RAH}: A Functional Neuroanatomy-Guided Framework for fMRI-to-Vision-Language Decoding},
  author    = {Shi, Zhenxiong and Wang, Haoyu and Li, Yizhen and Han, Zhiyong and
               Guo, Zhaolu and Hu, Zixin and Xiao, Xinyu and Chen, Xi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

We thank [NSD](https://naturalscenesdataset.org/), [MindEye](https://github.com/MedARC-AI/fMRI-reconstruction-NSD), [UMBRAE](https://github.com/weihaox/UMBRAE) and [BrainHub](https://github.com/weihaox/BrainHub) for the data, model interfaces and evaluation resources used here. The [upstream UMBRAE license](third_party/UMBRAE-LICENSE.txt) is included.
