<div align="center">

# DeltaV: Thinking with Visual State Updates in Unified Large Multimodal Models

**A unified large multimodal model that thinks with visual state updates—modeling only the sparse, reasoning-critical changes across reasoning steps instead of regenerating full images.**

[![arXiv](https://img.shields.io/badge/Arxiv-DeltaV-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2607.08434)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-DeltaV--2B-yellow.svg?logo=HuggingFace)](https://huggingface.co/wpj20000/DeltaV-2B/tree/main)
[![ModelScope](https://img.shields.io/badge/ModelScope-DeltaV--2B-green.svg)](https://www.modelscope.cn/models/wpj2003/DeltaV-2B)
[![Dataset](https://img.shields.io/badge/Dataset-StructCoT-orange.svg)](https://www.modelscope.cn/datasets/wpj2003/StructCoT)
[![Website](https://img.shields.io/badge/Website-DeltaV-blue.svg)](https://pengjie-w.github.io/DeltaV/)
[![Demo](https://img.shields.io/badge/Demo-Live-purple.svg)](http://vlrlabmonkey.xyz:10088/)

</div>

---

## News

* `2026.09.15` 📊 We release [**StructCoT**](https://www.modelscope.cn/datasets/wpj2003/StructCoT), including training data and public **StructCoT / Zebra-CoT test splits**, together with [evaluation tools](docs/eval_zebra_struct.md) for DeltaV and other models. See the [StructCoT leaderboard](#structcot-leaderboard).

* ```2026.07.09 ``` 🚀 We release [DeltaV-2B](https://huggingface.co/wpj20000/DeltaV-2B/tree/main), a unified large multimodal model for interleaved multimodal reasoning.

## Introduction

DeltaV is a unified large multimodal model (ULMM) designed to think with visual state updates during interleaved multimodal reasoning. Conditioned on historical visual states, it incrementally predicts compact **visual update tokens** that capture sparse but reasoning-critical changes across reasoning steps, avoiding repeated modeling of unchanged content. Token budgets are dynamically allocated by the **VU-Router** according to temporal visual variation, and visual states are encoded by the **VU-Tok** tokenizer.

This repository releases the **DeltaV-2B ULMM**, the **VU-Tok tokenizer**, inference scripts, and model-independent **StructCoT / Zebra-CoT benchmark evaluation**. The [StructCoT dataset](https://www.modelscope.cn/datasets/wpj2003/StructCoT) includes training data and separate public test splits; [evaluation requires only the test portion](docs/eval_zebra_struct.md#2-download-only-the-evaluation-data).

## DeltaV Workflow

https://github.com/user-attachments/assets/724b2ff7-279a-4139-a9a0-de734014431d

## 🏗️ Model Zoo

<table align="center">
  <thead>
    <tr>
      <th align="center">Model</th>
      <th align="center">HuggingFace</th>
      <th align="center">ModelScope</th>
      <th align="center">VStar</th>
      <th align="center">EMMA</th>
      <th align="center">ChartQA</th>
      <th align="center">VisuLogic</th>
      <th align="center">MMBench</th>
      <th align="center">MME-P</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">DeltaV-2B</td>
      <td align="center"><a href="https://huggingface.co/wpj20000/DeltaV-2B/tree/main">🤗 Link</a></td>
      <td align="center"><a href="https://www.modelscope.cn/models/wpj2003/DeltaV-2B">🤖 Link</a></td>
      <td align="center">74.9</td>
      <td align="center">25.4</td>
      <td align="center">77.8</td>
      <td align="center">26.5</td>
      <td align="center">78.5</td>
      <td align="center">1525.5</td>
    </tr>
  </tbody>
</table>

## TODO / Roadmap

This release includes **inference and benchmark scoring**. Training code remains planned:

- [x] **StructCoT dataset** — [training data and public test splits](https://www.modelscope.cn/datasets/wpj2003/StructCoT).
- [ ] **DeltaV training** — the two-stage DeltaV ULMM training scripts and configs.
- [ ] **VU-Tok training and testing** — the VU-Tok tokenizer training and reconstruction-evaluation code (the tokenizer *model* is retained as DeltaV's visual backbone).
- [x] **StructCoT / Zebra-CoT evaluation** — lightweight scorers, reference-answer caches, third-party prediction support, and [download / evaluation instructions](docs/eval_zebra_struct.md).

## Repository Layout

```text
deltav/        DeltaV model code: modeling, processing, configuration, backbone
  vu_tok/  VU-Tok visual tokenizer and VU-Router
inference/   Inference
scripts/     Ready-to-run scripts for DeltaV inference and data utilities
configs/     Model and acceleration configs
data/        Tiny samples
docs/        Extended tutorials and README media assets
tools/       Data processing, inference post-processing, and benchmark scoring
  eval/      Model-independent evaluation and reference-answer caches
```

## Installation

**Scoring existing predictions only?** Use Python 3.10+ and skip the model dependencies below; see [Evaluation](#evaluation).

For DeltaV inference, see [INSTALL.md](INSTALL.md) for the full setup guide. Quick version:

```bash
conda create -n deltav python=3.10 -y && conda activate deltav
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
(cd deltav/vu_tok/modules/ops && bash make.sh)
```

### Download Checkpoints

Download our models from Huggingface.

```bash
pip install huggingface_hub

python tools/download_model.py -n DeltaV-2B
```

You can also download our models from ModelScope.

```bash
pip install modelscope

python tools/download_model.py -t modelscope -n DeltaV-2B
```

The released checkpoint is placed under `weights/`:

```text
weights/
  deltav_2b/
```

## Inference

> **DeltaV training is not included in this release.** The two-stage DeltaV ULMM training recipe (on top of a frozen VU-Tok) will be added back later — see [TODO / Roadmap](#todo--roadmap).

### DeltaV Inference

```bash
# Pure inference for evaluation. Outputs text-only .json, then merge + extract answers.
MODEL_PATH=weights/deltav_2b \
JSON_PATH=data/zebra_infer_sample.json \
bash scripts/deltav/infer_deltav.sh
```

To also decode and save generated images, set `VIS_ARGS`. This streams results to `.jsonl` and skips merge/extract steps. Add `--concat_gt_images` to dump a ground-truth montage alongside each prediction.

```bash
MODEL_PATH=weights/deltav_2b \
JSON_PATH=data/zebra_infer_sample.json \
VIS_ARGS="--decode_and_save_image --concat_gt_images" \
bash scripts/deltav/infer_deltav.sh
```

### Input format & token budgets

Each inference sample carries the prompt, its input/output image paths, and (optionally) the
per-image incremental token budget:

```json
{
  "config": "Visual Logic & Strategic Games - Tetris",
  "input_prompt": "Fill the entire grid EXCEPT ...",
  "input_image":  ["/abs/path/problem.jpg"],
  "output_image": ["/abs/path/reasoning_01.jpg", "..."],
  "num_tokens": [144, 100, 81, ...]
}
```

`num_tokens` is the per-image incremental token budget: the first image always uses the base
budget `n_base`; each subsequent image uses a routed budget. There are two ways to supply it:

- **Precomputed (optional)** — if samples already carry `num_tokens`, set
  `TOKEN_ARGS="--use_json_num_tokens --strict_num_tokens"`.
- **VU-Router (default, on the fly)** — for local DINOv2 code and weights, set
  `TOKEN_ARGS="--use_vu_router --visual_extractor_repo <dinov2> --visual_extractor_ckpt <dinov2.pth>"`.
  The router (`deltav/vu_tok/vu_router.py`) measures temporal visual change with a frozen
  **DINOv2 ViT-B/14** and maps it to budgets via `tools/data_processing/tsim_intervals.json`.
  DINOv2 is fetched automatically by `torch.hub` on first use; to run offline, clone it and pass
  the local paths (see [INSTALL.md](INSTALL.md)).

VU-Router assigns incremental budgets only to subsequent images in a multi-image input.
A single input image uses the fixed base budget. The router and its DINOv2 extractor are
initialized on the first input that requires routing and reused within each process.
Output-image token lengths are predicted by the model, subject to the generation limit.

> **VU-Tok training and reconstruction evaluation are not included in this release.** The tokenizer *model* is retained as DeltaV's visual backbone, but its training/testing code will be added back later — see [TODO / Roadmap](#todo--roadmap).

## Evaluation

**StructCoT is a model-independent benchmark.** Evaluate DeltaV or any other model's
saved responses. Scoring uses only Python 3.10+ and an LLM judge API; no GPU,
checkpoint, or inference dependencies are needed.

### Download only the test split (for inference)

The [dataset](https://www.modelscope.cn/datasets/wpj2003/StructCoT) publishes both
training and test data. **Do not download `train/` or `dist_train/` for evaluation.**
From this code repository's root:

```bash
pip install modelscope
export DATASET_ROOT="$PWD/datasets/StructCoT"
python -m modelscope.cli.cli download --dataset wpj2003/StructCoT \
  test/structcot_test.json test/zebracot_test.json \
  dist_test/StructCoT_test_images.tar --local_dir "$DATASET_ROOT"
tar -xf "$DATASET_ROOT/dist_test/StructCoT_test_images.tar" -C "$DATASET_ROOT"
```

This selects only the two test JSONs and their shared image archive. See the
[full guide](docs/eval_zebra_struct.md#2-download-only-the-evaluation-data) for layout,
path preparation, and DeltaV inference commands. **Already have predictions?**
Download only the relevant test JSON; it contains the `gt` reference answers and
`major_category`. Omit the image archive and extraction step for scoring.

### Score saved predictions from any model

Submit JSON/JSONL records with `id` (the test-array index, starting at 0)
and `prediction` (the model response). A full ordered JSON array of response
strings and existing DeltaV `image_output.json` files are also accepted. Full
submissions contain **1,400 StructCoT** or **1,000 Zebra-CoT** predictions.

```bash
read -rsp "Judge API key: " JUDGE_API_KEY; echo
export JUDGE_API_KEY
export JUDGE_MODEL=gpt-4o-mini

python tools/eval/evaluate.py --benchmark structcot \
  --dataset_root "$DATASET_ROOT" \
  --predictions predictions.json --output_dir outputs/my_model_structcot \
  --model_name "My model"

unset JUDGE_API_KEY
```

Use `--benchmark zebracot` for Zebra-CoT. Add `--validate_only` to check inputs
without API calls, or `--allow_partial` for a clearly marked non-leaderboard subset
run. Outputs include per-sample results, category/overall accuracy, and a Markdown
leaderboard row. Re-run an unchanged command to resume.

The judge is **GPT-4o-mini**, with temperature 0. Configure `JUDGE_API_KEY` and, when needed, `JUDGE_BASE_URL` or `--base_url`. See the [evaluation guide](docs/eval_zebra_struct.md) for the extraction, judging and error-handling rules.

## Documentation

- [docs/eval_zebra_struct.md](docs/eval_zebra_struct.md): test-only downloads, third-party predictions, judge API setup, and StructCoT / Zebra-CoT scoring.
- [docs/eval_vlmevalkit.md](docs/eval_vlmevalkit.md): understanding benchmarks via VLMEvalKit. This guide is still being refined.

The following guides will be published alongside the training code (see [TODO / Roadmap](#todo--roadmap)):

- [ ] `docs/data_and_token.md`: dataset format and the offline VU-Router pipeline that turns image similarity into per-image token budgets.
- [ ] `docs/advanced_zero3_gc.md`: ZeRO-3 and gradient checkpointing.
- [ ] `docs/packing.md`: sequence packing, length computation, and packing training.

## Qualitative Examples

<p align="center">
  <img src="docs/assets/und_example.png" alt="Qualitative comparison of multimodal reasoning" width="90%">
</p>

<p align="center">
  <em>Qualitative comparison of multimodal reasoning. Full-image modeling (Base) exhibits inconsistent intermediate visual states, while DeltaV maintains consistent visual representations through visual state updates.</em>
</p>

## Benchmark

**StructCoT is the primary benchmark**, with Zebra-CoT as a companion evaluation.
Scores are final-answer accuracy (%). Overall is the number of correct answers divided by the number of test samples.

### StructCoT Leaderboard

**Public test split: 1,400 samples, 7 major categories × 200.** It excludes all
samples originating from Zebra-CoT. Scores are final-answer accuracy (%).
[Dataset](https://www.modelscope.cn/datasets/wpj2003/StructCoT) ·
[Evaluate your model](docs/eval_zebra_struct.md#5-score-predictions) ·
[Category mapping](docs/eval_zebra_struct.md#readme-category-mapping)

<table>
  <thead>
    <tr><th>Model</th><th>#Param</th><th>Strategy Planning</th><th>Spatial Planning</th><th>Logic</th><th>Math</th><th>Science</th><th>Visual Search</th><th>Jigsaw Restoration</th><th>Overall</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="10" align="center"><strong><em>Understanding-centric MLLMs</em></strong></td></tr>
    <tr><td>GPT-5.2</td><td>-</td><td>42.5</td><td>26.0</td><td>39.5</td><td>69.5</td><td>48.0</td><td>83.5</td><td>58.5</td><td>52.5</td></tr>
    <tr><td>Gemini-3.1-Pro</td><td>-</td><td>72.0</td><td>20.0</td><td>51.0</td><td>70.5</td><td>52.0</td><td>81.5</td><td>64.0</td><td>58.7</td></tr>
    <tr><td>Gemini-3.0-Flash</td><td>-</td><td>51.5</td><td>22.0</td><td>38.5</td><td>67.5</td><td>45.5</td><td>84.5</td><td>58.0</td><td>52.5</td></tr>
    <tr><td>Qwen3-VL</td><td>2B</td><td>2.5</td><td>14.0</td><td>3.5</td><td>34.0</td><td>23.5</td><td>83.5</td><td>35.5</td><td>28.1</td></tr>
    <tr><td>Qwen3-VL</td><td>8B</td><td>19.0</td><td>17.0</td><td>10.5</td><td><strong>53.5</strong></td><td>35.0</td><td>81.0</td><td>44.5</td><td>37.2</td></tr>
    <tr><td>InternVL3.5</td><td>2B</td><td>10.0</td><td>21.0</td><td>20.0</td><td>27.5</td><td>35.0</td><td>77.0</td><td>41.5</td><td>33.1</td></tr>
    <tr><td>InternVL3.5</td><td>8B</td><td>3.5</td><td>23.5</td><td>18.5</td><td>31.5</td><td>33.5</td><td>77.0</td><td>39.5</td><td>32.4</td></tr>
    <tr><td>Qwen2.5-VL</td><td>72B</td><td>14.5</td><td>23.5</td><td>28.0</td><td>43.5</td><td><strong>38.5</strong></td><td>83.5</td><td>50.0</td><td>40.2</td></tr>
    <tr><td colspan="10" align="center"><strong><em>General ULMMs</em></strong></td></tr>
    <tr><td>Chameleon</td><td>7B</td><td>5.0</td><td>9.0</td><td>5.0</td><td>8.5</td><td>6.5</td><td>23.5</td><td>13.0</td><td>10.1</td></tr>
    <tr><td>Anole</td><td>7B</td><td>5.5</td><td>8.5</td><td>5.0</td><td>6.0</td><td>7.0</td><td>20.5</td><td>12.0</td><td>9.2</td></tr>
    <tr><td>Janus-Pro</td><td>1B</td><td>6.0</td><td>10.5</td><td>9.5</td><td>10.5</td><td>14.5</td><td>74.0</td><td>29.0</td><td>22.0</td></tr>
    <tr><td>Janus-Pro</td><td>7B</td><td>4.0</td><td>10.0</td><td>17.0</td><td>7.5</td><td>17.0</td><td>73.5</td><td>32.5</td><td>23.1</td></tr>
    <tr><td>OmniGen2</td><td>7B</td><td>0.5</td><td>14.0</td><td>3.5</td><td>16.5</td><td>16.5</td><td>78.0</td><td>30.5</td><td>22.8</td></tr>
    <tr><td>Bagel</td><td>14B</td><td>15.5</td><td>21.5</td><td>16.0</td><td>37.5</td><td>35.5</td><td>82.0</td><td>44.0</td><td>36.0</td></tr>
    <tr><td>Emu3.5</td><td>34B</td><td>3.5</td><td>28.5</td><td>4.0</td><td>17.0</td><td>15.0</td><td>23.0</td><td>21.5</td><td>16.1</td></tr>
    <tr><td colspan="10" align="center"><strong><em>Latent Interleaved Reasoning Models</em></strong></td></tr>
    <tr><td>Monet</td><td>7B</td><td>0.5</td><td>27.5</td><td>22.5</td><td>18.0</td><td>30.0</td><td>80.0</td><td>37.0</td><td>30.8</td></tr>
    <tr><td>Mirage</td><td>8B</td><td>1.0</td><td>19.0</td><td>3.5</td><td>28.5</td><td>22.5</td><td>12.5</td><td>25.0</td><td>16.0</td></tr>
    <tr><td>VPT-Det</td><td>2B</td><td>8.0</td><td>28.0</td><td>9.5</td><td>13.5</td><td>21.0</td><td>79.5</td><td>39.0</td><td>28.4</td></tr>
    <tr><td colspan="10" align="center"><strong><em>Explicit Interleaved Reasoning ULMMs</em></strong></td></tr>
    <tr><td>Bagel-Zebra-CoT</td><td>14B</td><td>9.0</td><td>15.0</td><td>20.5</td><td>29.0</td><td>31.5</td><td><strong>88.5</strong></td><td>46.0</td><td>34.2</td></tr>
    <tr><td>ThinkMorph</td><td>14B</td><td>20.0</td><td>19.5</td><td>28.0</td><td>42.0</td><td>26.5</td><td>81.5</td><td>46.5</td><td>37.7</td></tr>
    <tr><td><strong>DeltaV</strong> <a href="https://huggingface.co/wpj20000/DeltaV-2B">[Weight]</a></td><td><strong>2B</strong></td><td><strong>50.0</strong></td><td><strong>42.0</strong></td><td><strong>66.0</strong></td><td>35.0</td><td>38.0</td><td>85.5</td><td><strong>56.5</strong></td><td><strong>53.3</strong></td></tr>
  </tbody>
</table>

### Zebra-CoT Leaderboard

**Public test split: 1,000 samples, 4 major categories × 250 (18 fine-grained tasks).**
Use the original `config` categories, not the shared image-directory categories.
Scores are final-answer accuracy (%); use `--benchmark zebracot` to evaluate.

<table>
  <thead>
    <tr><th>Model</th><th>#Param</th><th>2D</th><th>3D</th><th>Science</th><th>Strategy</th><th>Overall</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="7" align="center"><strong><em>Understanding-centric MLLMs</em></strong></td></tr>
    <tr><td>GPT-5.2</td><td>-</td><td>71.6</td><td>20.8</td><td>53.2</td><td>56.4</td><td>50.5</td></tr>
    <tr><td>Gemini-3.1-Pro</td><td>-</td><td>74.0</td><td>18.0</td><td>68.8</td><td>58.0</td><td>54.7</td></tr>
    <tr><td>Gemini-3.0-Flash</td><td>-</td><td>69.2</td><td>18.4</td><td>65.6</td><td>53.6</td><td>51.7</td></tr>
    <tr><td>Qwen3-VL</td><td>2B</td><td>42.8</td><td>10.4</td><td>14.8</td><td>4.8</td><td>18.2</td></tr>
    <tr><td>Qwen3-VL</td><td>8B</td><td>50.8</td><td>14.0</td><td><strong>41.2</strong></td><td>17.2</td><td>30.8</td></tr>
    <tr><td>InternVL3.5</td><td>2B</td><td>31.2</td><td>10.4</td><td>16.8</td><td>20.0</td><td>19.6</td></tr>
    <tr><td>InternVL3.5</td><td>8B</td><td>33.2</td><td>10.4</td><td>25.2</td><td>18.4</td><td>21.8</td></tr>
    <tr><td>Qwen2.5-VL</td><td>72B</td><td>43.2</td><td>18.0</td><td>25.2</td><td>28.4</td><td>28.7</td></tr>
    <tr><td colspan="7" align="center"><strong><em>General ULMMs</em></strong></td></tr>
    <tr><td>Chameleon</td><td>7B</td><td>19.6</td><td>3.2</td><td>6.4</td><td>11.2</td><td>10.1</td></tr>
    <tr><td>Anole</td><td>7B</td><td>14.0</td><td>2.0</td><td>5.6</td><td>10.4</td><td>8.0</td></tr>
    <tr><td>Janus-Pro</td><td>1B</td><td>31.2</td><td>4.8</td><td>4.8</td><td>18.0</td><td>14.7</td></tr>
    <tr><td>Janus-Pro</td><td>7B</td><td>34.0</td><td>9.2</td><td>8.8</td><td>22.4</td><td>18.6</td></tr>
    <tr><td>OmniGen2</td><td>7B</td><td>27.2</td><td>1.2</td><td>11.6</td><td>11.2</td><td>12.8</td></tr>
    <tr><td>Bagel</td><td>14B</td><td>44.0</td><td>10.4</td><td>32.4</td><td>14.4</td><td>25.3</td></tr>
    <tr><td>Emu3.5</td><td>34B</td><td>12.4</td><td>3.2</td><td>6.4</td><td>9.6</td><td>7.9</td></tr>
    <tr><td colspan="7" align="center"><strong><em>Latent Interleaved Reasoning Models</em></strong></td></tr>
    <tr><td>Monet</td><td>7B</td><td>52.0</td><td>12.4</td><td>15.6</td><td>23.2</td><td>25.8</td></tr>
    <tr><td>Mirage</td><td>8B</td><td>3.2</td><td>2.0</td><td>9.2</td><td>10.8</td><td>6.3</td></tr>
    <tr><td>VPT-Det</td><td>2B</td><td>38.4</td><td>1.6</td><td>6.0</td><td>22.4</td><td>17.1</td></tr>
    <tr><td colspan="7" align="center"><strong><em>Explicit Interleaved Reasoning ULMMs</em></strong></td></tr>
    <tr><td>Bagel-Zebra-CoT</td><td>14B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
    <tr><td>ThinkMorph</td><td>14B</td><td>47.2</td><td>11.2</td><td>24.4</td><td>18.0</td><td>25.2</td></tr>
    <tr><td><strong>DeltaV</strong> <a href="https://huggingface.co/wpj20000/DeltaV-2B">[Weight]</a></td><td><strong>2B</strong></td><td><strong>67.2</strong></td><td><strong>18.4</strong></td><td>25.2</td><td><strong>36.0</strong></td><td><strong>36.7</strong></td></tr>
  </tbody>
</table>

### External Multimodal Reasoning and Understanding Evaluation

<table>
  <thead>
    <tr><th>Model</th><th>#Param</th><th>VStar</th><th>EMMA</th><th>ChartQA</th><th>VisuLogic</th><th>MMBench</th><th>MME-P</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="8" align="center"><strong><em>Understanding-centric MLLMs</em></strong></td></tr>
    <tr><td>Qwen3-VL</td><td>2B</td><td>71.7</td><td>21.6</td><td>77.3</td><td>11.5</td><td>77.5</td><td>1481.6</td></tr>
    <tr><td>Qwen3-VL</td><td>8B</td><td>83.8</td><td>30.5</td><td>83.4</td><td>22.5</td><td>85.8</td><td>1729.0</td></tr>
    <tr><td>InternVL3.5</td><td>2B</td><td>68.1</td><td>10.1</td><td>80.8</td><td>26.0</td><td>78.2</td><td>1552.0</td></tr>
    <tr><td>InternVL3.5</td><td>8B</td><td>69.1</td><td>15.2</td><td>86.3</td><td>29.7</td><td>82.7</td><td>1687.6</td></tr>
    <tr><td colspan="8" align="center"><strong><em>General ULMMs</em></strong></td></tr>
    <tr><td>Chameleon</td><td>7B</td><td>32.5</td><td>8.6</td><td>4.0</td><td>4.5</td><td>6.5</td><td>573.4</td></tr>
    <tr><td>Anole</td><td>7B</td><td>34.0</td><td>6.7</td><td>3.8</td><td>3.7</td><td>5.8</td><td>510.8</td></tr>
    <tr><td>Janus-Pro</td><td>1B</td><td>43.5</td><td>19.2</td><td>37.9</td><td>25.0</td><td>60.2</td><td>1397.5</td></tr>
    <tr><td>Janus-Pro</td><td>7B</td><td>39.3</td><td>21.6</td><td>44.0</td><td>17.5</td><td>66.7</td><td>1509.4</td></tr>
    <tr><td>OmniGen2</td><td>7B</td><td>41.4</td><td>14.7</td><td>14.3</td><td>0.1</td><td>76.4</td><td>1588.1</td></tr>
    <tr><td>Bagel</td><td>14B</td><td>70.2</td><td>28.7</td><td>79.8</td><td>28.9</td><td>83.8</td><td>1664.7</td></tr>
    <tr><td>Emu3.5</td><td>34B</td><td>-</td><td>-</td><td>5.6</td><td>11.4</td><td>10.9</td><td>808.9</td></tr>
    <tr><td colspan="8" align="center"><strong><em>Latent Interleaved Reasoning Models</em></strong></td></tr>
    <tr><td>Monet</td><td>7B</td><td>75.9</td><td>22.0</td><td>52.0</td><td>10.6</td><td>71.9</td><td>1636.6</td></tr>
    <tr><td>Mirage</td><td>8B</td><td>13.6</td><td>14.0</td><td>2.8</td><td>0.4</td><td>12.1</td><td>549.3</td></tr>
    <tr><td>VPT-Det</td><td>2B</td><td>43.5</td><td>20.1</td><td>19.1</td><td>25.6</td><td>73.3</td><td>1516.5</td></tr>
    <tr><td colspan="8" align="center"><strong><em>Explicit Interleaved Reasoning ULMMs</em></strong></td></tr>
    <tr><td>Bagel-Zebra-CoT</td><td>14B</td><td>64.9</td><td>20.6</td><td>42.1</td><td>0.0</td><td>74.6</td><td>1647.0</td></tr>
    <tr><td>ThinkMorph</td><td>14B</td><td>64.4</td><td>22.4</td><td>85.0</td><td>6.5</td><td>78.0</td><td>1477.4</td></tr>
    <tr><td><strong>DeltaV</strong> <a href="https://huggingface.co/wpj20000/DeltaV-2B">[Weight]</a></td><td><strong>2B</strong></td><td>74.9</td><td>25.4</td><td>77.8</td><td>26.5</td><td>78.5</td><td>1525.5</td></tr>
  </tbody>
</table>

VStar, EMMA, ChartQA, and VisuLogic are grouped as multimodal reasoning benchmarks, while MMBench and MME-P are grouped as multimodal understanding benchmarks.

## Acknowledgements

We would like to thank [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and [VFMTok](https://github.com/CVMI-Lab/VFMTok) for providing base models and code, as well as their contributions to this field. We also thank [Zebra-CoT](https://huggingface.co/datasets/multimodal-reasoning-lab/Zebra-CoT) for providing a valuable interleaved multimodal reasoning dataset. We also thank everyone who contributed to this open-source effort. 

## Copyright

Please do not hesitate to share your valuable feedback—it is a key motivation that drives us to continuously improve our framework. **Note:** Our model is intended for academic research and non-commercial use only. If you are interested in a faster (smaller) or stronger model, please contact us at [ylliu@hust.edu.cn](mailto:ylliu@hust.edu.cn).
