# StructCoT / Zebra-CoT benchmark evaluation

Evaluate **any model's predictions**, not just DeltaV. Scoring uses the public test
questions and `gt` reference answers in the dataset's test JSONs and a text-only LLM judge.
It measures final-answer accuracy, **not generated-image quality**.

| Benchmark | Public test file in `wpj2003/StructCoT` | Samples | Categories |
| --- | --- | ---: | --- |
| StructCoT | `test/structcot_test.json` | 1,400 | 7 major categories, 200 each |
| Zebra-CoT | `test/zebracot_test.json` | 1,000 | 4 major categories, 250 each; 18 fine-grained tasks |

The StructCoT test split excludes Zebra-CoT samples. The two scores are reported
separately. Download the dataset from [ModelScope](https://www.modelscope.cn/datasets/wpj2003/StructCoT).

## 1. Choose your workflow

- **Already have predictions?** Download the corresponding test JSON below. Scoring
  needs this repository, Python **3.10+**, that JSON, your predictions, and a judge API key.
  It uses the Python standard library: no `pip install -r requirements.txt`, GPU,
  PyTorch, DeltaV weights, test images, or training data are required.
- **Need to run inference first?** Download only the public **test JSONs and test
  image archive** below. Use your own model, or the DeltaV example. Do not download
  `train/` or `dist_train/` for evaluation.

Run repository commands from the code repository root, unless stated otherwise.

## 2. Download only the evaluation data

Install the ModelScope downloader in the environment used for data preparation:

```bash
pip install modelscope
export DATASET_ROOT="$PWD/datasets/StructCoT"

python -m modelscope.cli.cli download \
  --dataset wpj2003/StructCoT \
  test/structcot_test.json \
  test/zebracot_test.json \
  --local_dir "$DATASET_ROOT"
```

These JSONs contain `gt` (the final reference answer) and `major_category` alongside
the existing questions and reasoning. For scoring only, download the JSON for the
benchmark you use and continue at [prediction format](#3-prediction-format).

For inference, also download the shared test image archive:

```bash
python -m modelscope.cli.cli download \
  --dataset wpj2003/StructCoT \
  dist_test/StructCoT_test_images.tar \
  --local_dir "$DATASET_ROOT"
```

The commands explicitly select the required files. Do not omit the filenames: an
unfiltered dataset download may also fetch the much larger training release.
The single test image archive serves both test splits. Even when evaluating only
StructCoT, no training image archive is needed.

Extract from the **dataset root**, not from inside `dist_test/`:

```bash
tar -xf "$DATASET_ROOT/dist_test/StructCoT_test_images.tar" -C "$DATASET_ROOT"
```

Expected layout:

```text
datasets/StructCoT/
  test/structcot_test.json
  test/zebracot_test.json
  dist_test/StructCoT_test_images.tar
  images_test/<major category>/<task>/...
```

Keep space for both the archive and extracted images. The archive already contains
the `images_test/` prefix, matching paths in both test JSONs.

If your installed CLI does not recognize the download syntax, inspect
`python -m modelscope.cli.cli download --help` and the dataset page's download
instructions. You can also download these same three files from the dataset's
file browser and preserve the directory layout. Do **not** fall back to downloading
the entire dataset.

For this public dataset, first try the download without a token. If ModelScope
requires authentication for your account/environment, follow its download/login
instructions. A **ModelScope token is not a judge API key**; do not share
or commit either credential. The `upload` commands used by dataset maintainers
are not needed by benchmark users.

### Prepare DeltaV inference inputs

The public test files have relative image paths and do not include explicit IDs.
This helper validates the test fields, adds IDs from array positions, checks extracted
images, and resolves image paths without modifying the downloaded files:

```bash
python tools/eval/prepare_inputs.py \
  --benchmark structcot --dataset_root "$DATASET_ROOT" \
  --output outputs/structcot_test_absolute.json

MODEL_PATH=weights/deltav_2b \
JSON_PATH="$PWD/outputs/structcot_test_absolute.json" \
EXP_NAME=deltav_structcot \
bash scripts/deltav/infer_deltav.sh
```

Install DeltaV's inference environment and download its weights according to
[INSTALL.md](../INSTALL.md) before running inference. Output:
`test_json/deltav_structcot/image_output.json`. Score this file, **not** the
`image_output_extracted.json` convenience output.

For Zebra-CoT, use `--benchmark zebracot`, an output such as
`outputs/zebracot_test_absolute.json`, and `EXP_NAME=deltav_zebracot`.
Leave `VIS_ARGS` unset for the normal merged-JSON workflow. Other models can read
the public test JSON directly; retain the **test-array index** as each
prediction's ID. Only feed the model the question and input images, not the
reference `gt`, `output_text`, or `output_image` fields.

The tiny `data/*_infer_sample.json` examples are for inference smoke checks, not
complete benchmark submissions. Do not use their local row numbers as public IDs.

## 3. Prediction format

You provide **only model outputs**. Questions, ground truth, and categories come
from the test JSON under `--dataset_root`; no generated images or reference answers need
to be submitted.

### Recommended: ID + prediction (JSON or JSONL)

```json
[
  {"id": 0, "prediction": "My reasoning... Final Answer: 17."},
  {"id": 1, "prediction": "The answer is C."}
]
```

This is a **two-record format example**, not a complete submission. Supply all
1,400/1,000 records for a full score. `prediction` can be the final answer or the
full model response. `null` or an empty string counts as an incorrect answer.

- `id` is the **zero-based index in the published test JSON array**.
  Integers and digit strings such as `"000001"` are accepted.
- Rows with IDs can be shuffled. For distributed inference, preserve IDs before
  sharding; do not renumber each shard or a filtered subset.
- Duplicate IDs, out-of-range IDs, and non-text predictions are rejected before
  any API calls.

### No IDs: a full, ordered list of output strings

```json
["First sample's response", "Second sample's response"]
```

Again, expand this example to the **entire** test set in its original order.
The evaluator uses array positions as IDs. It cannot detect reordered plain text:
if results may be shuffled or incomplete, use explicit IDs instead.

### Existing DeltaV output

`image_output.json` is accepted directly through `model_output_text`.
The evaluator uses `id`, then `_global_idx`, then `sample_NNNNNN.png` output names
when available; otherwise only a full ordered file is accepted. The preparation
helper's explicit public IDs take priority over run-local indices. Supplied
question/input-image metadata is checked against the test JSON. Do not submit
both `prediction` and `model_output_text` in the same record.

## 4. Obtain and configure a judge API key

Use **GPT-4o-mini** through a chat-completions API. Set the provider’s API key and base URL; the URL stops before `/chat/completions`.

```bash
read -rsp "Judge API key: " JUDGE_API_KEY
echo
export JUDGE_API_KEY
export JUDGE_BASE_URL="https://api.openai.com/v1"
export JUDGE_MODEL="gpt-4o-mini"
```

`OPENAI_API_KEY` and `OPENAI_BASE_URL` are also accepted. Command-line `--base_url` and `--judge_model` override the defaults. Requests use temperature 0.

Both benchmarks first extract the final answer using rules; when no rule matches, the evaluator calls the extraction API. If extraction fails, the full response is passed to the judge. A successful extraction of `Z` is retained. Empty model responses are Incorrect without API calls. Every nonempty response is judged with the same protocol, including numerical equivalence and valid alternative action plans.

Scoring sends questions, model responses and reference answers to the configured API. A response can require both an extraction request and a judging request.

## 5. Score predictions

Validate the format and alignment **without a key, API calls, or output writes**:

```bash
python tools/eval/evaluate.py \
  --dataset_root "$DATASET_ROOT" \
  --benchmark structcot --predictions predictions.json \
  --output_dir outputs/my_model_structcot --validate_only
```

Run a full evaluation:

```bash
python tools/eval/evaluate.py \
  --dataset_root "$DATASET_ROOT" \
  --benchmark structcot --predictions predictions.json \
  --output_dir outputs/my_model_structcot --model_name "My model"
```

For Zebra-CoT, change `--benchmark` to `zebracot` and use a separate output
directory. Existing DeltaV-style launch commands also work:

```bash
INPUT_FILE=./test_json/deltav_structcot/image_output.json \
bash tools/eval/score_struct.sh --dataset_root "$DATASET_ROOT" --model_name DeltaV-2B

INPUT_FILE=./test_json/deltav_zebracot/image_output.json \
bash tools/eval/score_zebra.sh --dataset_root "$DATASET_ROOT" --model_name DeltaV-2B
```

The wrappers accept `INPUT_FILE`, `OUT_DIR`, `JUDGE_MODEL`, and `MAX_WORKERS`;
extra CLI arguments are forwarded to the unified evaluator. The test JSON supplies questions, answers and categories.

For a small check, submit records with their test IDs and add `--allow_partial`. The report lists coverage, pending samples and errors. Overall accuracy is available only after the full benchmark completes without errors. Use `--validate_only` to check inputs without API calls.

### Resume and errors

- Re-run the identical command to resume extraction and grading. Output records
  are flushed as they complete. Use one output directory per benchmark/model run.
- Predictions, test JSON, evaluator/protocol, judge, and run settings are fingerprinted.
  Changing them requires a new output directory or explicit `--reset_progress`,
  which removes previous results and progress. The key itself is not persisted,
  so a replacement key for the same service can resume a run.
- Default concurrency is 8, timeout is 60 seconds, and maximum attempts per API request is 2. Configure `--max_workers`, `--timeout` and `--max_attempts` as needed.
- Empty, truncated and invalid judge replies are retried within that limit. The accepted labels are complete `Correct` or `Incorrect` responses, case-insensitive, with an optional final period.
- Final judging failures are recorded as `Error`; unfinished samples remain pending. Neither is counted as Incorrect. Resume retries Error entries and continues pending work. Authentication failures stop the run and preserve progress.
- Concurrent writes to one output directory are refused. After an unclean kill,
  remove `.eval.lock` only after confirming that no scorer still uses that directory.
- `unset JUDGE_API_KEY` when finished. Keys and raw HTTP error bodies are not
  written to evaluation logs or metadata.

## 6. Results and leaderboard protocol

Each output directory contains:

| File | Contents |
| --- | --- |
| `run.json` | Benchmark, prediction/test/evaluator/protocol hashes, model and judge configuration |
| `progress.jsonl` | Resumable per-sample extraction and grading records |
| `results.json` | Metadata, `summary`, `category_summary`, and per-sample `results` |
| `leaderboard.md` | Markdown table in README column order, with a partial-run warning if applicable |

Accuracy in JSON is a fraction in `[0, 1]`; the table displays percentages rounded to one decimal place. **Overall = correct answers / test samples**, reported only when all samples are completed and no Error remains. Otherwise `accuracy` is `null`, and `errors` and `pending` are reported separately. A category score is available when that category is complete without errors.

### README category mapping

| Benchmark | README column | Dataset major category |
| --- | --- | --- |
| StructCoT | Strategy Planning | Strategic Game and Planning |
| StructCoT | Spatial Planning | Spatial Perception and Embodied Planning |
| StructCoT | Logic | Logical and Abstract Reasoning |
| StructCoT | Math | Mathematical and Algorithmic Reasoning |
| StructCoT | Science | Natural Science and Domain-Specific Reasoning |
| StructCoT | Visual Search | Visual Search |
| StructCoT | Jigsaw Restoration | Image Restoration and Jigsaw Reasoning |
| Zebra-CoT | 2D | 2D Visual Reasoning |
| Zebra-CoT | 3D | 3D Visual Reasoning |
| Zebra-CoT | Science | Scientific Reasoning |
| Zebra-CoT | Strategy | Visual Logic & Strategic Games |

For Zebra-CoT, `major_category` matches the original `config` prefix, rather than
the seven-category image-directory layout shared by the dataset release.

External understanding benchmarks use [VLMEvalKit](eval_vlmevalkit.md).

The evaluator checks the test count, required fields, categories, and prediction IDs before making API requests.
