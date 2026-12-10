# personalDataRedaction

This project explores personal-data redaction using Qwen/Qwen2.5-0.5B-Instruct
and LoRA fine-tuning on the AI4Privacy PII-Masking-200k dataset.

## Project 3: Personal-data redaction with LoRA

This project compares four configurations on one fixed, held-out test set:

1. Qwen2.5-0.5B-Instruct, direct redaction.
2. The same base checkpoint, JSON span extraction followed by deterministic Python redaction.
3. Standard LoRA fine-tuning for direct redaction.
4. Standard LoRA fine-tuning for span extraction followed by the same Python redactor.

The training path uses `peft.LoraConfig` and full-precision model loading. It does
not use QLoRA, quantization, or `bitsandbytes`.

## Dataset and schema

The loader uses the existing local clone. By default it checks the project root
and then `pii-masking-200k/` for the four `*_pii_*.jsonl` files. Set
`PII_DATASET_PATH` or pass `--dataset-path` to use another local directory. It
does not clone or download the dataset.

The files contain `source_text`, `target_text`, and `privacy_mask`. Each mask
entry supplies `value`, `label`, `start`, and `end`; offsets are checked against
the source text and interpreted as zero-based Python character offsets with an
exclusive end. The loader maps these to `text`, `redacted_text`, and span
objects with `text`, `category`, `start`, and `end`. The dataset also contains
language, ID, and tokenizer-specific metadata, which are not used as model
targets. Exact duplicate inputs are deduplicated before
splitting; conflicting annotations for a duplicate fail fast instead of
allowing that input to leak between splits.

## Project layout

```text
src/pii_redaction/
  config.py       Defaults and experiment settings
  data.py         Local JSONL loading, reproducible splits, manifests
  prompts.py      Shared direct-redaction and span-extraction prompts
  redaction.py    JSON validation and deterministic span removal
  metrics.py      Redaction, span, leakage, and preservation metrics
  modeling.py     Standard LoRA training, inference loading, run metadata
scripts/
  prepare_splits.py
  train_lora.py
  evaluate.py
tests/
  test_redaction.py
data/splits/       Generated splits and manifest (gitignored)
outputs/           Adapters, metadata, predictions, and metrics (gitignored)
```

## Setup and exact run instructions

Run from the project root with Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
export PYTHONPATH=src
```

Prepare data once. Defaults use seed 42, reserve 10% for test and 10% for
validation, and then select 300 train, 200 validation, and 300 test examples.
The same generated `data/splits/test.jsonl` is used for all four configurations.
Set the counts higher (or use `0` to keep the corresponding full split) to scale
the experiment:

```bash
python scripts/prepare_splits.py \
  --dataset-path . \
  --seed 42 --train-size 300 --validation-size 200 --test-size 300
```

Train the direct-redaction adapter and the JSON-span adapter separately:

```bash
python scripts/train_lora.py --mode direct
python scripts/train_lora.py --mode spans
```

The defaults are checkpoint `Qwen/Qwen2.5-0.5B-Instruct`, LoRA
`r=8`, `lora_alpha=16`, `lora_dropout=0.05`,
`target_modules=q_proj,k_proj,v_proj,o_proj`, learning rate `2e-4`, batch size
1, gradient accumulation 8, one epoch, seed 42, and max sequence length 1024.
All can be overridden on the training command; for example:

```bash
python scripts/train_lora.py --mode direct --lora-r 16 --lora-alpha 32 \
  --lora-dropout 0.05 --target-modules q_proj,k_proj,v_proj,o_proj \
  --learning-rate 1e-4 --batch-size 2 --gradient-accumulation-steps 4 \
  --epochs 2 --seed 42
```

Evaluate the two base-model methods and both LoRA methods:

```bash
python scripts/evaluate.py
```

The evaluator checks that both adapters exist, uses exactly the persisted test
split for each configuration, and runs deterministic generation. To explicitly
select paths or cap a smoke evaluation:

```bash
python scripts/evaluate.py \
  --adapter-direct outputs/lora_direct/adapter \
  --adapter-spans outputs/lora_spans/adapter \
  --max-examples 10
```

Do not regenerate splits between training and evaluation. To reproduce a run,
retain `data/splits/manifest.json`, the three split files, each adapter, and its
`run_metadata.json`. The manifest includes the exact IDs in each split; the
training metadata records base checkpoint, LoRA/training settings, seed,
duration, device, processor, CPU count, accelerator, and RAM when `psutil` can
read it.

## Results and report appendix

`outputs/evaluation/comparison.csv` is the summary comparison table;
`summary.json` also records the exact evaluated test IDs. `predictions.jsonl`
contains up to 20 examples, and `failures.jsonl` stores cases with imperfect
redaction character F1, leaked gold spans, imperfect span extraction, or
invalid span structure/offsets. These generated
files may contain the dataset's synthetic PII values; keep them local and do
not publish them without reviewing the project's data-use requirements.

The table reports:

- Redaction precision, recall, and F1 at the input-character level. A character
  is a true positive when a gold PII character is removed/replaced, a false
  positive when a non-PII input character is removed/replaced, and a false
  negative when a PII character remains.
- PII span leakage rate and span redacted recall, based on whether each gold
  span's exact value remains in the output.
- Non-PII character preservation, comparing the original non-PII projection
  with model output via `SequenceMatcher` similarity.
- For span configurations, exact `text`/`category`/offset precision, recall,
  F1, JSON parse validity, and bounds/text-offset validity. Invalid predicted
  spans are not passed to the redaction script.

For a report appendix, copy the exact commands above plus values from
`outputs/lora_direct/run_metadata.json` and
`outputs/lora_spans/run_metadata.json`. Include each recorded base model name,
adapter path, LoRA hyperparameters, sample/split sizes, training durations,
device/hardware metadata, and the evaluation test count/IDs from
`outputs/evaluation/summary.json`. Results are intentionally generated by the
experiment rather than presented as precomputed numbers.

## Validation

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
