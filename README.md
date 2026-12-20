# ProbeTok: Real-Time Hallucination Detection in RAG with One Shared Probe Token

English | [中文](README_zh.md)

Official code, checkpoints, and datasets for the ICLR 2027 paper **ProbeTok: Real-Time Hallucination Detection in RAG with One Shared Probe Token**.

## 1. Overview

Most hallucination detectors either wait for the full response or run a separate detector model. ProbeTok turns a frozen LLM generator into a real-time sentence-level hallucination detector by appending a single learned probe token after each sentence, reading a linear score, and removing the probe from the cache so generation is unchanged.

- **RAG and non-RAG**: Works both with retrieved documents (RAG) and without them (closed-book generation), with checkpoints included for both.
- **Low overhead**: No extra detector model (0 GB for an additional LM), 8K–16K trainable parameters, and 1.2% extra generation time on L40 GPUs.
- **Two variants**: **ProbeTok-sel** (default, intermediate readout layer, higher accuracy and faster offline scoring and training) and **ProbeTok-last** (final readout layer).
- **Closed-source models**: An open host LLM (e.g., Qwen3.5) with its ProbeTok checkpoint can score responses from any external model without access to its hidden states.

## 2. Installation

```bash
git clone https://github.com/pengqian-lu/ProbeTok.git
cd ProbeTok
bash setup.sh
```

- **Environment**: Tested on Python 3.10, CUDA 12.4, PyTorch 2.5+, and Transformers 5.6+. If PyTorch is already installed, run `bash setup.sh --skip-torch` to avoid reinstalling it.
- **CPU table check (Level 1)**: CPU only, ~5–10 seconds.
- **Inference and re-scoring (Level 2)**: One GPU with >= 24 GB VRAM.
- **From-scratch training (Level 3)**: One 40–48 GB GPU recommended.
- **Model download access**: Gemma-4-E4B-it and Ministral-3-8B-Instruct-2512 require accepting their license on Hugging Face and logging in with `hf auth login`.
- **Using local models**: If your machine has no internet access or you already downloaded the model weights locally, set `PROBETOK_MODEL_PATH_QWEN35` (or the corresponding variable for other models) to your local model folder and pass `--local-files-only`.
- **Optional Qwen3.5 speedup**: Install flash-linear-attention and triton if desired, otherwise ProbeTok falls back automatically to PyTorch.

## 3. Quickstart

### Scenario A: Real-Time Detection During Generation

Use a RAG checkpoint such as [checkpoints/expanded_sel/rt-qwen35_i101.pt](checkpoints/expanded_sel/rt-qwen35_i101.pt) when retrieved documents are in the prompt, or a closed-book checkpoint such as [checkpoints/closedbook_sel/cb-qwen35_i101.pt](checkpoints/closedbook_sel/cb-qwen35_i101.pt) for non-RAG generation:

```python
from probetok.backbones import get_backbone
from probetok.data import render_chat_prompt
from probetok.detector import load_checkpoint
from probetok.online import OnlineDetectorSession

# 1. Load generator and ProbeTok-sel checkpoint (swap to cb-qwen35_i101.pt for non-RAG)
bundle = get_backbone("qwen35").load(device="cuda")
detector, _ = load_checkpoint("checkpoints/expanded_sel/rt-qwen35_i101.pt")
session = OnlineDetectorSession(bundle)

# 2. Format prompt with the backbone chat template
prompt = "Documents:\n...\n\nQuestion: ..."
prompt_text = render_chat_prompt(bundle.tokenizer, prompt)
prompt_ids = bundle.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"]

# 3. Generate and detect in real time
out = session.generate_with_detection(prompt_ids, detector, mode="fused", max_new_tokens=256)

for sent in out["sentences"]:
    print(f"[logit={sent['logit']:+.3f} prob={sent['prob']:.3f}] {sent['text']}")
```

- **Without a validation set**: Use the continuous scores (`logit` or uncalibrated sigmoid score `prob`, higher means higher hallucination risk). By default `generate_with_detection` keeps `threshold=None` and sets `flagged=None`.
- **With a validation set**: Tune a cutoff (e.g., via `tune_threshold_max_f1(val_logits, val_labels)`) and pass `threshold=thr`:

```python
from probetok.metrics import tune_threshold_max_f1

thr, best_f1 = tune_threshold_max_f1(val_logits, val_labels)
out = session.generate_with_detection(prompt_ids, detector, mode="fused", threshold=thr)
```

- **Decoding**: The built-in online loop uses greedy decoding, and non-greedy sampling has not been tested.

### Scenario B: Scoring External or Closed-Source Responses

External or closed-source model responses are scored with **ProbeTok-sel** on an open host LLM (for example, [checkpoints/expanded_sel/rt-qwen35_i101.pt](checkpoints/expanded_sel/rt-qwen35_i101.pt) for RAG). No labels or pre-split sentences are needed: each response is split automatically and the forward pass stops at the selected readout layer by default.

```python
from probetok import load_checkpoint, score_response
from probetok.backbones import get_backbone

bundle = get_backbone("qwen35").load(device="cuda")
detector, _ = load_checkpoint("checkpoints/expanded_sel/rt-qwen35_i101.pt")
out = score_response(bundle, detector, prompt="...", response="...")
for sent in out["sentences"]:
    print(f"[logit={sent['logit']:+.3f} prob={sent['prob']:.3f}] {sent['text']}")
```

For batch JSONL scoring, each line only needs `prompt` and `response`, and `--split all` scores every line regardless of any `split` field:

```bash
probetok score \
  --backbone qwen35 \
  --checkpoint checkpoints/expanded_sel/rt-qwen35_i101.pt \
  --data your_responses.jsonl \
  --split all \
  --out scored_predictions.jsonl
```

- **Sentence splitting on new datasets**: ProbeTok probes at each sentence boundary, so splitting accuracy directly affects detection quality. The built-in splitter ([probetok/splitter.py](probetok/splitter.py)) targets standard English prose (common abbreviations, decimals, and line-leading lists). Before applying ProbeTok to datasets with different formatting (such as non-English text, inline numbering, code, or tables), adapt the splitting rules or pass pre-split `sentences` in your JSONL input so every check lands on a clean sentence boundary.
- **In-domain vs. out-of-domain**: The released RAG checkpoints work well out of the box on standard English RAG responses. For new domains, non-RAG tasks, or specialized output formats, we recommend training a dedicated ProbeTok detector on roughly 500 labeled responses from your domain (Scenario C).

### Scenario C: Training on Your Own Data

Roughly 500 labeled responses are enough to train a strong detector. Prepare a JSONL file with `train`, `val`, and `test` splits:

```json
{
  "global_index": 0,
  "split": "train",
  "prompt": "Retrieved documents and question (or a plain question for non-RAG)...",
  "response": "First generated sentence. Second generated sentence.",
  "sentences": [
    {"sent_index": 0, "text": "First generated sentence.", "start": 0, "end": 25, "y": 0},
    {"sent_index": 1, "text": "Second generated sentence.", "start": 26, "end": 52, "y": 1}
  ]
}
```

Here `start` and `end` are character offsets in `response`, and `y` is 1 for hallucinated (unsupported in RAG, or factually incorrect in non-RAG) and 0 otherwise.

```bash
probetok train --backbone ministral3 --data your_data.jsonl --variant sel --truncate-layers --out runs/custom
```

The best validation checkpoint is saved automatically to runs/custom/ckpt_best.pt.

## 4. Reproducing Paper Results

All scripts default to the bundled [data/](data/) directory, so `--data-dir` is optional.

### Level 1: CPU Tables (5–10 s)

Recomputes core ProbeTok and internal Last-H AUROC tables from archived logits and checks 35 published quantities. Pass `--label-key y_paper_v0` to match published numbers exactly, or `--label-key y` for the fixed default labels:

```bash
python scripts/reproduce_level1_tables.py --label-key y_paper_v0 --check-paper --per-condition
python scripts/reproduce_level1_tables.py --label-key y
```

### Level 2: GPU Checkpoint Re-Scoring

Re-score 8 Base RAGTruth checkpoints across all four backbones and verify numerical agreement with archived predictions:

```bash
python scripts/reproduce_level2_score.py
```

### Level 3: From-Scratch Training

Supports `--dataset` values `ragtruth`, `triviaplus`, `expanded_ragtruth`, and `closedbook`:

```bash
python scripts/reproduce_level3_train.py \
  --backbone ministral3 \
  --dataset ragtruth \
  --label-key y \
  --truncate-layers \
  --with-lasth \
  --lasth-scan-layers \
  --out runs/ministral3_rt
```

| Evaluation Set | Independent Retraining (default settings) | Paper 3-Seed Reference |
| --- | :---: | :---: |
| Base 8 conditions (ProbeTok-sel) | 0.806 | 0.790 |
| Expanded 8 conditions (ProbeTok-sel) | 0.836 | 0.828 |
| Closed-book TriviaQA 4 conditions (ProbeTok-sel) | 0.870 | 0.867 |
| Base 8 conditions (Last-H selected layer) | 0.793 | 0.787 |

Independent retraining uses default seed 58 and default `y` labels, so small differences from the 3-seed paper reference reflect both seed variation and label fixes on the Base benchmark.

### Online Equivalence and Latency

```bash
# Verify greedy decoding equivalence and cache restoration across all four backbones
python scripts/verify_online_decode.py

# Measure local replay latency across plain, separate, and fused modes
python scripts/benchmark_latency.py --backbone ministral3 --limit 8
```

## 5. Layout, Notes, and License

- **probetok**: Core package (four LLM backbones, training, real-time online detection with cache rollback, sentence splitter, and Last-H controls).
- **data**: Bundled datasets (Base RAGTruth/TRIVIA+, Expanded RAGTruth, closed-book TriviaQA, GPT-6 Astra blind test labels, human audit) with [data/README.md](data/README.md) and [data/SHA256SUMS](data/SHA256SUMS).
- **checkpoints**: 96 checkpoints across Base, Expanded, and Closed-Book settings ([checkpoints/MANIFEST.json](checkpoints/MANIFEST.json)).
- **predictions**: 588 gzipped sentence-level logit archives ([predictions/MANIFEST.json](predictions/MANIFEST.json)).
- **scripts**: Reproduction, online verification, and latency scripts.
- **tests**: CPU unit tests including SHA-256 checks for all weights, predictions, and data (`pytest tests/`).

**Notes**:
- **Label versions**: The default label field `y` fixes a small number of labeling issues in the original dataset, which slightly improves performance. To reproduce the exact numbers reported in the paper, pass `--label-key y_paper_v0`.
- **Not included**: External third-party detectors (Lettuce, MiniCheck, ReDeEP, LUMINA, TMSF, MVA, SIVR, SinkProbe, TSV) and exploratory or annotation scripts are omitted.

**License**: Code is released under MIT ([LICENSE](LICENSE)). Newly released responses, splits, annotations, checkpoints, and archived predictions are released under CC-BY-4.0, subject to upstream dataset and model licenses.
