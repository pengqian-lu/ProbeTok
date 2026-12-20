# ProbeTok: Real-Time Hallucination Detection in RAG with One Shared Probe Token

English | [中文](README_zh.md)

Official code, checkpoints, and benchmark datasets for the ICLR 2027 paper **ProbeTok: Real-Time Hallucination Detection in RAG with One Shared Probe Token**.

## 1. Overview and Variant Selection

Most hallucination detectors either wait for the full response before checking or run a separate detector model. ProbeTok turns a frozen LLM generator itself into a real-time sentence-level hallucination detector. After each generated sentence, ProbeTok feeds 1 shared learned probe token on top of the existing cache, reads a linear score from the probe hidden state, and immediately removes the probe entry so generation continues unchanged.

- **Works for both RAG and non-RAG generation**: Although the paper focuses primarily on RAG, the probe token mechanism does not depend on retrieved documents and works directly for both RAG (with retrieved documents) and closed-book non-RAG generation. On closed-book TriviaQA without retrieved documents, ProbeTok-sel statistically ties with the strongest document-free detectors (0.867 AUROC) while adding 25x to 38x less extra time, and this repository ships ready-to-use checkpoints for both settings.
- **Minimal overhead**: No extra detector model (0 GB extra VRAM), only 8,193 trainable parameters on Qwen3.5, Ministral-3, and Granite-4.2 (15,873 on Gemma-4 due to its 42x256 per-layer input embedding). On L40 GPUs, masked fused decoding adds 1.2% extra generation time (compared with 4.2% for a separate 1-token forward pass).
- **Choosing a variant**: The paper includes two ProbeTok variants, and this repository provides both:
  - **ProbeTok-sel (recommended default)**: Reads from a validation-selected intermediate layer, achieving higher accuracy and faster readout via layer truncation.
  - **ProbeTok-last**: Reads from the final transformer layer, included in the paper as the final-layer readout variant.
- **Checking closed-source models**: When you do not have access to a generator's hidden states (such as closed-source APIs), an open host LLM (for example Qwen3.5) can load its own ProbeTok checkpoint to score external responses, trailing same-model detection by 0.02 to 0.03 AUROC on average.

## 2. Installation and Hardware Requirements

All code, checkpoints, archived predictions, and benchmark datasets are bundled in this single repository, so cloning once gives you everything needed to run verification or inference.

```bash
git clone https://github.com/pengqian-lu/ProbeTok.git
cd ProbeTok
bash setup.sh
```

**Tested stack and compute expectations**:
- Tested on Python 3.10 with CUDA 12.4, PyTorch 2.5+, and Transformers 5.6+. If PyTorch is already installed in your active environment, pass `--skip-torch` to [setup.sh](setup.sh) (or `--skip-deps` to skip dependency installation completely).
- **CPU table reproduction (Level 1)**: CPU only, roughly 5 to 10 seconds.
- **Online inference and checkpoint re-scoring (Level 2)**: One GPU with at least 24 GB VRAM (half-precision 8B to 9B backbones take roughly 16 to 19 GB). Full test-split re-scoring takes roughly 2 to 5 minutes per condition.
- **From-scratch training (Level 3)**: One 40 GB or 48 GB GPU recommended (such as A100 or L40). With `--truncate-layers`, one Base condition (12 epochs) takes roughly 10 to 25 minutes and one Expanded condition takes roughly 40 to 90 minutes.

**Environment notes**:
- **Gated backbone weights**: Gemma-4-E4B-it and Ministral-3-8B-Instruct-2512 are gated repositories on Hugging Face. Accept their license terms and run `huggingface-cli login` before loading them for the first time.
- **Offline clusters**: Pass `--local-files-only` and point `PROBETOK_MODEL_PATH_<BACKBONE>` (for example `PROBETOK_MODEL_PATH_QWEN35`) to a local model snapshot directory.
- **Optional Qwen3.5 acceleration**: Install flash-linear-attention and triton to accelerate Gated-DeltaNet layers. If omitted, ProbeTok falls back automatically to the PyTorch implementation.

## 3. Quickstart: Using ProbeTok in Your Own System

### Scenario A: Real-Time Detection During Generation

Load a frozen backbone and a released ProbeTok-sel checkpoint to score each sentence online as it is generated. Use a RAG checkpoint such as [checkpoints/expanded_sel/rt-qwen35_i101.pt](checkpoints/expanded_sel/rt-qwen35_i101.pt) when retrieved documents are in the prompt, or a closed-book checkpoint such as [checkpoints/closedbook_sel/cb-qwen35_i101.pt](checkpoints/closedbook_sel/cb-qwen35_i101.pt) for non-RAG generation without documents:

```python
from probetok.backbones import get_backbone
from probetok.data import render_chat_prompt
from probetok.detector import load_checkpoint
from probetok.online import OnlineDetectorSession

# 1. Load the frozen generator and a ProbeTok-sel checkpoint (RAG example below, swap to cb-qwen35_i101.pt for non-RAG)
bundle = get_backbone("qwen35").load(device="cuda")
detector, _ = load_checkpoint("checkpoints/expanded_sel/rt-qwen35_i101.pt")
session = OnlineDetectorSession(bundle)

# 2. Format your prompt (retrieved documents and question for RAG, or a plain question for non-RAG) with the chat template
prompt = "Documents:\n...\n\nQuestion: ..."
prompt_text = render_chat_prompt(bundle.tokenizer, prompt)
prompt_ids = bundle.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"]

# 3. Generate and detect in real time (mode="fused" uses 1.2% overhead, mode="separate" is bit-for-bit exact)
out = session.generate_with_detection(
    prompt_ids,
    detector,
    mode="fused",
    max_new_tokens=256,
)

for sent in out["sentences"]:
    print(f"[logit={sent['logit']:+.3f} score={sent['prob']:.3f}] {sent['text']}")
```

**Interpreting scores and choosing a threshold**:
- **Without a validation set (scoring ad-hoc or external responses)**: use the continuous risk scores (`logit` or `prob`, higher means higher hallucination risk) without a hard yes/no cutoff, since no fixed threshold generalizes across unseen domains or risk tolerances (the paper evaluates threshold-free AUROC). By default `generate_with_detection` keeps `threshold=None` and sets `flagged=None`.
- **With a validation set for binary flagging**: tune a cutoff on your validation set (for example via `tune_threshold_max_f1(val_logits, val_labels)`) and pass `threshold=thr` to `generate_with_detection`.

```python
from probetok.metrics import tune_threshold_max_f1

thr, best_f1 = tune_threshold_max_f1(val_logits, val_labels)
out = session.generate_with_detection(prompt_ids, detector, mode="fused", threshold=thr)
```

### Scenario B: Scoring Responses from External or Closed-Source Models

To evaluate responses already produced by another model (such as a closed-source API), run an open host LLM with `probetok score`:

```bash
probetok score \
  --backbone qwen35 \
  --checkpoint checkpoints/expanded_sel/rt-qwen35_i101.pt \
  --data your_responses.jsonl \
  --split test \
  --out scored_predictions.jsonl
```

### Scenario C: Training on Your Own Data

In our training-size ablation, roughly 500 labeled responses per condition are enough for ProbeTok-sel to exceed external detectors pretrained on 15K samples. Prepare a JSONL file (optionally gzip-compressed) containing `train`, `val`, and `test` records in the following format:

```json
{
  "global_index": 0,
  "split": "train",
  "prompt": "Retrieved documents and user question (or a plain question for non-RAG)...",
  "response": "First generated sentence. Second generated sentence.",
  "sentences": [
    {"sent_index": 0, "text": "First generated sentence.", "start": 0, "end": 25, "y": 0},
    {"sent_index": 1, "text": "Second generated sentence.", "start": 26, "end": 52, "y": 1}
  ]
}
```

Here `start` and `end` are character offsets inside `response`, and `y` is 1 for hallucinated (unsupported in RAG, or factually incorrect in non-RAG) and 0 for non-hallucinated. Train a ProbeTok-sel detector with:

```bash
probetok train \
  --backbone ministral3 \
  --data your_data.jsonl \
  --variant sel \
  --truncate-layers \
  --out runs/custom_ministral3
```

## 4. Three-Level Paper Reproduction and Online Verification

All scripts default to the bundled [data/](data/) directory, so `--data-dir` is optional.

### Level 1: CPU Table Reproduction (5 to 10 Seconds, No GPU)

Recompute ProbeTok and internal Last-H tables across Tables 2, 3, 4, A3, A40, A42, A44, and A51 from archived per-sentence predictions. Pass `--label-key y_paper_v0` to match published numbers identically, or `--label-key y` to evaluate on the cleaned labels:

```bash
python scripts/reproduce_level1_tables.py --label-key y_paper_v0 --check-paper --per-condition
python scripts/reproduce_level1_tables.py --label-key y
```

### Level 2: GPU Checkpoint Re-Scoring

Reload released checkpoints on frozen LLM backbones and verify agreement with archived predictions (asserts finite logits, Pearson correlation at least 0.9999, full-split AUROC delta at most 0.0005, and truncated-layer vs full-forward difference at most 1e-3):

```bash
python scripts/reproduce_level2_score.py
```

### Level 3: From-Scratch Training (ProbeTok and Last-H Controls)

Train ProbeTok-sel (with packed 4D-masked batches and layer truncation) alongside the four internal Last-H controls. The `--dataset` flag accepts `ragtruth`, `triviaplus`, `expanded_ragtruth`, and `closedbook`, and `--sigma-emb paper` optionally switches from dynamic embedding std measurement to rounded Table A4 values:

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

**Full 18-condition reference results** (unmodified repository code, seed 58, `--truncate-layers`, default cleaned label `y`, run across all four backbones):

| Evaluation Set | From-Scratch Mean AUROC | Paper Table Reference (V0 Labels) | Notes |
| --- | :---: | :---: | --- |
| Base 8 conditions (ProbeTok-sel) | 0.806 | 0.790 | Cleaned boundary-projection labels raise AUROC |
| Expanded 8 conditions (ProbeTok-sel) | 0.836 | 0.828 | Expanded RAGTruth (4) plus Base TRIVIA+ (4) |
| Closed-book TriviaQA 4 conditions (ProbeTok-sel) | 0.870 | 0.867 | No retrieved documents |
| Base 8 conditions (Last-H selected layer) | 0.793 | 0.787 | Produced alongside via `--with-lasth` |

You can also invoke individual workflows through the unified `probetok` CLI (`probetok train`, `probetok score`, `probetok lasth`, and `probetok verify-online`).

### Online Equivalence and Local Latency Sanity Checks

```bash
# Verify greedy token equivalence and cache / Gated-DeltaNet restoration across all four backbones
python scripts/verify_online_decode.py

# Compare plain, separate, and masked fused replay latency (add --tracker for sentence splitter overhead)
python scripts/benchmark_latency.py --backbone ministral3 --limit 8
```

Note that [scripts/benchmark_latency.py](scripts/benchmark_latency.py) replays gold sentence ends without `lm_head` sampling as a quick local sanity check rather than an exact replica of the L40 full online-decoding measurement in Table A31.

## 5. Repository Layout and Methodological Notes

### Directory Overview

- **probetok**: Core Python package implementing the four frozen backbone loaders, 4D-masked packed training and layer truncation, masked fused online decoding and cache rollback (including Qwen3.5 Gated-DeltaNet state isolation and strictly causal delayed-boundary re-checking), pure-Python sentence splitter, focus-in-segment label projection, internal Last-H four-readout controls, and analytical 1-SE DeLong layer selection.
- **data**: Bundled benchmark dataset with 5 subsets (Base RAGTruth and TRIVIA+, Expanded RAGTruth train/val, closed-book TriviaQA, GPT-6 Astra blind test labels across 28,535 non-abstained sentences, and 71 human-audited sentences) plus [data/SHA256SUMS](data/SHA256SUMS). See [data/README.md](data/README.md) for schema and upstream dataset details.
- **checkpoints**: 96 released ProbeTok checkpoints covering Base, Expanded, and Closed-Book settings for both ProbeTok-last and ProbeTok-sel (3 seeds per condition), indexed by [checkpoints/MANIFEST.json](checkpoints/MANIFEST.json).
- **predictions**: 588 gzipped per-sentence logit archives covering ProbeTok-last, ProbeTok-sel, cross-generator transfer, cross-dataset OOD transfer, closed-book TriviaQA, multi-readout ablations, and internal Last-H controls, indexed by [predictions/MANIFEST.json](predictions/MANIFEST.json).
- **scripts**: 5 entry scripts covering Level-1 CPU table reproduction, Level-2 GPU re-scoring, Level-3 from-scratch training, online equivalence verification, and local latency benchmarking.
- **tests**: 6 CPU unit test files covering cache rollback, Qwen3.5 state isolation, delayed-boundary causality, default `threshold=None` behavior, 4D packed equivalence, sentence splitting, label projection, DeLong selection, plus full SHA-256 verification of all 96 checkpoints, 588 prediction archives, and 26 dataset files. Run `pytest tests/` to verify integrity.

### Key Methodological Notes

1. **Label versions (`y` vs `y_paper_v0`)**: Each Base sentence includes both `y` and `y_paper_v0`. Paper tables use `y_paper_v0`, whereas this repository defaults to cleaned `y` (correcting 455 boundary-projection artifacts: 322 train, 40 val, and 93 test). On GPT-6 Astra blind relabeling (28,535 non-abstained sentences out of 28,776 total test sentences, 24 responses abstained), agreement is 93.8% (26,768 agreed, Cohen's kappa 0.745) on cleaned `y` and 93.5% (26,681 agreed, Cohen's kappa 0.738) on `y_paper_v0`, with all main conclusions unchanged.
2. **Online mode numerics**: `mode="separate"` guarantees bit-for-bit identical greedy tokens and cache tensors after rollback (`atol=0`). `mode="fused"` keeps hidden-state and cache relative L2 difference within 2% across continuous multi-step generation on all four backbones, with rare FP16 GEMM-vs-GEMV near-tie flips possible when top-2 logits differ by roughly 0.03.
3. **Seeds and cross-table pairing**: Base ProbeTok-last uses seeds 7, 58, and 123, while Base ProbeTok-sel, Expanded, and Closed-Book variants use seeds 101, 102, and 103. In Tables 3 and 4 (Expanded ProbeTok-last mean 0.812), paper SD 0.006 corresponds to pairing TRIVIA+ seeds (58, 7, 123) with RAGTruth (101, 102, 103), while sorted pairing gives SD 0.009 (both are printed by [scripts/reproduce_level1_tables.py](scripts/reproduce_level1_tables.py)). In OOD transfer, Table A40 overall TRIVIA+ to RAGTruth ProbeTok-last (0.599) evaluates seeds 101 to 103, whereas Table A44 per-task breakdown (QA 0.684) reports seeds 7, 58, and 123 (vs 0.662 for seeds 101 to 103).

## 6. Reproducibility Scope and Licensing

| Paper Tables / Sections | Scope in This Repository |
| --- | --- |
| Table 2, Table 3, Table 4, Table A3, Table A4, Table A40, Table A42, Table A44, Table A51 (ProbeTok and Last-H rows) | Recomputable on CPU in 5 to 10 seconds via [scripts/reproduce_level1_tables.py](scripts/reproduce_level1_tables.py) |
| Base RAGTruth ProbeTok-last (seed 58) and ProbeTok-sel (seed 101) GPU scoring and truncation checks | Re-scorable on frozen LLMs via [scripts/reproduce_level2_score.py](scripts/reproduce_level2_score.py) |
| ProbeTok-sel training and internal Last-H four-readout training | Retrainable from scratch via [scripts/reproduce_level3_train.py](scripts/reproduce_level3_train.py) |
| External third-party detectors (Lettuce, MiniCheck, ReDeEP, LUMINA, TMSF, MVA, SIVR, SinkProbe, TSV) | Intentionally omitted from this repository |
| Exploratory sweeps, counterfactual edits, confident-hallucination analysis, data-fraction curve, prefix removal, and API annotation pipelines | Not bundled (archived predictions for multi-layer and mean-pooling ProbeTok are included) |

- **Code license**: MIT License (see [LICENSE](LICENSE)).
- **Data license**: Newly released model responses, splits, and sentence annotations under [data/](data/) are distributed under CC-BY-4.0, subject to upstream RAGTruth (MIT), TriviaQA (Apache-2.0), TRIVIA+ source licenses, and the respective model terms of use.
