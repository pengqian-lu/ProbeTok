# ProbeTok：用单个共享探针 Token 实现 RAG 实时幻觉检测

[English](README.md) | 中文

ICLR 2027 论文 **ProbeTok: Real-Time Hallucination Detection in RAG with One Shared Probe Token** 的官方代码、权重与数据集仓库。

## 1. 概述

本仓库聚焦幻觉检测任务，尤其是检索增强生成（RAG）场景下的幻觉检测。具体来说，核心问题是判断一个生成器（LLM）生成的回答中是否包含幻觉。

现有的幻觉检测器主要有两大问题：

1. **事后检测（Post-hoc）**：这类方法需要等生成器把整个回答全部生成完之后，再去检测是否存在幻觉。事后检测耗时较长，效率较低。
2. **需要额外的 LLM 作为裁判（Need an extra LLM as judge）**：这类方法需要部署一个额外的独立 LLM 作为检测器。运行第二个模型会带来明显的 GPU 显存和耗时开销，资源要求较高。

**ProbeTok** 的核心思路是直接把生成器本身变成幻觉检测器。在生成器每生成完一个句子之后，ProbeTok 会追加一个事先学习好的探针 token，走一遍前向传播，读出特定层的隐藏状态并输入一个线性分类器，从而判断这个句子是否包含幻觉。

这样做所需的额外参数量非常少，大约只需 8K 到 16K，同时效率极高。在 L40 GPU 上实测，无需加载任何额外检测模型，仅增加约 1.2% 的生成耗时。

这种方法同样可以用于检测闭源模型的幻觉。只需以一个开源 LLM（例如 Qwen3.5）作为宿主，将另一个模型生成的回答加载进来做 teacher forcing，再逐句运行 ProbeTok，即可判断每个句子是否包含幻觉。根据我们的实测，这一用法在 RAG 场景下效果较好。

## 2. 安装

```bash
git clone https://github.com/pengqian-lu/ProbeTok.git
cd ProbeTok
bash setup.sh
```

- **环境**：已在 Python 3.10、CUDA 12.4、PyTorch 2.5+ 与 Transformers 5.6+ 下测试。如果环境里已经装过 PyTorch，改跑 `bash setup.sh --skip-torch`，避免重复安装。
- **CPU 表格核验（1 级）**：仅需 CPU，约 5–10 秒。
- **推理与重打分（2 级）**：单卡 >= 24 GB 显存。
- **从零训练（3 级）**：推荐单卡 40–48 GB 显存。
- **模型下载权限**：下载 Gemma-4-E4B-it 与 Ministral-3-8B-Instruct-2512 前，需先在 Hugging Face 页面同意协议并执行 `hf auth login` 登录。
- **使用本地已下载的模型**：如果机器无法联网或本地已经下好模型权重，把环境变量 `PROBETOK_MODEL_PATH_QWEN35`（其他模型同理）指向本地模型目录，并在运行脚本时加上 `--local-files-only`。
- **可选 Qwen3.5 加速**：按需安装 flash-linear-attention 与 triton，未安装时自动回退到 PyTorch。

## 3. 快速上手

### 场景 A：生成过程中实时检测

提示词含检索文档时使用 RAG 权重（如 [checkpoints/expanded_sel/rt-qwen35_i101.pt](checkpoints/expanded_sel/rt-qwen35_i101.pt)），无文档的非 RAG 生成使用闭卷权重（如 [checkpoints/closedbook_sel/cb-qwen35_i101.pt](checkpoints/closedbook_sel/cb-qwen35_i101.pt)）：

```python
from probetok.backbones import get_backbone
from probetok.data import render_chat_prompt
from probetok.detector import load_checkpoint
from probetok.online import OnlineDetectorSession

# 1. 加载生成器与 ProbeTok-sel 权重（非 RAG 请替换为 cb-qwen35_i101.pt）
bundle = get_backbone("qwen35").load(device="cuda")
detector, _ = load_checkpoint("checkpoints/expanded_sel/rt-qwen35_i101.pt")
session = OnlineDetectorSession(bundle)

# 2. 用主干对话模板格式化提示词
prompt = "Documents:\n...\n\nQuestion: ..."
prompt_text = render_chat_prompt(bundle.tokenizer, prompt)
prompt_ids = bundle.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"]

# 3. 实时生成并检测
out = session.generate_with_detection(prompt_ids, detector, mode="fused", max_new_tokens=256)

for sent in out["sentences"]:
    print(f"[logit={sent['logit']:+.3f} prob={sent['prob']:.3f}] {sent['text']}")
```

- **没有验证集时**：直接使用连续风险分（`logit` 或未校准的 sigmoid 分数 `prob`，越高越像幻觉）。`generate_with_detection` 默认 `threshold=None`、`flagged=None`。
- **有验证集时**：在验证集上调优阈值（如 `tune_threshold_max_f1(val_logits, val_labels)`）并传入 `threshold=thr`：

```python
from probetok.metrics import tune_threshold_max_f1

thr, best_f1 = tune_threshold_max_f1(val_logits, val_labels)
out = session.generate_with_detection(prompt_ids, detector, mode="fused", threshold=thr)
```

- **解码方式**：内置在线生成循环采用贪心解码，非贪心解码尚未测试。

### 场景 B：为外部或闭源模型回答打分

使用开源宿主 LLM 加载 **ProbeTok-sel** 权重即可为外部或闭源模型回答打分（例如 RAG 场景使用 [checkpoints/expanded_sel/rt-qwen35_i101.pt](checkpoints/expanded_sel/rt-qwen35_i101.pt)）。无需标注，也无需预先分句：代码会自动分句，并默认在选中读出层截断前向计算。

```python
from probetok import load_checkpoint, score_response
from probetok.backbones import get_backbone

bundle = get_backbone("qwen35").load(device="cuda")
detector, _ = load_checkpoint("checkpoints/expanded_sel/rt-qwen35_i101.pt")
out = score_response(bundle, detector, prompt="...", response="...")
for sent in out["sentences"]:
    print(f"[logit={sent['logit']:+.3f} prob={sent['prob']:.3f}] {sent['text']}")
```

批量 JSONL 打分时，每行只需提供 `prompt` 和 `response`，传入 `--split all` 会忽略 `split` 字段并给全部行打分：

```bash
probetok score \
  --backbone qwen35 \
  --checkpoint checkpoints/expanded_sel/rt-qwen35_i101.pt \
  --data your_responses.jsonl \
  --split all \
  --out scored_predictions.jsonl
```

- **新数据集上的分句提醒**：ProbeTok 在每个句子边界处插入探针，因此分句是否准确会直接影响幻觉检测效果。内置分句器（[probetok/splitter.py](probetok/splitter.py)）针对常规英文文本设计（支持常见缩写、小数和行首列表）。将 ProbeTok 用于格式不同的新数据集（如非英文文本、行内编号、代码或表格）前，请务必根据语料特点调整分句规则，或在输入 JSONL 中直接提供预先切好的 `sentences`，确保每次探测落在完整的句子边界上。
- **域内与跨域使用建议**：附带的 RAG 权重可直接用于常规英文 RAG 回答。若用于新领域、非 RAG 任务或特殊输出格式，建议参考场景 C 用约 500 条自有标注回答训练专属检测器。

### 场景 C：在自有数据上训练

约 500 条标注回答即可训练出强检测器。准备包含 `train`、`val` 和 `test` 划分的 JSONL 文件：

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

其中 `start` 与 `end` 为 `response` 中的字符偏移量，`y` 为 1 表示幻觉（RAG 中为不被文档支持，非 RAG 中为事实错误），0 表示非幻觉。

```bash
probetok train --backbone ministral3 --data your_data.jsonl --variant sel --truncate-layers --out runs/custom
```

验证集最优权重会自动保存为 runs/custom/ckpt_best.pt。

## 4. 复现论文结果

所有脚本均默认读取自带的 [data/](data/) 目录，`--data-dir` 可省略。

### 1 级：CPU 表格（5–10 秒）

从归档 logit 重算核心 ProbeTok 与内部 Last-H 的 AUROC 表格，并核验 35 项论文数值。传 `--label-key y_paper_v0` 可严格对齐论文数字，传 `--label-key y` 则使用修复后的默认标签：

```bash
python scripts/reproduce_level1_tables.py --label-key y_paper_v0 --check-paper --per-condition
python scripts/reproduce_level1_tables.py --label-key y
```

### 2 级：GPU 权重重打分

在四个主干上重跑 8 个基础集 RAGTruth 权重并校验与归档预测的数值一致性：

```bash
python scripts/reproduce_level2_score.py
```

### 3 级：从零训练

`--dataset` 支持 `ragtruth`、`triviaplus`、`expanded_ragtruth` 和 `closedbook`：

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

| 评测集合 | 独立从零复训（默认配置） | 论文 3 种子参考 |
| --- | :---: | :---: |
| 基础集 8 条件（ProbeTok-sel） | 0.806 | 0.790 |
| 扩充集 8 条件（ProbeTok-sel） | 0.836 | 0.828 |
| 闭卷 TriviaQA 4 条件（ProbeTok-sel） | 0.870 | 0.867 |
| 基础集 8 条件（Last-H 选层） | 0.793 | 0.787 |

独立从零复训默认使用种子 58 和默认 `y` 标签，因此与论文 3 种子参考值的小幅差异同时来自随机种子波动与基础集标签修正。

### 在线等价性与延迟

```bash
# 验证四个主干上的贪心解码等价性与缓存回滚
python scripts/verify_online_decode.py

# 测量本地纯生成、独立探测与并入探测的回放延迟
python scripts/benchmark_latency.py --backbone ministral3 --limit 8
```

## 5. 目录、说明与许可

- **probetok**：核心包（四个主干模型适配、训练、带缓存回滚的实时在线检测、分句器与 Last-H 对照）。
- **data**：打包数据集（基础 RAGTruth/TRIVIA+、扩充 RAGTruth、闭卷 TriviaQA、GPT-6 Astra 盲评测试标签、人工审核），见 [data/README.md](data/README.md) 与 [data/SHA256SUMS](data/SHA256SUMS)。
- **checkpoints**：96 个权重文件，覆盖基础集、扩充集与闭卷设定（[checkpoints/MANIFEST.json](checkpoints/MANIFEST.json)）。
- **predictions**：588 个 gzip 压缩句级 logit 归档（[predictions/MANIFEST.json](predictions/MANIFEST.json)）。
- **scripts**：复现、在线验证与测速脚本。
- **tests**：CPU 单元测试，含全部权重、预测与数据的 SHA-256 校验（`pytest tests/`）。

**说明**：
- **标签版本**：默认使用的标签字段 `y` 修复了原数据集中少量标签问题，修复后效果会更好。如需严格复现论文中的原表结果，传入 `--label-key y_paper_v0`。
- **未收录内容**：外部第三方检测器（Lettuce、MiniCheck、ReDeEP、LUMINA、TMSF、MVA、SIVR、SinkProbe、TSV）以及探索或标注脚本未纳入本仓库。

**许可**：代码采用 MIT 许可（[LICENSE](LICENSE)）。新发布的回答、划分、标注、权重与归档预测采用 CC-BY-4.0 许可，同时须遵守上游数据集与各模型许可协议。
