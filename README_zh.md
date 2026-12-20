# ProbeTok：用单个共享探针 Token 实现 RAG 实时幻觉检测

[English](README.md) | 中文

ICLR 2027 论文 **ProbeTok: Real-Time Hallucination Detection in RAG with One Shared Probe Token** 的官方代码、权重与基准数据集仓库。

## 1. 概述与版本选择

大多数幻觉检测器要么等完整回答生成完再检查，要么需要运行一个独立的检测模型。ProbeTok 直接把被冻结的生成大模型本身变成实时句级幻觉检测器。每句话生成结束后，ProbeTok 在现有缓存之上喂入 1 个共享的可学习探针 token，从探针隐藏状态读取线性分数，并立刻移除该探针条目，使后续生成不受影响地继续。

- **同时支持 RAG 与非 RAG 生成**：尽管论文以 RAG 为主要研究场景，但探针 token 机制本身不依赖检索文档，可直接用于 RAG（含检索文档）和闭卷非 RAG 生成。在无检索文档的闭卷 TriviaQA 上，ProbeTok-sel 与最强的无文档检测器在统计上打平（0.867 AUROC），同时额外耗时减少 25 倍至 38 倍。本仓库同时提供这两种场景下开箱即用的权重。
- **极低开销**：无需额外检测模型（0 GB 额外显存），Qwen3.5、Ministral-3 和 Granite-4.2 上仅训练 8,193 个参数（Gemma-4 因包含 42x256 的逐层输入嵌入为 15,873 个参数）。在 L40 GPU 上，掩码并入式解码仅增加 1.2% 的生成时间（对比单独 1-token 前向为 4.2%）。
- **版本选择**：论文包含两个 ProbeTok 版本，本仓库两者均有提供：
  - **ProbeTok-sel（推荐默认）**：从验证集选定的中间层读出，通过读出层截断实现更高精度和更快读出。
  - **ProbeTok-last**：从 Transformer 最后一层读出，作为论文中的末层读出版本提供。
- **检查闭源模型**：当你无法访问生成器的隐藏状态时（例如闭源 API），可以用一个开源宿主 LLM（例如 Qwen3.5）加载自身的 ProbeTok 权重给外部回答打分，平均仅比同模型自检低 0.02 至 0.03 AUROC。

## 2. 安装与硬件要求

所有代码、权重、预测归档和基准数据集都打包在同一个仓库中，克隆一次即可获得运行验证或推理所需的全部内容。

```bash
git clone https://github.com/pengqian-lu/ProbeTok.git
cd ProbeTok
bash setup.sh
```

**已测试环境与算力预期**：
- 已在 Python 3.10、CUDA 12.4、PyTorch 2.5+ 和 Transformers 5.6+ 上测试通过。若当前环境中已安装 PyTorch，可在运行 [setup.sh](setup.sh) 时传入 `--skip-torch`（或传入 `--skip-deps` 完全跳过依赖安装）。
- **CPU 表格复现（1 级）**：仅需 CPU，约 5 至 10 秒。
- **在线推理与权重重打分（2 级）**：单张至少 24 GB 显存的 GPU（半精度 8B 至 9B 主干模型约占 16 至 19 GB）。单条件完整测试集重打分约需 2 至 5 分钟。
- **从零训练（3 级）**：推荐单张 40 GB 或 48 GB GPU（如 A100 或 L40）。开启 `--truncate-layers` 时，单个基础集条件（12 轮）约需 10 至 25 分钟，单个扩充集条件约需 40 至 90 分钟。

**环境说明**：
- **受限主干权重**：Gemma-4-E4B-it 与 Ministral-3-8B-Instruct-2512 在 Hugging Face 上属于受限仓库。首次加载前需同意其许可协议并运行 `huggingface-cli login`。
- **离线集群**：传入 `--local-files-only`，并将环境变量 `PROBETOK_MODEL_PATH_<BACKBONE>`（例如 `PROBETOK_MODEL_PATH_QWEN35`）指向本地模型快照目录。
- **可选的 Qwen3.5 加速**：安装 flash-linear-attention 与 triton 可加速 Gated-DeltaNet 层。若未安装，ProbeTok 会自动回退到 PyTorch 实现。

## 3. 快速上手：在自己的系统中使用 ProbeTok

### 场景 A：生成过程中实时检测

加载冻结的主干模型与发布的 ProbeTok-sel 权重，在每句话生成时在线打分。提示词包含检索文档时请使用 RAG 权重，例如 [checkpoints/expanded_sel/rt-qwen35_i101.pt](checkpoints/expanded_sel/rt-qwen35_i101.pt)，无检索文档的非 RAG 生成请使用闭卷权重，例如 [checkpoints/closedbook_sel/cb-qwen35_i101.pt](checkpoints/closedbook_sel/cb-qwen35_i101.pt)：

```python
from probetok.backbones import get_backbone
from probetok.data import render_chat_prompt
from probetok.detector import load_checkpoint
from probetok.online import OnlineDetectorSession

# 1. 加载冻结的生成模型与 ProbeTok-sel 权重（下方为 RAG 示例，非 RAG 请替换为 cb-qwen35_i101.pt）
bundle = get_backbone("qwen35").load(device="cuda")
detector, _ = load_checkpoint("checkpoints/expanded_sel/rt-qwen35_i101.pt")
session = OnlineDetectorSession(bundle)

# 2. 使用对话模板格式化提示词（RAG 为检索文档加问题，非 RAG 为纯问题）
prompt = "Documents:\n...\n\nQuestion: ..."
prompt_text = render_chat_prompt(bundle.tokenizer, prompt)
prompt_ids = bundle.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"]

# 3. 实时生成与检测（mode="fused" 增耗 1.2%，mode="separate" 逐位严格等价）
out = session.generate_with_detection(
    prompt_ids,
    detector,
    mode="fused",
    max_new_tokens=256,
)

for sent in out["sentences"]:
    print(f"[logit={sent['logit']:+.3f} score={sent['prob']:.3f}] {sent['text']}")
```

**解读分数与选择阈值**：
- **没有验证集时（评估临时输入或外部回答）**：直接使用连续风险分（`logit` 或 `prob`，越高表示幻觉风险越大），不设硬性是非阈值，因为没有任何固定阈值能够泛化到未见过的领域或风险偏好（论文评测不依赖阈值的 AUROC）。默认情况下 `generate_with_detection` 保持 `threshold=None` 并将 `flagged=None`。
- **有验证集且需要二分类标记时**：在你的验证集上调优阈值（例如通过 `tune_threshold_max_f1(val_logits, val_labels)`），然后将 `threshold=thr` 传入 `generate_with_detection`。

```python
from probetok.metrics import tune_threshold_max_f1

thr, best_f1 = tune_threshold_max_f1(val_logits, val_labels)
out = session.generate_with_detection(prompt_ids, detector, mode="fused", threshold=thr)
```

### 场景 B：为外部或闭源模型的回答打分

如需评测其他模型（如闭源 API）已经生成的回答，可运行开源宿主 LLM 执行 `probetok score`：

```bash
probetok score \
  --backbone qwen35 \
  --checkpoint checkpoints/expanded_sel/rt-qwen35_i101.pt \
  --data your_responses.jsonl \
  --split test \
  --out scored_predictions.jsonl
```

### 场景 C：在自有数据上训练

在我们的训练数据量消融实验中，每个条件约 500 条标注回答就足以让 ProbeTok-sel 超过在 15K 样本上预训练的外部检测器。请准备一个包含 `train`、`val`、`test` 记录的 JSONL 文件（可选 gzip 压缩），格式如下：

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

其中 `start` 和 `end` 是句子在 `response` 中的字符起止偏移量，`y` 为 1 表示幻觉（RAG 中为不被文档支持，非 RAG 中为事实错误），0 表示非幻觉。使用以下命令训练 ProbeTok-sel 检测器：

```bash
probetok train \
  --backbone ministral3 \
  --data your_data.jsonl \
  --variant sel \
  --truncate-layers \
  --out runs/custom_ministral3
```

## 4. 三级论文复现与在线验证

所有脚本均默认使用仓库自带的 [data/](data/) 目录，因此 `--data-dir` 为可选参数。

### 1 级：CPU 表格复现（5 至 10 秒，无需 GPU）

基于归档的句级预测重新计算表 2、3、4、A3、A40、A42、A44 与 A51 中的 ProbeTok 和内部 Last-H 结果。传入 `--label-key y_paper_v0` 可与论文发表数字完全一致，传入 `--label-key y` 则在清洗后的标签上评测：

```bash
python scripts/reproduce_level1_tables.py --label-key y_paper_v0 --check-paper --per-condition
python scripts/reproduce_level1_tables.py --label-key y
```

### 2 级：GPU 权重重打分

在冻结的 LLM 主干模型上重新加载发布权重并验证与预测归档的一致性（断言 logit 均为有限值、皮尔逊相关系数至少 0.9999、全集 AUROC 差值至多 0.0005、读出层截断与全层前向差异至多 1e-3）：

```bash
python scripts/reproduce_level2_score.py
```

### 3 级：从零训练（ProbeTok 与 Last-H 对照）

使用 4D 掩码打包批处理与读出层截断训练 ProbeTok-sel，并同步训练四种内部 Last-H 对照。`--dataset` 支持 `ragtruth`、`triviaplus`、`expanded_ragtruth` 和 `closedbook`，`--sigma-emb paper` 可选地将动态测量的嵌入标准差切换为表 A4 的四舍五入值：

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

**全量 18 条件参考结果**（未改动仓库代码、种子 58、`--truncate-layers`、默认清洗标签 `y`，在全部四个主干模型上运行）：

| 评测集合 | 从零训练平均 AUROC | 论文表格参考（V0 标签） | 备注 |
| --- | :---: | :---: | --- |
| 基础集 8 条件（ProbeTok-sel） | 0.806 | 0.790 | 清洗边界投影标签提升 AUROC |
| 扩充集 8 条件（ProbeTok-sel） | 0.836 | 0.828 | 扩充 RAGTruth（4）加基础 TRIVIA+（4） |
| 闭卷 TriviaQA 4 条件（ProbeTok-sel） | 0.870 | 0.867 | 无检索文档 |
| 基础集 8 条件（Last-H 选层） | 0.793 | 0.787 | 通过 `--with-lasth` 同步产出 |

你也可以通过统一的 `probetok` 命令行调用各项流程（`probetok train`、`probetok score`、`probetok lasth` 和 `probetok verify-online`）。

### 在线等价性与本地延迟核验

```bash
# 验证四个主干模型上的贪心 token 等价性与缓存 / Gated-DeltaNet 状态回滚
python scripts/verify_online_decode.py

# 对比纯生成、独立探测与掩码并入探测的回放延迟（加 --tracker 计入分句器开销）
python scripts/benchmark_latency.py --backbone ministral3 --limit 8
```

注意，[scripts/benchmark_latency.py](scripts/benchmark_latency.py) 在不调用 `lm_head` 采样的情况下回放标注句末，仅作快速本地 sanity check，并非表 A31 中 L40 完整在线解码测速的精确复刻。

## 5. 仓库结构与方法细节说明

### 目录一览

- **probetok**：核心 Python 包，实现四个冻结主干模型加载器、4D 掩码打包训练与读出层截断、掩码并入式在线解码与缓存回滚（含 Qwen3.5 Gated-DeltaNet 状态隔离与严格因果的延迟边界重查）、纯 Python 分句器、段落焦点重定位标签投影、内部 Last-H 四种读出对照以及解析 1-SE DeLong 选层。
- **data**：打包的基准数据集，包含 5 个子集（基础 RAGTruth 与 TRIVIA+、扩充 RAGTruth 训练集与验证集、闭卷 TriviaQA、覆盖 28,535 条非拒答测试句的 GPT-6 Astra 盲评标签，以及 71 句人工审核记录）和 [data/SHA256SUMS](data/SHA256SUMS)。字段格式与上游数据集说明见 [data/README.md](data/README.md)。
- **checkpoints**：96 个发布的 ProbeTok 权重，覆盖基础集、扩充集与闭卷设定下的 ProbeTok-last 和 ProbeTok-sel（每条件 3 个种子），索引见 [checkpoints/MANIFEST.json](checkpoints/MANIFEST.json)。
- **predictions**：588 个 gzip 压缩的句级 logit 归档，覆盖 ProbeTok-last、ProbeTok-sel、跨生成器迁移、跨数据集分布外迁移、闭卷 TriviaQA、多读出消融和内部 Last-H 对照，索引见 [predictions/MANIFEST.json](predictions/MANIFEST.json)。
- **scripts**：5 个入口脚本，覆盖 1 级 CPU 表格复现、2 级 GPU 重打分、3 级从零训练、在线等价性验证和本地延迟基准测试。
- **tests**：6 个 CPU 单元测试文件，覆盖缓存回滚、Qwen3.5 状态隔离、延迟边界因果性、默认 `threshold=None` 行为、4D 打包等价性、分句、标签投影、DeLong 选层，以及全部 96 个权重、588 个预测归档和 26 个数据文件的完整 SHA-256 校验。运行 `pytest tests/` 即可验证完整性。

### 关键方法细节

1. **标签版本（`y` 与 `y_paper_v0`）**：每条基础集句子同时包含 `y` 与 `y_paper_v0`。论文表格使用 `y_paper_v0`，本仓库默认使用清洗后的 `y`（修正了 455 处边界投影伪影：训练集 322、验证集 40、测试集 93）。在 GPT-6 Astra 盲重标（全量 28,776 条测试句中有 24 条回答拒答，剩余 28,535 条非拒答测试句）上，清洗版 `y` 一致率为 93.8%（26,768 句一致，Cohen's kappa 0.745），`y_paper_v0` 一致率为 93.5%（26,681 句一致，Cohen's kappa 0.738），所有主要结论均不变。
2. **在线模式数值特性**：`mode="separate"` 保证回滚后的贪心 token 与缓存张量逐位完全一致（`atol=0`）。`mode="fused"` 在四个主干模型的连续多步生成中将隐藏状态与缓存相对 L2 差异保持在 2% 以内，仅在极少数前两名 logit 差约 0.03 的情况下可能因 FP16 GEMM 与 GEMV 舍入出现近似平局翻转。
3. **随机种子与跨表配对**：基础集 ProbeTok-last 使用种子 7、58 和 123，基础集 ProbeTok-sel、扩充集和闭卷变体使用种子 101、102 和 103。表 3 和表 4 中（扩充集 ProbeTok-last 均值 0.812），论文标准差 0.006 对应将 TRIVIA+ 种子 (58, 7, 123) 与 RAGTruth 种子 (101, 102, 103) 配对，按顺序配对则为 0.009（[scripts/reproduce_level1_tables.py](scripts/reproduce_level1_tables.py) 会同时打印两者）。在分布外迁移中，表 A40 的 TRIVIA+ 到 RAGTruth ProbeTok-last 总体结果（0.599）使用种子 101 至 103，而表 A44 的分任务拆解（QA 0.684）报告的是种子 7、58 和 123（种子 101 至 103 为 0.662）。

## 6. 复现范围与许可协议

| 论文表格 / 章节 | 本仓库覆盖范围 |
| --- | --- |
| 表 2、3、4、A3、A4、A40、A42、A44、A51（ProbeTok 与 Last-H 行） | 通过 [scripts/reproduce_level1_tables.py](scripts/reproduce_level1_tables.py) 在 CPU 上 5 至 10 秒复算 |
| 基础集 RAGTruth 的 ProbeTok-last（种子 58）与 ProbeTok-sel（种子 101）GPU 打分与截断校验 | 通过 [scripts/reproduce_level2_score.py](scripts/reproduce_level2_score.py) 在冻结 LLM 上重打分 |
| ProbeTok-sel 训练与内部 Last-H 四种读出训练 | 通过 [scripts/reproduce_level3_train.py](scripts/reproduce_level3_train.py) 从零重训 |
| 外部第三方检测器（Lettuce、MiniCheck、ReDeEP、LUMINA、TMSF、MVA、SIVR、SinkProbe、TSV） | 本仓库刻意未收录 |
| 探索性超参扫描、反事实编辑、高置信幻觉分析、数据比例曲线、前缀移除及 API 标注流水线 | 未打包（已收录多层与句均值 ProbeTok 的预测归档） |

- **代码许可**：MIT 许可证（见 [LICENSE](LICENSE)）。
- **数据许可**：[data/](data/) 下新发布的模型回答、数据划分和句级标注遵循 CC-BY-4.0 许可，使用上游 RAGTruth（MIT）、TriviaQA（Apache-2.0）、TRIVIA+ 数据源及各模型权重时须同时遵守各自许可条款。
