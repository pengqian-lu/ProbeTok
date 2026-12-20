# ProbeTok Benchmark Dataset (ICLR 2027)

This directory contains the bundled benchmark datasets for the ICLR 2027 paper **ProbeTok: Real-Time Hallucination Detection in RAG with One Shared Probe Token** ([GitHub](https://github.com/pengqian-lu/ProbeTok)).

For RAG benchmarks, each sentence is labeled unsupported (`y` set to 1) whenever it contains any claim not supported by the retrieved documents, and supported (`y` set to 0) otherwise. For closed-book TriviaQA, the generator answers without retrieved documents, and reference documents are shown only to the annotator during labeling.

## Directory Layout

1. **Base RAG benchmark (`base/`)**: Eight dataset-generator conditions across RAGTruth and TRIVIA+, with responses from four open LLMs (Qwen3.5-9B, Gemma-4-E4B, Ministral-3-8B, and Granite-4.2-8B) annotated by GPT-5.6 SOL.
   - Files: `base/ragtruth/{qwen35,gemma4,ministral3,granite42}.jsonl` and `base/triviaplus/{qwen35,gemma4,ministral3,granite42}.jsonl`.
   - Retained response counts in TRIVIA+ differ slightly across generators (Qwen 2,410, Gemma 2,090, Ministral 2,071, Granite 2,078) due to per-generator length, formatting, and abstention filtering prior to splitting.
   - Each sentence stores `y` (the default cleaned label field) and `y_paper_v0` (the label field that reproduces the exact numbers reported in the paper).
2. **Expanded RAGTruth training set (`expanded_ragtruth/`)**: Additional original RAGTruth prompts disjoint from the Base test set, annotated by GPT-5.6 SOL and combined with the Base training split (about 15.8K training responses per generator plus the Base validation split).
   - Files: `expanded_ragtruth/{qwen35,gemma4,ministral3,granite42}/trainval.jsonl.gz`.
   - Each sentence stores the `y` label field used to train the expanded-set models reported in the paper.
3. **Blind test relabels (`astra_blind_test/`)**: Independent blind sentence annotations from GPT-6 Astra on the Base test set (3,489 responses and 28,776 sentences total). After excluding 24 abstained responses (241 sentences), 28,535 sentences remain for agreement checks, reaching 93.8% sentence agreement (Cohen's kappa 0.745) with the cleaned default labels.
   - Files: `astra_blind_test/{rt,tp}-{qwen35,gemma4,ministral3,granite42}.jsonl`.
   - Abstained responses store `null` for the blind label fields.
4. **Closed-book TriviaQA (`closedbook_triviaqa/`)**: Responses generated without retrieved documents by the same four open LLMs for non-RAG evaluation. Reference documents are used only by the annotator and are not shown to the generator.
   - Files: `closedbook_triviaqa/{qwen35,gemma4,ministral3,granite42}.jsonl`.
5. **Human review (`human_audit/`)**: 71 stratified sentences reviewed by a human annotator before and after checking the supporting documents. Initial agreement with GPT-5.6 SOL was 57/71, and agreement after checking the documents was 69/71.
   - Files: `human_audit/reviewed_sentences.jsonl` and `human_audit/summary.json`.

## Upstream Sources and Licensing

- **RAGTruth**: Niu et al. (ACL 2024), distributed under the MIT License. Underlying sources include MS MARCO questions, CNN/Daily Mail news articles, and Yelp business records.
- **TriviaQA**: Joshi et al. (ACL 2017), distributed under the Apache-2.0 License.
- **TRIVIA+**: Incorporates prompts and contexts drawn from five upstream benchmarks: TriviaQA, Natural Questions, MS MARCO, COVID-QA, and DROP.
- **Release terms**: Our regenerated responses, splits, and newly added sentence-level annotations are released under CC-BY-4.0, subject to upstream dataset licenses and model terms of use (Qwen3.5-9B, Gemma-4-E4B, Ministral-3-8B, and Granite-4.2-8B).

## Integrity Verification

Every distributed data file is recorded in `SHA256SUMS`. You can verify all files locally with:

```bash
cd data
sha256sum -c SHA256SUMS
```
