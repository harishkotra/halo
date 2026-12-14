---
license: cc-by-4.0
task_categories:
- text-generation
language:
- en
tags:
- whitecircle-halo-competition
- traceproof
- agent-traces
pretty_name: TraceProof
configs:
- config_name: default
  data_files:
  - split: train
    path: train_view.parquet
---

# TraceProof: cited receipts for agent runs

TraceProof turns a tool-use trace into a compact, structured receipt. Each claim names the evidence event IDs supporting it. Unsupported fields should be omitted instead of guessed.

## Model and writeup

This dataset belongs to the WhiteCircle Halo competition; the adapter trained on it was trained with Halo.

Writeup with the base-vs-adapter table: [`harishkotra/traceproof`](https://huggingface.co/spaces/harishkotra/traceproof). On the 80 held-out traces the base model scores 0.001 and the adapter 1.000.

## Dataset contents

- `train.jsonl`: 240 SFT conversations (`messages`) derived from sandbox executions. Train seeds start at 1000. This is the file the trainer reads.
- `train_view.parquet`: the same 240 rows with the fields spread into columns (`trace_id`, `seed`, `n_events`, `n_claims`, `claim_keys`, `receipt`, `prompt`, `messages`) so the dataset viewer is readable.

The viewer previews only the first characters of a row. In `train.jsonl` that is the shared 1,367-character system prompt, which is byte-identical in all 240 rows, so the raw preview looks like 240 copies of one line. The rows differ from the user turn onward: `trace_id`, seed, event log, and receipt are distinct in every row. The parquet config exists to make that visible.
- Held-out eval traces live in [`harishkotra/traceproof-eval`](https://huggingface.co/datasets/harishkotra/traceproof-eval) (`eval.jsonl`, 80 traces, seeds from 9000, no overlap with train seeds). They keep the full `events`/`facts`/`receipt` columns and are published so every score can be reproduced.

The scenarios execute in temporary local sandboxes and record file operations, test output, HTTP status and Git state. The scenarios are hand-authored templates, not collected real-user agent logs. Do not treat this dataset as representative of every agent framework.

## Schema

The assistant returns exactly one JSON object with a `claims` array. Each claim has `key`, `value`, and `evidence` (event IDs). Unknown keys, invalid values, unsupported claims, and citations to missing events are scored as errors.

## Intended use and limits

Designed for research on extracting auditable summaries from tool traces. It does not prove an agent behaved safely, and should not replace independent trace review. The benchmark measures only trace facts in its defined schema. Synthetic, sandboxed scenarios do not cover the breadth of production traces; scores should not be generalized beyond this task.

## Training

Generated with `projects/traceproof/build_corpus.py`, converted by `prepare_dataset.py`, and fine-tuned from `Qwen/Qwen3-4B-Instruct-2507` with Halo SFT + LoRA (r=64/alpha=128) on one H100 via Modal, 3 epochs, 90 optimizer steps, 62 s of training. Adapter: [`harishkotra/traceproof-qwen3-4b-lora`](https://huggingface.co/harishkotra/traceproof-qwen3-4b-lora).

## License

CC-BY-4.0 for the generated dataset and accompanying task code. The base model remains subject to its own license.
