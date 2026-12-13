# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not an optimization submission
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @harishkotra
- Branch of the public fork that holds the final code: work
- Post on X: https://x.com/HarishKotra/status/2132149770714267679

## What changed and why

I fine-tuned Qwen3-4B-Instruct-2507 with Halo SFT so it turns the tool trace of an agent run into one structured receipt: a JSON object whose claims (files created and modified, commands run, tests passed and failed, exit code, error type, risky actions, commits, uncommitted changes, last HTTP status) each carry the event IDs that prove them. Claims the trace does not support are left out, which is the part a prose summary cannot do. The training data is generated, not annotated: 24 scenario templates run in a sandbox, and each reference receipt is derived from the event log by rule, so no model authors a label. Everything lives in `projects/traceproof/`: the generator, the dataset builder, the Halo config, a Modal launcher for training and a single-command evaluator that scores a base model or a LoRA adapter. It is better than the base model for this job because the base model does not hold the schema: it writes JSON, but invents its own shape and cites nothing.

## Result

- Metric: receipt score, 0 to 1. A claim earns credit only when its value matches the trace-derived reference and every cited event actually supports that key; invalid JSON scores zero for the trace.
- Baseline (`Qwen/Qwen3-4B-Instruct-2507`): 0.001
- With the adapter (`harishkotra/traceproof-qwen3-4b-lora`): 1.0
- Conditions: 80 held-out traces (seeds 9000-9079, disjoint from training seeds 1000-1239), one H100, greedy decoding, `max_new_tokens=320`, batch 8, bfloat16, identical prompt, data and scorer on both sides. Repeats: 3, identical to the third decimal. Seed: 0 (decoding is greedy, so the seed does not change the output; the three runs are three separate jobs).
- Perfect traces: 0 / 80 base, 80 / 80 adapter. Hallucinated claims (citations that do not back the claim): 58 base, 0 adapter.
- No optimization points: this is a post-training submission, so section 3 has one point per side.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
halo launch sft projects/traceproof/configs/traceproof-sft.yaml -n 1 -- --output_dir=/outputs/traceproof-sft --push_to_hub=false --report_to=none
```

One H100, about 8 minutes end to end (62 seconds of training after model and data download). This exact line was also run once with no Hub token and no cache on the machine: the model and the dataset downloaded anonymously from the Hub, training finished in 74 seconds, exit code 0, and the adapter landed in `/outputs/traceproof-sft/checkpoint-33`. Scoring either side:

```bash
python projects/traceproof/eval/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --out /tmp/base.json
python projects/traceproof/eval/evaluate.py --model harishkotra/traceproof-qwen3-4b-lora --out /tmp/tuned.json
```

## What it builds on

- Halo (`whitecircle/halo`) for SFT and for the training image, `hopper-1.3.0`.
- Qwen3-4B-Instruct-2507 as the base model.
- PEFT/LoRA for the adapter.
- Nothing else: the corpus, the schema, the scorer and the demo are mine. No third-party benchmark code, no model-generated labels.

## Agent session

The session that produced this work is archived at `https://huggingface.co/datasets/harishkotra/traceproof-trajectories`: 1,222 messages, every tool call and result in order, 745 KB compressed. It was scanned for credentials and phone numbers before upload; nothing matched, and the builder that produced it is `projects/traceproof/scripts/build_trajectories.py`.

## Limits

The corpus is synthetic and templated, so real traces with unfamiliar event kinds are out of distribution. The key set is small and fixed. The benchmark is saturated: the reference receipts score 1.0 by construction and so does the adapter, so this eval can no longer separate a good adapter from a better one. Training loss falls to 1.6e-4 in three epochs, the signature of a narrow task, and the adapter should not be assumed to transfer to a new schema without retraining. A correct receipt says what the trace shows, not that the run was correct or safe. Measured only on Qwen3-4B-Instruct-2507 and H100.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @harishkotra, 2026-12-13
