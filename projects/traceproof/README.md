# TraceProof

Turn an agent's tool trace into a receipt you can check.

The model reads a trace as JSON and returns one object: a list of claims (files created and modified, commands run, tests passed and failed, exit code, error type, risky actions, commits, uncommitted changes, last HTTP status), each carrying the event IDs that support it. Claims the trace does not support are left out.

- Writeup: https://huggingface.co/spaces/harishkotra/traceproof
- Demo, both models side by side on the 80 held-out traces: https://huggingface.co/spaces/harishkotra/traceproof/demo.html
- Adapter: https://huggingface.co/harishkotra/traceproof-qwen3-4b-lora
- Datasets: [train](https://huggingface.co/datasets/harishkotra/traceproof-traces), [eval](https://huggingface.co/datasets/harishkotra/traceproof-eval)

Submitted to the Halo Competition, track `ft-hf`, best-use track `modal`.

## Result

80 held-out traces, greedy decoding, one H100, identical prompt and scorer on both sides:

| model | schema valid | recall | citation | score | perfect |
| --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-4B-Instruct-2507 | 0.00 | 0.05 | 0.11 | 0.001 | 0 / 80 |
| harishkotra/traceproof-qwen3-4b-lora | 1.00 | 1.00 | 1.00 | 1.000 | 80 / 80 |

Three separate evaluation jobs return the same numbers. Raw generations are in `artifacts/eval/`.

## Layout

| path | what |
| --- | --- |
| `task/schema.py` | the receipt contract: keys, types, value domain, validation |
| `task/facts.py` | derive the reference facts, and their supporting events, from a trace |
| `task/render.py` | prompt rendering: trace to chat messages |
| `task/score.py` | scoring: recall, citation precision, schema validity, hallucination penalty |
| `build_corpus.py` | execute the scenario templates in a sandbox and derive labels from the events |
| `prepare_dataset.py` | corpus to `train_sft.jsonl` and the Hub-ready dataset files |
| `configs/traceproof-sft.yaml` | the Halo SFT recipe (LoRA r=64, 3 epochs, 240 traces) |
| `eval/evaluate.py` | one command, scores a base model or a LoRA adapter on the held-out set |
| `scripts/halo_modal_sft.py` | train on Modal in the Halo image, push the adapter |
| `scripts/halo_modal_eval.py` | evaluate both sides on Modal |
| `scripts/halo_modal_verify_run.py` | run the published `run.command` with no Hub token, the way the judges do |
| `writeup/` | the writeup, the demo template, `build_demo.py`, `publish_space.py` |
| `data/` | the 240 training traces and the 80 held-out traces, as built |
| `artifacts/` | the scored reports, the raw generations, the training console log |

## Reproduce

Training, the published one-liner (public Halo image, clean checkout, no token):

```bash
halo launch sft projects/traceproof/configs/traceproof-sft.yaml -n 1 -- \
  --output_dir=/outputs/traceproof-sft --push_to_hub=false --report_to=none
```

Scoring either side:

```bash
python projects/traceproof/eval/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --out /tmp/base.json
python projects/traceproof/eval/evaluate.py --model harishkotra/traceproof-qwen3-4b-lora --out /tmp/tuned.json
```

`--oracle` scores the reference receipts instead of a model, and `--predictions file.jsonl` scores generations produced anywhere else.

## Rebuild the demo

```bash
python projects/traceproof/writeup/build_demo.py \
  --data data/eval.jsonl \
  --base artifacts/eval/base.preds.jsonl \
  --tuned artifacts/eval/trained.preds.jsonl
```

Built By Harish Kotra → [harishkotra.me](https://harishkotra.me). Checkout my other builds → [dailybuild.xyz](https://dailybuild.xyz).
