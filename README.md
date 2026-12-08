# pt-extract-lora

[![tests](https://github.com/caioqueirozvitalino/pt-extract-lora/actions/workflows/tests.yml/badge.svg)](https://github.com/caioqueirozvitalino/pt-extract-lora/actions/workflows/tests.yml)

Fine-tuning a small open LLM with QLoRA to turn Portuguese customer-service messages into structured JSON, and checking whether it can match a commercial model on accuracy at a fraction of the cost.

```
"oi, queria parcelar minha divida de 1.200 reais em 6x, pode ser todo dia 10?"
→ {"intent": "renegociar", "valor": 1200.0, "parcelas": 6, "dia_vencimento": 10}
```

## Results

Qwen2.5-1.5B-Instruct, QLoRA r=16, 1,500 template-generated training examples, 2 epochs (170 steps), Colab A100. Two versions of the training data: **v1** (run of 7 Dec 2026, eval loss 0.106) and **v2** (run of 8 Dec 2026, eval loss 0.234 on its own, harder validation split), see [Training data v1 → v2](#training-data-v1--v2). The 8 Dec run re-ran the base model and re-trained v1 on the same GPU type and reproduced the same base accuracy scores and the same v1 eval loss, so the accuracy columns are comparable across the two runs (v1's test predictions were not re-run). Latencies come from separate sessions and vary by about 0.04 s between them, so small latency differences mean nothing. The adapter is merged into the base weights before timing (`--merge`). Brackets give a 95% bootstrap interval for exact match.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.png">
  <img alt="Exact match with 95% intervals. Real complaints: zero-shot 34.8% (27-42%), QLoRA v1 data 50.9% (43-59%), QLoRA v2 data 62.1% (55-70%). Hand-written: zero-shot 70% (40-90%), QLoRA v1 80% (50-100%), QLoRA v2 90% (70-100%)." src="docs/results-light.png">
</picture>

**Real complaints (161, ConsumerBR)**: the main result.

| model | valid JSON | intent | valor | parcelas | dia_venc. | exact match | p50 latency |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (zero-shot) | 99.4% | 46.6% | 87.0% | 94.4% | 98.1% | 34.8% [27–42%] | 1.30 s |
| + QLoRA (r=16), merged, v1 data | 100% | 56.5% | 93.8% | 96.9% | 96.3% | 50.9% [43–59%] | 0.97 s |
| + QLoRA (r=16), merged, v2 data | 100% | 65.8% | 95.7% | 98.8% | 98.1% | 62.1% [55–70%] | 0.93 s |

With v1 data the exact-match intervals already do not overlap the base model's: on real text the fine-tuned model is clearly better (+16.1 points), even though it never saw a real complaint in training. v2 data reaches +11.2 points above v1, but the v1 and v2 intervals overlap, so that gain is suggestive rather than established (see also the caveat below). With v1, not every field improved: `dia_vencimento` dipped from 98.1% to 96.3% (back to 98.1% with v2). The v1 model also invents half as many amounts: a `valor` where the text has none, 20 times for the base model, 10 for v1 and 7 for v2 (v2 counted on a T4 run, see Error analysis).

**Hand-written messages (10)**: a smoke test only, one message = 10 points.

| model | valid JSON | intent | valor | parcelas | dia_venc. | exact match | p50 latency |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (zero-shot) | 100% | 80% | 90% | 100% | 90% | 70% [40–90%] | 1.36 s |
| + QLoRA (r=16), merged, v1 data | 100% | 90% | 100% | 100% | 90% | 80% [50–100%] | 1.07 s |
| + QLoRA (r=16), merged, v2 data | 100% | 90% | 100% | 100% | 100% | 90% [70–100%] | 1.07 s |

Commercial API baseline: not run yet (needs an API key).

## Training data v1 → v2

The error analysis below showed the v1 model almost never recognised `outro`, and v1's template data had only four tiny `outro` messages. v2 (`src/generate_data.py`, `--templates v2`, now the default) adds:

- about 20 kinds of off-topic requests, and look-alikes that are **not** `segunda_via` under the labelling rules (copy of a contract, card or insurance policy)
- longer complaint-style messages with numbers that are not fields (protocol numbers, years, "recebo dia 5", a past payment)
- disputes that mention cancelling, and cancellations that mention not recognising a charge
- the same keywords (serasa, seguro, boleto, empréstimo) under several intents, so those keywords alone don't give the intent away (other words, like "multa" or "código de barras", still belong to one intent, as they do in real complaints)

Gemini reviewed the templates twice against `data/LABELING.md` and found real problems (broken sentences, single-intent keyword shortcuts), which were fixed before training. `--templates v1` still produces byte-identical v1 data.

**Caveat:** v2 was written after looking at the errors on this same real test set. No complaint text was copied, but the categories were chosen to fix the errors seen there, so the v2 score is somewhat optimistic. A clean test of v2 needs complaints it was not designed against (see What's next).

## What I found

<!-- 3–5 bullets. What improved, what didn't, one surprise. -->

## Test sets

| set | size | what it is | in the repo |
|---|---|---|---|
| `data/test.jsonl` | 10 | short WhatsApp-style messages, written by hand, with traps: a smoke test only | full text |
| `data/real_labels.jsonl` | 161 | real complaints from [ConsumerBR](https://zenodo.org/records/18022568) (Consumidor.gov.br, 2021–2025) about banks, cards, collection agencies, telecom and utilities | IDs and labels only |

No public set of real Brazilian debt-collection chat messages exists (real ones are private customer data; the Portuguese sets found online are machine-translated or LLM-generated), so the real complaints are the main test. The second set tests distribution shift. The model is trained on short synthetic chat messages and then tested on real, longer, formal complaints written by real customers. Its intents are unbalanced: 67 `contestar_cobranca`, 37 `outro`, 20 `renegociar`, 18 `cancelar`, 11 `segunda_via`, 8 `consultar_saldo`.

How the real set was built (`src/real_data.py`):

- 180 candidates drawn with a fixed seed, 30 per keyword bucket, from complaints of 40–500 characters. The keywords only spread the sample; the imbalance above appeared at labelling (many keyword matches turned out to be disputes), so it does not reflect Consumidor.gov.br as a whole.
- 13 near-duplicate template texts or complaints too vague to label were dropped first, leaving 167.
- The 167 were labelled independently by two LLMs, Claude and Gemini, using `data/LABELING.md`. No human labelled this set. Intent agreement before adjudication: 87.4%, Cohen's kappa 0.83. Field agreement looks near-perfect (166/167 on `valor`), but that is mostly because masked numbers make most fields `null`.
- Claude adjudicated the 22 disagreements against the written rules: 6 truly ambiguous complaints were dropped, leaving 161. Adjudicated items carry a `note`.
- ConsumerBR masks most numbers as `[MASCARADO]`, so most amounts are `null` on this set: it mainly measures intent, and whether the model invents values that are not in the text.

Source and licence: Duarte, Giacomin, Bispo, Silva, Pereira and Pappa, *ConsumerBR: A Large-Scale Corpus of Consumer Complaints in Brazilian Portuguese*, PROPOR 2026 ([paper](https://aclanthology.org/2026.propor-1.66/)). The Zenodo record lists CC BY 4.0; the paper describes the release as for research use. To respect both, the complaint texts are not redistributed here. To rebuild the file locally, download `ConsumerBR.zip` from Zenodo, then:

```bash
python src/real_data.py build --zip ConsumerBR.zip --labels data/real_labels.jsonl --out data/test_real.jsonl
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your key if you use the llm generator or API baseline
```

## How to run

```bash
# 1. training data (synthetic): v2 templates by default, --templates v1 for the first run, --mode llm needs an API key
python src/generate_data.py --mode template --n 1500 --out data/train.jsonl

# 2. baselines
python src/predict.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --out results/pred_base.jsonl
python src/predict.py --backend anthropic --model claude-haiku-5-5 --price-in X --price-out Y --out results/pred_api.jsonl

# 3. fine-tune (Colab L4, A100 or T4: notebooks/colab.ipynb)
python src/train_qlora.py --model Qwen/Qwen2.5-1.5B-Instruct --out outputs/lora

# 4. evaluate
python src/predict.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/lora --out results/pred_lora.jsonl
python src/evaluate.py --pred base=results/pred_base.jsonl lora=results/pred_lora.jsonl api=results/pred_api.jsonl --errors results/errors.md
```

## Design choices and trade-offs

- **Synthetic training data, hand-written test data.** Real customer conversations aren't public. Training data is generated from a sampled label, so the label is right by construction; messages where the numbers don't appear in the text are dropped. The test set is written by hand so the model is never graded on text from the same generator it learned from.
- **Hard cases in the test set:** numbers that must *not* be extracted ("tenho 3 filhos", "paguei em 2024"), missing fields, slang and typos.
- **Metric:** per-field accuracy plus exact match on all four fields. Money is compared to the cent.
- …

## Known issues

- Training runs in bf16 on Ampere or newer (L4, A100) and in fp16 on a T4. Two things had to be fixed for the T4: recent PyTorch reports bf16 as "supported" on a T4 (through slow emulation), so the scripts now check the GPU generation instead; and fp16 mixed precision can only handle float32 gradients, so the trainable LoRA weights are kept in float32. On a T4, training takes about 8 minutes instead of 3.
- Colab Pro does not always have an L4 or A100 free; it then silently falls back to a T4 (or refuses to start), so check the runtime before training.
- Results depend on the precision (bf16 on an A100 vs fp16 on a T4, for training and inference). On the same 161 complaints, the base model scores 34.2% exact match on the T4 instead of 34.8%, but the v2 model drops more: 59.0% instead of 62.1%, with 3 outputs that are no longer valid JSON (all on `cancelar` complaints). Compare models only within one precision.
- Colab drops the runtime, and every file on it, if the browser loses its connection for a while (it happened twice on 8 Dec, once mid-run). Results that only exist in the notebook output are lost with it.
- Colab's preinstalled `torchao` is too old for `peft`; the notebook uninstalls it.

## Error analysis

Intent errors on the 161 real complaints, counted from the prediction files (no complaint text shown, see Test sets). The base and v1 columns come from the A100 (bf16) run of 7 Dec; the v2 column from a T4 (fp16) run on 8 Dec, whose v2 model scored 59.0% exact match rather than the A100's 62.1%. On that T4 run the base model gave the same `outro` and `segunda_via` counts, one more dispute-as-cancellation (25) and 45.3% intent accuracy instead of 46.6%.

| | base (A100) | v1 data (A100) | v2 data (T4, fp16) |
|---|---|---|---|
| `outro` correct (of 37) | 0 | 1 | **15** |
| `segunda_via` correct (of 11) | 1 | 8 | 10 |
| `outro` predicted as `segunda_via` | 5 | 15 | 11 |
| `contestar_cobranca` predicted as `cancelar` | 24 | 13 | 16 |
| invented `valor` (gold `null`) | 20 | 10 | 7 |

v2 recovers 15 of 37 `outro` complaints, from 1. This is the change v2 targeted, so it is also where the caveat about designing v2 after seeing this test set matters most. `outro` is still the weakest intent, and `outro` read as `segunda_via` only dropped from 15 to 11. Disputes read as cancellations went from 13 to 16, a difference too small to read much into across two GPUs and precisions.

The points below were written for **v1**:

- **`outro` is almost never recovered.** Base model: 0 of 37 correct, spread over `contestar_cobranca` (12), `cancelar` (11), `consultar_saldo` (6) and `segunda_via` (5); fine-tuned: 1 of 37. Fine-tuning on v1 did not fix this, and a likely reason is that v1's template training data had only four tiny `outro` messages ("qual o horário de atendimento?"), unlike real `outro` complaints. It was the biggest single source of error, and the reason for v2.
- **Disputes read as cancellations.** `contestar_cobranca` predicted as `cancelar`: 24 times for the base model, 13 after fine-tuning.
- **Fine-tuning over-uses `segunda_via`.** Correct `segunda_via` went from 1 to 8 of 11, but 15 `outro` complaints became `segunda_via` (5 for the base model). Several `outro` complaints in the set ask for a copy of a contract or card, which the labelling rules count as `outro`; this suggests the model may be cueing on the words "segunda via" regardless of what is being copied.
- **Amounts are easy here.** ConsumerBR masks most numbers (in a sample of the corpus, 1,184 money amounts were masked and 30 visible), so the field scores mostly measure whether the model leaves `null` alone.

## How I used AI

<!-- short and honest: what you delegated, what you checked yourself, where it led you wrong -->

## What's next

- Quantize the merged model, serve it with vLLM, measure throughput and cost per request.
- Label a fresh, held-out slice of ConsumerBR, so changes to the training data are judged on complaints they were not designed against.
- LLM-written training data (`--mode llm`) as a v3, compared on that held-out slice.
- Real-world-style data: harder, longer, multi-intent messages.
- …
