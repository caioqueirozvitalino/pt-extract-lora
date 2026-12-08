# pt-extract-lora

[![tests](https://github.com/caioqueirozvitalino/pt-extract-lora/actions/workflows/tests.yml/badge.svg)](https://github.com/caioqueirozvitalino/pt-extract-lora/actions/workflows/tests.yml)

Fine-tuning a small open LLM with QLoRA to turn Portuguese customer-service messages into structured JSON, and checking whether it can match a commercial model on accuracy at a fraction of the cost.

```
"oi, queria parcelar minha divida de 1.200 reais em 6x, pode ser todo dia 10?"
→ {"intent": "renegociar", "valor": 1200.0, "parcelas": 6, "dia_vencimento": 10}
```

## Results

Run of 7 Dec 2026: Qwen2.5-1.5B-Instruct, QLoRA r=16, 1,500 template-generated training examples, 2 epochs (170 steps, 3.4 min, eval loss 0.106), Colab A100. The adapter is merged into the base weights before timing (`--merge`). Brackets give a 95% bootstrap interval for exact match.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.png">
  <img alt="Exact match with 95% intervals. Real complaints: zero-shot 34.8% (27-42%), QLoRA 50.9% (43-59%). Hand-written: zero-shot 70% (40-90%), QLoRA 80% (50-100%)." src="docs/results-light.png">
</picture>

**Real complaints (161, ConsumerBR)**: the main result.

| model | valid JSON | intent | valor | parcelas | dia_venc. | exact match | p50 latency |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (zero-shot) | 99.4% | 46.6% | 87.0% | 94.4% | 98.1% | 34.8% [27–42%] | 1.30 s |
| + QLoRA (r=16), merged | 100% | 56.5% | 93.8% | 96.9% | 96.3% | 50.9% [43–59%] | 0.97 s |

The exact-match intervals do not overlap: on real text the fine-tuned model is clearly better on exact match (+16.1 points), even though it never saw a real complaint in training. Not every field improved: `dia_vencimento` dipped from 98.1% to 96.3%. It also invents half as many amounts: a `valor` where the text has none, 20 times for the base model and 10 for the fine-tuned one.

**Hand-written messages (10)**: a smoke test only, one message = 10 points.

| model | valid JSON | intent | valor | parcelas | dia_venc. | exact match | p50 latency |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (zero-shot) | 100% | 80% | 90% | 100% | 90% | 70% [40–90%] | 1.36 s |
| + QLoRA (r=16), merged | 100% | 90% | 100% | 100% | 90% | 80% [50–100%] | 1.07 s |

Commercial API baseline: not run yet (needs an API key).

## What I found

<!-- 3–5 bullets. What improved, what didn't, one surprise. -->

## Test sets

| set | size | what it is | in the repo |
|---|---|---|---|
| `data/test.jsonl` | 10 (growing to ~150) | short WhatsApp-style messages, written by hand, with traps | full text |
| `data/real_labels.jsonl` | 161 | real complaints from [ConsumerBR](https://zenodo.org/records/18022568) (Consumidor.gov.br, 2021–2025) about banks, cards, collection agencies, telecom and utilities | IDs and labels only |

The second set tests distribution shift. The model is trained on short synthetic chat messages and then tested on real, longer, formal complaints written by real customers. Its intents are unbalanced: 67 `contestar_cobranca`, 37 `outro`, 20 `renegociar`, 18 `cancelar`, 11 `segunda_via`, 8 `consultar_saldo`.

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
# 1. training data (synthetic)
python src/generate_data.py --mode llm --n 1500 --out data/train.jsonl

# 2. baselines
python src/predict.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --out results/pred_base.jsonl
python src/predict.py --backend anthropic --model claude-haiku-5-5 --price-in X --price-out Y --out results/pred_api.jsonl

# 3. fine-tune (Colab L4: notebooks/colab.ipynb)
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

- Training needs an Ampere-or-newer GPU (L4, A100). On a T4, current `trl` fails with a bf16 kernel error. Colab Pro does not always have an L4 free; it then silently falls back to a T4, so check the runtime before training (the 7 Dec run used an A100).
- Colab's preinstalled `torchao` is too old for `peft`; the notebook uninstalls it.

## Error analysis

Intent errors on the 161 real complaints, counted from the prediction files (no complaint text shown, see Test sets):

- **`outro` is almost never recovered.** Base model: 0 of 37 correct, spread over `contestar_cobranca` (12), `cancelar` (11), `consultar_saldo` (6) and `segunda_via` (5); fine-tuned: 1 of 37. Fine-tuning did not fix this, and a likely reason is that the template training data has only four tiny `outro` messages ("qual o horário de atendimento?"), unlike real `outro` complaints. It is the biggest single source of error and the first thing to change in the training data.
- **Disputes read as cancellations.** `contestar_cobranca` predicted as `cancelar`: 24 times for the base model, 13 after fine-tuning.
- **Fine-tuning over-uses `segunda_via`.** Correct `segunda_via` went from 1 to 8 of 11, but 15 `outro` complaints became `segunda_via` (5 for the base model). Several `outro` complaints in the set ask for a copy of a contract or card, which the labelling rules count as `outro`; this suggests the model may be cueing on the words "segunda via" regardless of what is being copied.
- **Amounts are easy here.** ConsumerBR masks most numbers (in a sample of the corpus, 1,184 money amounts were masked and 30 visible), so the field scores mostly measure whether the model leaves `null` alone.

## How I used AI

<!-- short and honest: what you delegated, what you checked yourself, where it led you wrong -->

## What's next

- Quantize the merged model, serve it with vLLM, measure throughput and cost per request.
- Training data with real-looking `outro` and dispute-vs-cancel cases (`--mode llm`), then re-run the real test set.
- Real-world-style data: harder, longer, multi-intent messages.
- …
