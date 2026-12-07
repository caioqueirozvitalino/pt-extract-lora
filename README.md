# pt-extract-lora

Fine-tuning a small open LLM with QLoRA to turn Portuguese customer-service messages into structured JSON, and checking whether it can match a commercial model on accuracy at a fraction of the cost.

```
"oi, queria parcelar minha divida de 1.200 reais em 6x, pode ser todo dia 10?"
→ {"intent": "renegociar", "valor": 1200.0, "parcelas": 6, "dia_vencimento": 10}
```

## Results

**Preliminary run** (17 Nov 2026): 10 hand-written test messages, 1,500 template-generated training examples, 2 epochs, Colab L4. With only 10 test examples one message = 10 points, so these numbers are a smoke test, not a result.

| model | valid JSON | intent | valor | parcelas | dia_venc. | exact match | p50 latency | cost / 1k req |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (zero-shot) | 100% | 80% | 90% | 100% | 90% | 70% | 1.32 s | — |
| + QLoRA (r=16) | 100% | 90% | 100% | 100% | 90% | 80% | 2.19 s | — |
| commercial API | | | | | | | | |

Training: 170 steps in ~4 min, eval loss 0.106. Latency is higher with the LoRA adapter because it isn't merged into the base weights yet.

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

- Training needs an Ampere-or-newer GPU (L4, A100). On a T4, current `trl` fails with a bf16 kernel error.
- Colab's preinstalled `torchao` is too old for `peft`; the notebook uninstalls it.

## Error analysis

<!-- 5–10 misses from results/errors.md and what pattern they show -->

## How I used AI

<!-- short and honest: what you delegated, what you checked yourself, where it led you wrong -->

## What's next

- Merge and quantize the adapter, serve with vLLM, measure throughput and cost per request.
- Real-world-style data: harder, longer, multi-intent messages.
- …
