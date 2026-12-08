# Labelling rules for the test set

The test set (`data/test.jsonl`) is written by hand and never generated, so the model is never graded on text from the generator it trained on. These rules keep the labels consistent.

## Format

One JSON object per line:

```json
{"id": "t011", "message": "...", "label": {"intent": "...", "valor": null, "parcelas": null, "dia_vencimento": null}}
```

## Fields

| field | what it is | rule |
|---|---|---|
| `intent` | what the customer wants | one of the six below; pick the main request |
| `valor` | an amount of money **the request is about** | reais as a number, to the cent: `"1,2k"` → `1200.0`, `"dois mil"` → `2000.0`, `"89,90"` → `89.9` |
| `parcelas` | number of installments asked for | integer: `"6x"`, `"seis vezes"` → `6` |
| `dia_vencimento` | the day of the month the customer wants or mentions as the due day | integer 1–31; a full date (`"10/03"`) → `10`; if an old and a new due day both appear, the requested one wins; relative dates (`"ontem"`, `"semana que vem"`) → `null` |

Use `null` whenever the message does not say it. Never infer.

## Intents

- `renegociar`: wants to renegotiate, split into installments, get a discount, or change the due date of a debt
- `segunda_via`: wants a (new) copy of a bill or boleto, PIX code, barcode
- `consultar_saldo`: asks how much they owe
- `contestar_cobranca`: disputes a charge (doesn't recognise it, already paid, wrong amount)
- `cancelar`: wants to cancel a service, plan or agreement
- `outro`: anything else (opening hours, greetings, complaints with no request)

## Traps: numbers that are NOT fields

These numbers stay out of the label:

- ages, number of children, years (`"paguei em 2024"`), protocol or CPF numbers, phone numbers
- the day the customer **gets paid** (`"recebo dia 5"`) is not `dia_vencimento`, unless they ask for that day as the due date
- a past payment the customer mentions as context, when the request is about something else

## Real complaints (ConsumerBR)

`data/real_labels.jsonl` labels real Consumidor.gov.br complaints. Same rules, plus:

- Anonymisation tags (`[NOME]`, `[DATA]`, `[MASCARADO]`, `[ORGANIZACAO]`) are not values. A masked amount or day is `null`: the text does not contain it.
- Complaints are often long and mix several issues. Label the main request, the thing the customer wants done.
- A complaint that only reports a problem with no clear request about a debt or bill is `outro`.
- `segunda_via` is only for bills, boletos and payment codes. A copy of a contract, card or insurance policy is `outro`.
- An explicit request to cancel a service, card, loan or account is `cancelar`, even when the customer says they never agreed to it. Without that request, an unrecognised contract or charge is `contestar_cobranca`.
- A complaint about a cancellation fine, after the customer has already cancelled, is `contestar_cobranca`.
- Being charged for a time-barred ("prescrita") debt, or for someone else's debt, is `contestar_cobranca`.
- A complaint only about the customer's name staying on a credit-bureau list (Serasa, SPC, SCR) after paying is `outro`.
- Near-duplicate template texts (the same complaint filed for several banks) are kept once.

## Ambiguous cases

If two readings are reasonable, add `"note": "..."` to the line, saying which reading you chose and why. Ambiguous examples are fine, but they must be labelled the same way every time.

## Mix to aim for (if the hand-written set grows)

- every intent at least 15 times
- about a third with traps
- among `renegociar` and `segunda_via` messages, about half missing at least one of their fields
- real-world style: slang, typos, voice-to-text errors, long rambling messages, amounts written out in words
