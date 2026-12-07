import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import evaluate  # noqa: E402
import generate_data  # noqa: E402
import schema  # noqa: E402


# ---------- (1) schema.parse_output ----------


def test_parse_output_clean_json():
    raw = '{"intent": "renegociar", "valor": 1200, "parcelas": 6, "dia_vencimento": 10}'
    obj, ok = schema.parse_output(raw)
    assert ok is True
    assert obj == {"intent": "renegociar", "valor": 1200, "parcelas": 6, "dia_vencimento": 10}


def test_parse_output_wrapped_in_prose_and_code_fences():
    prose = 'Aqui está o JSON: {"intent": "outro", "valor": null} espero ter ajudado.'
    obj, ok = schema.parse_output(prose)
    assert ok is True
    assert obj == {"intent": "outro", "valor": None}

    fenced = '```json\n{"intent": "segunda_via", "valor": 340.0}\n```'
    obj, ok = schema.parse_output(fenced)
    assert ok is True
    assert obj == {"intent": "segunda_via", "valor": 340.0}


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "sem json aqui",
        '{"intent": "outro",}',
        '{"intent": "outro"',
    ],
)
def test_parse_output_invalid_json(raw):
    obj, ok = schema.parse_output(raw)
    assert obj is None
    assert ok is False


@pytest.mark.parametrize("raw", ["[1, 2, 3]", '"texto"', "123", "true", "null"])
def test_parse_output_non_dict_json(raw):
    obj, ok = schema.parse_output(raw)
    assert obj is None
    assert ok is False


# ---------- (2) evaluate.norm ----------


def test_norm_valor_equivalence_and_decimal_comma():
    assert evaluate.norm("valor", 1200) == evaluate.norm("valor", 1200.0) == evaluate.norm("valor", "1200")
    assert evaluate.norm("valor", "1200") == 1200.0
    assert evaluate.norm("valor", "89,90") == 89.9
    assert evaluate.norm("valor", "R$ 89,90") == 89.9
    assert evaluate.norm("valor", "1.200,50") == 1200.5


@pytest.mark.parametrize("value", [None, "", "null"])
def test_norm_null_values(value):
    for field in schema.FIELDS:
        assert evaluate.norm(field, value) is None


def test_norm_intent_case_insensitive():
    assert evaluate.norm("intent", "Renegociar") == "renegociar"
    assert evaluate.norm("intent", "  SEGUNDA_VIA  ") == "segunda_via"


# ---------- (3) evaluate.score ----------


def test_score_metrics_missing_pred_and_errors():
    gold = [
        {
            "id": "1",
            "message": "parcelar 1200 em 6x dia 10",
            "label": {"intent": "renegociar", "valor": 1200.0, "parcelas": 6, "dia_vencimento": 10},
        },
        {
            "id": "2",
            "message": "cobranca de 89,90 errada",
            "label": {"intent": "contestar_cobranca", "valor": 89.9, "parcelas": None, "dia_vencimento": None},
        },
        {
            "id": "3",
            "message": "acordo de 500 em 4x dia 15",
            "label": {"intent": "renegociar", "valor": 500.0, "parcelas": 4, "dia_vencimento": 15},
        },
    ]
    preds = [
        {
            "id": "1",
            "valid_json": True,
            "pred": {"intent": "RENEGOCIAR", "valor": "1200", "parcelas": "6", "dia_vencimento": 10.0},
            "raw": '{"intent": "RENEGOCIAR", "valor": "1200", "parcelas": "6", "dia_vencimento": 10.0}',
        },
        {
            "id": "2",
            "valid_json": True,
            "pred": {"intent": "contestar_cobranca", "valor": 99.0, "parcelas": None, "dia_vencimento": None},
            "raw": '{"intent": "contestar_cobranca", "valor": 99.0}',
        },
        # id "3" intentionally missing
    ]

    metrics, errors = evaluate.score(gold, preds)

    assert metrics["exact_match"] == pytest.approx(1 / 3)
    assert metrics["valid_json"] == pytest.approx(2 / 3)
    assert metrics["acc_intent"] == pytest.approx(2 / 3)
    assert metrics["acc_valor"] == pytest.approx(1 / 3)
    assert metrics["acc_parcelas"] == pytest.approx(2 / 3)
    assert metrics["acc_dia_vencimento"] == pytest.approx(2 / 3)

    assert [e["id"] for e in errors] == ["2", "3"]
    assert errors[0]["gold"] == gold[1]["label"]
    assert errors[0]["raw"] == preds[1]["raw"]
    assert errors[1]["gold"] == gold[2]["label"]
    assert errors[1]["raw"] is None


# ---------- (4) evaluate.bootstrap_ci ----------


def test_bootstrap_ci_all_ones_bounds_and_determinism():
    assert evaluate.bootstrap_ci([1, 1, 1, 1, 1]) == (1.0, 1.0)

    flags = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    lo, hi = evaluate.bootstrap_ci(flags, n_boot=500, seed=42)
    assert 0.0 <= lo <= hi <= 1.0
    assert evaluate.bootstrap_ci(flags, n_boot=500, seed=42) == (lo, hi)


# ---------- (5) generate_data ----------


def test_sample_label_respects_fields_by_intent():
    rng = random.Random(0)
    for _ in range(200):
        label = generate_data.sample_label(rng)
        assert label["intent"] in schema.INTENTS
        assert set(label.keys()) == set(schema.FIELDS)
        allowed = set(generate_data.FIELDS_BY_INTENT[label["intent"]])
        for field in ("valor", "parcelas", "dia_vencimento"):
            if field not in allowed:
                assert label[field] is None


def test_template_message_deterministic_for_seed():
    label = {"intent": "renegociar", "valor": 1200.5, "parcelas": 6, "dia_vencimento": 10}
    msg1 = generate_data.template_message(label, random.Random(7))
    msg2 = generate_data.template_message(label, random.Random(7))
    assert msg1 == msg2
    assert isinstance(msg1, str) and len(msg1) > 0


def test_numbers_present():
    label = {"intent": "renegociar", "valor": 1200.5, "parcelas": 6, "dia_vencimento": 10}
    assert generate_data.numbers_present("quero parcelar R$ 1.200,50 em 6x dia 10", label) is True
    assert generate_data.numbers_present("quero parcelar em 6x dia 10", label) is False
    assert generate_data.numbers_present("quero parcelar R$ 1.200,50 dia 10", label) is False
    assert generate_data.numbers_present("quero parcelar R$ 1.200,50 em 6x", label) is False


# ---------- (6) data/test.jsonl ----------


def test_data_test_jsonl_integrity():
    path = ROOT / "data" / "test.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 0

    rows = [json.loads(line) for line in lines]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))

    for row in rows:
        label = row["label"]
        assert set(label.keys()) == set(schema.FIELDS)
        assert label["intent"] in schema.INTENTS
        day = label["dia_vencimento"]
        assert day is None or (isinstance(day, int) and not isinstance(day, bool) and 1 <= day <= 31)
