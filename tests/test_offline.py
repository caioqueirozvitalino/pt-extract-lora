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


def test_template_v1_and_v2_keep_every_labelled_number():
    """Every number in the label must appear in the generated message (no silent label noise)."""
    rng = random.Random(1)
    for gen in (generate_data.template_message, generate_data.template_message_v2):
        for _ in range(3000):
            label = generate_data.sample_label(rng)
            msg = gen(label, rng)
            assert "{" not in msg and "}" not in msg, msg
            assert generate_data.numbers_present(msg, label), (gen.__name__, label, msg)


def test_templates_v2_cover_every_intent_and_extend_v1():
    assert set(generate_data.TEMPLATES_V2) == set(schema.INTENTS)
    for intent, v1 in generate_data.TEMPLATES.items():
        assert generate_data.TEMPLATES_V2[intent][: len(v1)] == v1
    assert len(generate_data.TEMPLATES_V2["outro"]) >= 15
    for intent, fields in generate_data.FIELDS_BY_INTENT.items():
        if "dia_vencimento" in fields:
            assert intent in generate_data.DUE_PHRASES
    assert set(generate_data.TRAP_CONTEXTS) == set(schema.INTENTS)


# ---------- real_data: committed labels for the ConsumerBR test set ----------


def test_real_labels_integrity():
    rows = [json.loads(l) for l in (ROOT / "data" / "real_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) >= 100
    assert len({r["id"] for r in rows}) == len(rows) == len({r["ID"] for r in rows})
    for r in rows:
        assert set(r) <= {"id", "ID", "label", "note"}  # complaint texts are never committed
        assert isinstance(r["ID"], str)
        assert set(r["label"]) == set(schema.FIELDS) and r["label"]["intent"] in schema.INTENTS
        assert '"' not in r.get("note", "")  # notes never quote the complaint


def _tiny_corpus(tmp_path):
    import csv as _csv
    import io as _io
    import zipfile as _zip

    buf = _io.StringIO()
    w = _csv.writer(buf)
    w.writerow(["ID", "empresa", "reclamacao_labeled"])
    w.writerow(["a1", "Banco X", "preciso da segunda via do boleto, nao chegou no email"])
    w.writerow(["a2", "Padaria", "o pao estava frio e ninguem resolveu o problema"])
    w.writerow(["a3", "Banco X", "quero parcelar a divida do cartao em 6 vezes"])
    path = tmp_path / "ConsumerBR.zip"
    with _zip.ZipFile(path, "w") as z:
        z.writestr("ConsumerBR.csv", buf.getvalue())
    return path


def _run(argv):
    import real_data

    old = sys.argv
    sys.argv = ["real_data.py", *argv]
    try:
        real_data.main()
    finally:
        sys.argv = old


def test_real_data_select_and_build(tmp_path):
    corpus = _tiny_corpus(tmp_path)
    out = tmp_path / "work" / "cand.jsonl"  # parent folder does not exist yet
    _run(["select", "--zip", str(corpus), "--out", str(out), "--min-len", "10"])
    cands = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert {c["ID"] for c in cands} == {"a1", "a3"}  # the bakery is not a finance company

    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"id": "r001", "ID": "a3", "label": {"intent": "renegociar", "valor": None, "parcelas": 6, "dia_vencimento": None}}) + "\n", encoding="utf-8")
    built = tmp_path / "test_real.jsonl"
    _run(["build", "--zip", str(corpus), "--labels", str(labels), "--out", str(built)])
    row = json.loads(built.read_text(encoding="utf-8"))
    assert row["id"] == "r001" and "parcelar" in row["message"]

    labels.write_text(json.dumps({"id": "r001", "ID": "missing", "label": {}}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _run(["build", "--zip", str(corpus), "--labels", str(labels), "--out", str(built)])


def test_real_data_buckets():
    import real_data

    assert real_data.bucket_of("preciso da segunda via do boleto") == "segunda_via"
    assert real_data.bucket_of("quero parcelar a divida") == "renegociar"
    assert real_data.bucket_of("quanto eu devo hoje?") == "consultar_saldo"
    assert real_data.bucket_of("quero cancelar o plano") == "cancelar"
    assert real_data.bucket_of("cobranca indevida na fatura") == "contestar_cobranca"
    assert real_data.bucket_of("vcs abrem sabado?") == "outro"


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
