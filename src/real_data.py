"""Real-world test set from ConsumerBR (Consumidor.gov.br complaints, Zenodo record 18022568).

The complaint texts are NOT committed to this repo. We commit only the record IDs and our labels
(data/real_labels.jsonl); this script rebuilds the full test file from your own copy of the corpus.

  # 1. pick candidates (deterministic: fixed seed, keyword buckets as a rough stratifier)
  python src/real_data.py select --zip ConsumerBR.zip --out work/candidates_sample.jsonl --per-bucket 30

  # 2. after labelling: join labels back to the texts
  python src/real_data.py build --zip ConsumerBR.zip --labels data/real_labels.jsonl --out data/test_real.jsonl

Notes on the corpus: personal data is anonymised with tags like [NOME], [DATA], [MASCARADO];
most numbers (including money amounts) are masked as [MASCARADO]. A masked number is not in the
text, so its label is null (see data/LABELING.md).
"""
import argparse
import csv
import io
import json
import random
import re
import zipfile
from pathlib import Path

csv.field_size_limit(10**9)

# Companies where debt / billing complaints are common: banks, cards, lenders, collection agencies,
# credit bureaus, telecom and utilities.
COMPANY = re.compile(
    r"banco|bank|financ|cr[eé]d|cobran|recupera|ativos|serasa|nubank|ita[uú]|bradesco|santander|caixa|"
    r"\bpan\b|bmg|\binter\b|c6|picpay|mercado pago|neon|digio|losango|crefisa|omni|cart[aãõo]|pagbank|"
    r"pagseguro|boa vista|acordo certo|renner|riachuelo|sicoob|sicredi|banrisul|safra|agibank|creditas|"
    r"paschoalotto|ipanema|claro|vivo|\btim\b|\boi\b|sky|\bnet\b|enel|cemig|sabesp|light|copel|coelba|"
    r"equatorial|energisa",
    re.I,
)

# Rough keyword buckets, only to spread the sample. Final labels are assigned separately (see README).
BUCKETS = [
    ("segunda_via", r"segunda via|2[ªao.]? ?via|n[aã]o (recebi|chegou|consigo (emitir|gerar|baixar)).{0,30}(boleto|fatura)|(emitir|gerar|enviar|mandar).{0,20}boleto"),
    ("consultar_saldo", r"quanto (eu )?devo|saldo devedor|valor (total |atualizado )?da (minha )?d[ií]vida|valor para quita|extrato da d[ií]vida"),
    ("renegociar", r"renegoci|parcel|negociar|acordo|quitar|desconto"),
    ("cancelar", r"cancel"),
    ("contestar_cobranca", r"indevid|n[aã]o reconhe|j[aá] (paguei|quitei)|nunca (contratei|solicitei)|cobran"),
]


def stream(zip_path):
    with zipfile.ZipFile(zip_path) as z, z.open("ConsumerBR.csv") as raw:
        f = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")
        yield from csv.DictReader(f)


def bucket_of(text):
    for name, pat in BUCKETS:
        if re.search(pat, text, re.I):
            return name
    return "outro"


def select(args):
    rng = random.Random(args.seed)
    seen = {b: 0 for b, _ in BUCKETS} | {"outro": 0}
    keep = {b: [] for b in seen}  # reservoir sample per bucket
    for row in stream(args.zip):
        text = (row["reclamacao_labeled"] or "").strip()
        if not COMPANY.search(row["empresa"] or "") or not (args.min_len <= len(text) <= args.max_len):
            continue
        b = bucket_of(text)
        seen[b] += 1
        item = {"ID": row["ID"], "empresa": row["empresa"], "bucket": b, "message": text}
        if len(keep[b]) < args.per_bucket:
            keep[b].append(item)
        else:
            j = rng.randrange(seen[b])
            if j < args.per_bucket:
                keep[b][j] = item
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for b in keep:
            for item in keep[b]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("pool sizes:", seen)
    print(f"wrote {sum(map(len, keep.values()))} candidates to {args.out}")


def build(args):
    with open(args.labels, encoding="utf-8") as f:
        labels = [json.loads(line) for line in f if line.strip()]
    want = {str(r["ID"]) for r in labels}
    if len(want) != len(labels):
        raise SystemExit("duplicate IDs in the label file")
    texts = {}
    for row in stream(args.zip):
        if row["ID"] in want:
            texts[row["ID"]] = (row["reclamacao_labeled"] or "").strip()
            if len(texts) == len(want):
                break
    missing = [i for i in want if i not in texts]
    if missing:
        raise SystemExit(f"{len(missing)} IDs not found in the corpus, e.g. {missing[:3]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in labels:  # keep label-file order
            f.write(json.dumps({"id": r["id"], "message": texts[r["ID"]], "label": r["label"]}, ensure_ascii=False) + "\n")
    print(f"wrote {len(labels)} examples to {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--zip", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--per-bucket", type=int, default=30)
    s.add_argument("--min-len", type=int, default=40)
    s.add_argument("--max-len", type=int, default=500)
    s.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("build")
    b.add_argument("--zip", required=True)
    b.add_argument("--labels", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    select(args) if args.cmd == "select" else build(args)


if __name__ == "__main__":
    main()
