"""Score one or more prediction files against the hand-labeled test set.

Usage:
  python src/evaluate.py --test data/test.jsonl \
      --pred base=results/pred_base.jsonl lora=results/pred_lora.jsonl api=results/pred_api.jsonl \
      --errors results/errors.md

Prints a markdown table you can paste into the README.
"""
import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))
from schema import FIELDS  # noqa: E402


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(field, v):
    """Normalize so 1200, 1200.0 and "1200" compare equal; money compared to the cent."""
    if v is None or v == "" or v == "null":
        return None
    if field == "intent":
        return str(v).strip().lower()
    s = str(v).replace("R$", "").strip()
    if "," in s:  # Brazilian format: "1.200,50" -> "1200.50"
        s = s.replace(".", "").replace(",", ".")
    try:
        x = float(s)
    except ValueError:
        return str(v)
    return round(x, 2) if field == "valor" else int(x)


def bootstrap_ci(flags, n_boot=2000, seed=0):
    """95% bootstrap interval for the mean of 0/1 flags. Shows how much a small test set can be trusted."""
    if not flags:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(flags)
    means = sorted(sum(rng.choices(flags, k=n)) / n for _ in range(n_boot))
    lo = int(0.025 * n_boot)
    return means[lo], means[n_boot - 1 - lo]


def score(gold_rows, pred_rows):
    preds = {p["id"]: p for p in pred_rows}
    n = len(gold_rows)
    hits = {f: 0 for f in FIELDS}
    exact = valid = 0
    lat, cost, errors, exact_flags = [], 0.0, [], []
    for i, g in enumerate(gold_rows):
        gid = g.get("id", i)
        p = preds.get(gid, {})
        pred = p.get("pred") or {}
        valid += bool(p.get("valid_json"))
        lat.append(p.get("latency_s", 0.0))
        cost += p.get("cost_usd", 0.0)
        ok_all = True
        for f in FIELDS:
            ok = norm(f, pred.get(f)) == norm(f, g["label"].get(f))
            hits[f] += ok
            ok_all &= ok
        exact += ok_all
        exact_flags.append(int(ok_all))
        if not ok_all:
            errors.append({"id": gid, "message": g["message"], "gold": g["label"], "raw": p.get("raw")})
    lat_sorted = sorted(lat) or [0.0]
    return {
        "valid_json": valid / n,
        **{f"acc_{f}": hits[f] / n for f in FIELDS},
        "exact_match": exact / n,
        "exact_match_95ci": bootstrap_ci(exact_flags),
        "p50_latency_s": statistics.median(lat_sorted),
        "p95_latency_s": lat_sorted[int(0.95 * (len(lat_sorted) - 1))],
        "cost_per_1k_usd": 1000 * cost / n,
    }, errors


def fmt_cell(col, v):
    if col.endswith("_95ci"):
        return f"{100 * v[0]:.0f}–{100 * v[1]:.0f}%"
    if "latency" in col or "cost" in col:
        return f"{v:.3f}"
    return f"{100 * v:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--pred", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--errors", default=None, help="write misses to this markdown file")
    args = ap.parse_args()

    gold = load_jsonl(args.test)
    results, all_errors = {}, {}
    for item in args.pred:
        name, path = item.split("=", 1)
        results[name], all_errors[name] = score(gold, load_jsonl(path))

    cols = list(next(iter(results.values())).keys())
    print("| model | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, r in results.items():
        cells = [fmt_cell(c, r[c]) for c in cols]
        print(f"| {name} | " + " | ".join(cells) + " |")

    if args.errors:
        with open(args.errors, "w", encoding="utf-8") as f:
            for name, errs in all_errors.items():
                f.write(f"## {name} ({len(errs)} misses)\n\n")
                for e in errs[:30]:
                    f.write(f"- **{e['id']}** `{e['message']}`\n  - gold: `{json.dumps(e['gold'], ensure_ascii=False)}`\n  - raw: `{e['raw']}`\n")
                f.write("\n")
        print(f"\nerrors written to {args.errors}")


if __name__ == "__main__":
    main()
