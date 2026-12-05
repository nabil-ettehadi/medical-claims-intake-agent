"""Stratified dev/eval split.

The split only touches data/manifest.csv and data/splits/*.txt - the PDFs and
answer keys are never modified, so you can re-split at any time:

    python -m generator split --n-dev 80 --seed 3
"""

import csv
import random
from collections import defaultdict
from pathlib import Path


def _largest_remainder(sizes, n_total, rng):
    """Integer quotas proportional to sizes that sum exactly to n_total."""
    total = sum(sizes.values())
    if total == 0:
        return {k: 0 for k in sizes}
    raw = {k: v * n_total / total for k, v in sizes.items()}
    quotas = {k: int(r) for k, r in raw.items()}
    rest = n_total - sum(quotas.values())
    keys = list(sizes)
    rng.shuffle(keys)  # random tie-breaking
    keys.sort(key=lambda k: raw[k] - quotas[k], reverse=True)
    for k in keys[:rest]:
        quotas[k] += 1
    return quotas


def _allocate(records, n, keys, rng):
    """Pick n records, balancing keys[0] first, then keys[1], ... recursively."""
    if n <= 0:
        return []
    if not keys:
        pool = list(records)
        rng.shuffle(pool)
        return pool[:n]
    groups = defaultdict(list)
    for r in records:
        groups[str(r[keys[0]])].append(r)
    quotas = _largest_remainder({k: len(v) for k, v in sorted(groups.items())}, n, rng)
    chosen = []
    for k in sorted(groups):
        chosen += _allocate(groups[k], quotas[k], keys[1:], rng)
    return chosen


def assign_split(records, n_dev, seed, stratify_on):
    if not 0 <= n_dev <= len(records):
        raise ValueError(f"n_dev must be between 0 and {len(records)}")
    rng = random.Random(f"split:{seed}")
    dev = {r["claim_id"] for r in _allocate(records, n_dev, list(stratify_on), rng)}
    for r in records:
        r["split"] = "dev" if r["claim_id"] in dev else "eval"
    return records


def write_split(data_dir, records):
    data_dir = Path(data_dir)
    (data_dir / "splits").mkdir(parents=True, exist_ok=True)
    for name in ("dev", "eval"):
        ids = sorted(r["claim_id"] for r in records if r["split"] == name)
        (data_dir / "splits" / f"{name}.txt").write_text("".join(i + "\n" for i in ids),
                                                         encoding="utf-8", newline="\n")
    write_manifest(data_dir / "manifest.csv", records)


MANIFEST_COLUMNS = ["claim_id", "split", "form_type", "setting", "scenario", "payer_category",
                    "payer_name", "difficulty", "has_planted_issues", "n_planted_issues",
                    "planted_issue_types", "page_count", "n_service_lines", "n_diagnoses",
                    "has_secondary_insurance", "total_charges", "pdf_path", "ground_truth_path"]


def write_manifest(path, records):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in sorted(records, key=lambda r: r["claim_id"]):
            w.writerow({k: r.get(k) for k in MANIFEST_COLUMNS})


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def split_summary(records, keys):
    lines = []
    for key in keys:
        counts = defaultdict(lambda: {"dev": 0, "eval": 0})
        for r in records:
            counts[str(r[key])][r["split"]] += 1
        lines.append(f"\n{key}:")
        lines.append(f"  {'value':<22}{'dev':>6}{'eval':>6}{'dev %':>8}")
        for v in sorted(counts):
            d, e = counts[v]["dev"], counts[v]["eval"]
            lines.append(f"  {v:<22}{d:>6}{e:>6}{100 * d / max(1, d + e):>7.0f}%")
    return "\n".join(lines)
