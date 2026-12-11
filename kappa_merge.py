"""Compute Cohen's kappa between the two human annotators (Shrey vs Mihika).

Usage (put kappa.py in the same folder):
  python kappa_merge.py kappa_shrey.csv kappa_mihika.csv

kappa_shrey.csv  : kappa_sheet.csv with the label_shrey column filled in (by Shrey, alone)
kappa_mihika.csv : kappa_sheet.csv with the label_mihika column filled in (by Mihika, alone)

Prints the agreement table and kappa, and writes kappa_disagreements.csv
(rows where the two annotators differ) to refine the labeling guide.
"""
import sys

import pandas as pd

from kappa import CLASSES, report


def norm(s):
    return s.astype("string").str.strip().str.lower().str.replace(" ", "_")


def main(a_path, b_path):
    a = pd.read_csv(a_path, dtype=str)
    b = pd.read_csv(b_path, dtype=str)
    m = a[["id", "subject", "label_shrey"]].merge(b[["id", "label_mihika"]], on="id")
    for c in ["label_shrey", "label_mihika"]:
        m[c] = norm(m[c])
    print(f"{len(m)} rows; blank Shrey: {m['label_shrey'].isna().sum()}, blank Mihika: {m['label_mihika'].isna().sum()}")
    report("Shrey vs Mihika", m["label_shrey"], m["label_mihika"])
    diff = m[m["label_shrey"] != m["label_mihika"]]
    diff.to_csv("kappa_disagreements.csv", index=False)
    print(f"{len(diff)} rows where Shrey and Mihika differ -> kappa_disagreements.csv")
    print("valid labels:", CLASSES)


if __name__ == "__main__":
    main(*sys.argv[1:3])
