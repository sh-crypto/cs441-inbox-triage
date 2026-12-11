"""Agreement metrics for the CS 441 email labels.

Usage:
  python kappa.py kappa_blind.csv emails_labeled.csv          # human-human and human-Claude kappa
  python kappa.py --review review_queue.csv                   # Claude vs. your review decisions

kappa_blind.csv: fill label_shrey and label_mihika (action_required / event_info / ignorable)
WITHOUT looking at emails_labeled.csv first. Leave a column blank if only one of you labels.
review_queue.csv: fill human_label for each row (copy Claude's label if you agree).
"""
import sys
from collections import Counter

import pandas as pd

CLASSES = ["action_required", "event_info", "ignorable"]


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def report(name, a, b):
    pairs = [(x.strip(), y.strip()) for x, y in zip(a, b)
             if isinstance(x, str) and isinstance(y, str) and x.strip() and y.strip()]
    if not pairs:
        print(f"{name}: no rows labeled yet")
        return
    bad = {v for p in pairs for v in p} - set(CLASSES)
    if bad:
        print(f"{name}: unknown labels {bad}, fix spelling first")
        return
    x, y = zip(*pairs)
    k, po = cohen_kappa(x, y)
    print(f"{name}: n={len(x)}  agreement={po:.1%}  Cohen's kappa={k:.3f}")
    print(pd.crosstab(pd.Series(x, name="rows"), pd.Series(y, name="cols")), "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--review":
        q = pd.read_csv(sys.argv[2], dtype=str)
        report("Claude vs human (review queue)", q["label"], q["human_label"])
    else:
        kb = pd.read_csv(sys.argv[1], dtype=str)
        lab = pd.read_csv(sys.argv[2], dtype=str)[["id", "label"]]
        kb = kb.merge(lab, on="id", how="left")
        report("Shrey vs Mihika", kb["label_shrey"], kb["label_mihika"])
        report("Shrey vs Claude", kb["label_shrey"], kb["label"])
        report("Mihika vs Claude", kb["label_mihika"], kb["label"])
