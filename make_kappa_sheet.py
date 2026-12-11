"""Build a balanced, blind sheet for the human Cohen's kappa.

Usage: python make_kappa_sheet.py emails_clean.csv kappa_sheet.csv

- Draws PER_CLASS emails for each class (by the LLM pre-label) from train + val only (never test),
  skipping emails with almost no body text.
- Shuffles them, so classes are not grouped, and does NOT include the pre-label.
- Columns: id, sender_domain, subject, text_head (first 600 cleaned chars), label_shrey, label_mihika.

Because the sample is balanced by the LLM label, the class mix is not the inbox's natural mix
(about 7% action_required). Say so when you report the kappa.
"""
import sys

import pandas as pd

SEED = 0
PER_CLASS = 20
CLASSES = ["action_required", "event_info", "ignorable"]


def main(inp, out):
    d = pd.read_csv(inp)
    pool = d[d["split"].isin(["train", "val"]) & (d["body_clean"].fillna("").str.len() >= 50)]
    parts = [pool[pool["label"] == c].sample(PER_CLASS, random_state=SEED) for c in CLASSES]
    s = pd.concat(parts).sample(frac=1, random_state=SEED)
    s["text_head"] = s["body_clean"].str[:600]
    s["label_shrey"] = ""
    s["label_mihika"] = ""
    s[["id", "sender_domain", "subject", "text_head", "label_shrey", "label_mihika"]].to_csv(out, index=False)
    print(f"wrote {out}: {len(s)} rows ({PER_CLASS} per class by LLM label), shuffled, labels hidden")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
