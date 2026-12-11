"""Clean, dedupe and time-split emails.csv for the CS 441 email classifier.

Usage: python prepare.py emails.csv emails_clean.csv [--start YYYY-MM-DD]

- Strips invisible preheader padding (U+034F etc.) from bodies.
- Drops exact duplicates on (subject, first 500 chars of body), keeping the newest.
- Drops sender_name (anonymization).
- Adds a time-based split: test = Sep 2026 onward, val = Mar-Aug 2026, train = earlier.
  Threads are kept in one split (each conversation_id takes the split of its newest email).
"""
import argparse
import re

import pandas as pd

INVISIBLE = r"[͏​-‏­ ﻿\xa0⁠⁣]+"
TEST_START = "2026-09-01"
VAL_START = "2026-03-01"


def clean(text):
    text = re.sub(INVISIBLE, " ", str(text) if pd.notna(text) else "")
    return re.sub(r"\s+", " ", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--start", help="keep only emails received on/after this date")
    a = ap.parse_args()

    df = pd.read_csv(a.inp)
    df["received"] = pd.to_datetime(df["received"])
    df = df.sort_values("received", ascending=False)
    df["subject"] = df["subject"].fillna("").str.strip()
    df["body"] = df["body"].map(clean)
    n0 = len(df)

    key = df["subject"].str.lower() + "|" + df["body"].str[:500].str.lower()
    df = df[~key.duplicated(keep="first")]
    print(f"dedupe: {n0} -> {len(df)} rows")

    if a.start:
        df = df[df["received"] >= a.start]
        print(f"window from {a.start}: {len(df)} rows")

    df = df.drop(columns=["sender_name"], errors="ignore")

    newest = df.groupby("conversation_id")["received"].transform("max")
    df["split"] = "train"
    df.loc[newest >= VAL_START, "split"] = "val"
    df.loc[newest >= TEST_START, "split"] = "test"
    print(df["split"].value_counts().to_string())

    df["label"] = ""
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
