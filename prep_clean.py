"""Clean emails_labeled.csv for modeling and sharing.

Usage: python prep_clean.py emails_labeled.csv emails_clean.csv

- Removes URLs (incl. urldefense tracking links, which carry tokens) and mailto/tel remnants.
- Scrubs names of the two team members (add more in EXTRA_NAMES).
- Builds `text` = subject + " [SEP] " + cleaned body (first MAX_CHARS characters).
- Adds simple tabular features: massmail_flag, is_illinois (kept), sender_domain (kept).
"""
import re
import sys

import pandas as pd

MAX_CHARS = 2000
EXTRA_NAMES = ["Shreyansh", "Golyan", "Shrey", "Mihika", "Hemrajani"]

URL = re.compile(r"<?\b(?:https?://|www\.)[^\s>]*>?", re.I)
SECRET = re.compile(r"\b(password|passcode|passwd|security code|verification code|code)\s*(?:is\s*:?|:)\s*\S+", re.I)
BIGNUM = re.compile(r"\b\d{6,}\b")  # codes, meeting ids, phone-like runs
MAILTO = re.compile(r"<(?:mailto|tel):[^>]*>", re.I)
NAMES = re.compile(r"\b(" + "|".join(EXTRA_NAMES) + r")\b", re.I)
LONGTOKEN = re.compile(r"\b[A-Za-z0-9_\-]{30,}\b")  # leftover ids / tokens


def clean(text):
    t = "" if pd.isna(text) else str(text)
    t = URL.sub(" ", t)
    t = MAILTO.sub(" ", t)
    t = SECRET.sub(" [REDACTED] ", t)
    t = BIGNUM.sub(" [NUM] ", t)
    t = NAMES.sub("[NAME]", t)
    t = LONGTOKEN.sub(" ", t)
    t = re.sub(r"[_\-=]{4,}", " ", t)          # divider lines
    t = re.sub(r"<\s*>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main(inp, out):
    d = pd.read_csv(inp)
    d["subject"] = d["subject"].fillna("").map(clean)
    d["body_clean"] = d["body"].map(clean).str[:MAX_CHARS]
    d["text"] = d["subject"] + " [SEP] " + d["body_clean"]
    d["massmail_flag"] = d["subject"].str.contains("MASSMAIL", case=False).astype(int)
    d = d.drop(columns=["body"])
    d.to_csv(out, index=False)
    print(f"wrote {out}: {len(d)} rows; median cleaned body chars = {d['body_clean'].str.len().median():.0f}")
    print("rows with <50 chars of body after cleaning:", (d["body_clean"].str.len() < 50).sum())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
