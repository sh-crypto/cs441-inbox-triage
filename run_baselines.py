"""Baselines for the Inbox Triage project (no GPU needed).

Usage: python run_baselines.py emails_clean.csv outdir

Models
  keyword   : hand-written keyword rules (proposal baseline)
  nb        : multinomial Naive Bayes on TF-IDF (subject + body)
  lr_text   : logistic regression on TF-IDF only
  lr_sender : logistic regression on TF-IDF + sender features

Threshold for `action_required` (proposal: tune on validation to hit recall >= 0.90)
  The validation set has only ~9 action emails, so a threshold tuned there is very noisy.
  We pool out-of-fold train predictions (5-fold, grouped by conversation_id) with the
  validation predictions (~100 action emails) and pick the highest threshold that still
  gives recall >= TARGET_RECALL on the pooled set.

Evaluation
  Test split (Sep 2026 on) plus bootstrap 95% CIs, and a secondary pooled "2026" set
  (val + test, models trained on train only) because test has very few action emails.

Also writes audit_test.csv: a SMALL sheet of test rows worth a glance
  (low-confidence labels, every action_required label, rows where a model disagrees with the
  LLM label, plus a random sample of agreeing rows to estimate the residual label error).
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

SEED = 0
TARGET_RECALL = 0.90
CLASSES = ["action_required", "event_info", "ignorable"]
ACTION = 0
N_BOOT = 2000
N_AGREE_SAMPLE = 15
CONF_DISAGREE = 0.80

ACTION_KW = re.compile(r"\b(due|deadline|required|action required|must|submit|register|reply|respond|"
                       r"complete|reminder|last chance|expires?|hold)\b", re.I)
PROMO_KW = re.compile(r"\b(unsubscribe|sale|discount|% off|sponsored|promotion|tickets?|hiring|"
                      r"job alert|hot job|new job|apply now|newsletter)\b", re.I)


def keyword_predict(texts):
    out = []
    for t in texts:
        if ACTION_KW.search(t):
            out.append(0)
        elif PROMO_KW.search(t):
            out.append(2)
        else:
            out.append(1)
    return np.array(out)


def numeric_block(df):
    return np.c_[df["is_illinois"].values, df["massmail_flag"].values, np.log1p(df["n_recipients"].values)]


def make_model(kind):
    text = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
    if kind == "nb":
        return Pipeline([("f", ColumnTransformer([("t", text, "text")])), ("c", MultinomialNB(alpha=0.3))])
    cols = [("t", text, "text")]
    if kind == "lr_sender":
        cols += [("d", OneHotEncoder(handle_unknown="ignore", min_frequency=3), ["sender_domain"]),
                 ("n", FunctionTransformer(numeric_block), ["is_illinois", "massmail_flag", "n_recipients"])]
    return Pipeline([("f", ColumnTransformer(cols)),
                     ("c", LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced"))])


def pred_with_threshold(p, t):
    other = np.argmax(p[:, 1:], axis=1) + 1
    return np.where(p[:, ACTION] >= t, ACTION, other)


def pick_threshold(p_pool, y_pool):
    pa = np.sort(p_pool[y_pool == ACTION, ACTION])[::-1]
    k = math.ceil(TARGET_RECALL * len(pa))
    return float(pa[k - 1])


def metrics(y, yhat):
    p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=[0, 1, 2], zero_division=0)
    return {"macro_f1": float(f.mean()),
            "action_precision": float(p[0]), "action_recall": float(r[0]), "action_f1": float(f[0]),
            "per_class_f1": [float(x) for x in f], "per_class_recall": [float(x) for x in r],
            "n_action": int((y == 0).sum()), "n": int(len(y)),
            "confusion": confusion_matrix(y, yhat, labels=[0, 1, 2]).tolist()}


def bootstrap(y, yhat, rng):
    rows = []
    n = len(y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if (y[i] == 0).sum() == 0:
            continue
        m = metrics(y[i], yhat[i])
        rows.append([m["macro_f1"], m["action_recall"], m["action_precision"]])
    a = np.array(rows)
    lo, hi = np.percentile(a, [2.5, 97.5], axis=0)
    return {"macro_f1_ci": [float(lo[0]), float(hi[0])],
            "action_recall_ci": [float(lo[1]), float(hi[1])],
            "action_precision_ci": [float(lo[2]), float(hi[2])]}


def main(inp, outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(inp)
    d["y"] = d["label"].map({c: i for i, c in enumerate(CLASSES)})
    tr, va, te = (d[d["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"])
    pooled26 = pd.concat([va, te], ignore_index=True)
    results = {"seed": SEED, "target_recall": TARGET_RECALL,
               "sizes": {"train": len(tr), "val": len(va), "test": len(te)}, "models": {}}

    # keyword baseline
    kw = {}
    for name, part in [("test", te), ("pooled_2026", pooled26)]:
        yh = keyword_predict(part["text"])
        kw[name] = metrics(part["y"].values, yh)
        kw[name].update(bootstrap(part["y"].values, yh, rng))
    results["models"]["keyword"] = {"threshold": None, **kw}

    test_probs = {}
    for kind in ["nb", "lr_text", "lr_sender"]:
        # out-of-fold train probabilities (grouped by thread)
        oof = np.zeros((len(tr), 3))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for a, b in cv.split(tr, tr["y"], groups=tr["conversation_id"]):
            m = make_model(kind).fit(tr.iloc[a], tr["y"].iloc[a])
            oof[b] = m.predict_proba(tr.iloc[b])
        model = make_model(kind).fit(tr, tr["y"])
        pv, pt = model.predict_proba(va), model.predict_proba(te)
        ppool = model.predict_proba(pooled26)
        t = pick_threshold(np.vstack([oof, pv]), np.r_[tr["y"].values, va["y"].values])
        t_val_only = pick_threshold(pv, va["y"].values)
        res = {"threshold": t, "threshold_if_tuned_on_val_only": t_val_only}
        for name, part, p in [("test", te, pt), ("pooled_2026", pooled26, ppool)]:
            y = part["y"].values
            for tag, yh in [("argmax", np.argmax(p, axis=1)), ("tuned", pred_with_threshold(p, t))]:
                m = metrics(y, yh)
                m.update(bootstrap(y, yh, rng))
                res[f"{name}_{tag}"] = m
        results["models"][kind] = res
        test_probs[kind] = pt

    (out / "results.json").write_text(json.dumps(results, indent=2))

    # markdown summary
    lines = ["| model | split | decision | macro-F1 [95% CI] | action recall [CI] | action precision [CI] | n_action |",
             "|---|---|---|---|---|---|---|"]

    def row(name, split, tag, m):
        lines.append(f"| {name} | {split} | {tag} | {m['macro_f1']:.3f} [{m['macro_f1_ci'][0]:.2f}, {m['macro_f1_ci'][1]:.2f}] | "
                     f"{m['action_recall']:.3f} [{m['action_recall_ci'][0]:.2f}, {m['action_recall_ci'][1]:.2f}] | "
                     f"{m['action_precision']:.3f} [{m['action_precision_ci'][0]:.2f}, {m['action_precision_ci'][1]:.2f}] | {m['n_action']} |")

    for split in ["test", "pooled_2026"]:
        row("keyword", split, "rules", results["models"]["keyword"][split])
        for kind in ["nb", "lr_text", "lr_sender"]:
            for tag in ["argmax", "tuned"]:
                row(kind, split, tag, results["models"][kind][f"{split}_{tag}"])
    lines.append("")
    lines.append("Thresholds (pooled OOF-train + val): " +
                 ", ".join(f"{k}={results['models'][k]['threshold']:.3f}" for k in ["nb", "lr_text", "lr_sender"]))
    (out / "results.md").write_text("\n".join(lines))

    # predictions + audit sheet (test only)
    best = "lr_sender"
    pt = test_probs[best]
    t = results["models"][best]["threshold"]
    pred = pred_with_threshold(pt, t)
    nb_pred = np.argmax(test_probs["nb"], axis=1)
    sheet = te[["id", "subject", "text", "label", "confidence", "reason"]].copy()
    sheet["model_pred"] = [CLASSES[i] for i in pred]
    sheet["nb_pred"] = [CLASSES[i] for i in nb_pred]
    sheet["p_action"] = pt[:, 0].round(3)
    sheet.drop(columns="text").assign(text_head=te["text"].str[:300]).to_csv(out / "preds_test.csv", index=False)

    # Flag only rows most likely to be label errors: low-confidence labels, every action_required
    # label (the class the recall target depends on), and rows where the logistic-regression model is
    # CONFIDENT (>= CONF_DISAGREE) in a different class than the LLM label.
    argmax_lr = np.argmax(pt, axis=1)
    conf_lr = pt.max(axis=1)
    confident_disagree = (argmax_lr != te["y"].values) & (conf_lr >= CONF_DISAGREE)
    flag = ((sheet["confidence"] == "low") | (sheet["label"] == "action_required") | confident_disagree)
    agree = sheet[~flag]
    sample = agree.sample(min(N_AGREE_SAMPLE, len(agree)), random_state=SEED)
    audit = pd.concat([sheet[flag].assign(why="flagged"), sample.assign(why="random_agree")])
    audit = audit.assign(text_head=audit["text"].str[:300])
    audit = audit[["id", "why", "subject", "text_head", "label", "reason", "model_pred", "nb_pred", "p_action"]]
    audit["human_label"] = ""
    audit.to_csv(out / "audit_test.csv", index=False)
    print(f"audit rows: {len(audit)} (flagged {int(flag.sum())}, random agree {len(sample)})")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
