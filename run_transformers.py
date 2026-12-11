"""Embeddings + logistic regression, and DistilBERT fine-tuning (run on Colab with a GPU).

NOT TESTED by the author's environment (no GPU / no model download there) -- run the `embed`
mode first, it is the cheaper one, and read any error before running `finetune`.

Colab:
  1. Runtime > Change runtime type > T4 GPU
  2. Upload emails_clean.csv, run_baselines.py and this file to /content
  3. !pip -q install transformers        (usually preinstalled)
  4. !python run_transformers.py embed    emails_clean.csv out_embed
     !python run_transformers.py finetune emails_clean.csv out_ft

Uses the same threshold rule, metrics and bootstrap CIs as run_baselines.py (imported from it).
Fine-tune: DistilBERT [CLS] concatenated with sender features -> linear layer, class-weighted loss.
The threshold comes from 5-fold out-of-fold train predictions (seed 0) pooled with validation
predictions; it is then applied to 3 seeds on test so you can report mean and spread.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from run_baselines import CLASSES, SEED, bootstrap, metrics, pick_threshold, pred_with_threshold

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FT_MODEL = "distilbert-base-uncased"
MAX_LEN = 256
EPOCHS, LR, BATCH = 4, 2e-5, 16
FT_SEEDS = [0, 1, 2]
# Optional switches (extra command-line words after outdir); defaults reproduce the original runs:
#   noweight : no class weighting (ablation)      nosender : text only, no sender features (ablation)
#   fast     : finetune only -- skip the 5-fold OOF runs, take the threshold from validation alone
FLAGS = set(sys.argv[4:])


def load(path):
    d = pd.read_csv(path)
    d["y"] = d["label"].map({c: i for i, c in enumerate(CLASSES)})
    parts = [d[d["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]]
    return parts


def make_tab(df, domains):
    if "nosender" in FLAGS:
        return np.zeros((len(df), 1), dtype=np.float32)
    dom = np.stack([(df["sender_domain"] == x).values for x in domains] +
                   [~df["sender_domain"].isin(domains).values], axis=1).astype(np.float32)
    num = np.c_[df["is_illinois"], df["massmail_flag"], np.log1p(df["n_recipients"])].astype(np.float32)
    return np.hstack([num, dom])


def top_domains(train, k=25):
    return train["sender_domain"].value_counts().index[:k].tolist()


def evaluate(pt, ppool, y_te, y_pool, t, rng):
    out = {}
    for name, p, y in [("test", pt, y_te), ("pooled_2026", ppool, y_pool)]:
        for tag, yh in [("argmax", p.argmax(1)), ("tuned", pred_with_threshold(p, t))]:
            m = metrics(y, yh)
            m.update(bootstrap(y, yh, rng))
            out[f"{name}_{tag}"] = m
    return out


# ---------------------------------------------------------------- embeddings + LR
@torch.no_grad()
def embed(texts, bs=64):
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
    mdl = AutoModel.from_pretrained(EMBED_MODEL).to(DEV).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEV)
        h = mdl(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1)
        e = (h * m).sum(1) / m.sum(1)
        out.append(nn.functional.normalize(e, dim=1).cpu().numpy())
    return np.vstack(out)


def run_embed(inp, outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tr, va, te = load(inp)
    pool = pd.concat([va, te], ignore_index=True)
    doms = top_domains(tr)
    feats = {n: np.hstack([embed(p["text"].tolist()), make_tab(p, doms)]) for n, p in
             [("tr", tr), ("va", va), ("te", te), ("pool", pool)]}

    def fit(X, y):
        return LogisticRegression(C=2.0, max_iter=3000, class_weight=(None if "noweight" in FLAGS else "balanced")).fit(X, y)

    oof = np.zeros((len(tr), 3))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for a, b in cv.split(tr, tr["y"], groups=tr["conversation_id"]):
        oof[b] = fit(feats["tr"][a], tr["y"].iloc[a]).predict_proba(feats["tr"][b])
    model = fit(feats["tr"], tr["y"])
    pv, pt = model.predict_proba(feats["va"]), model.predict_proba(feats["te"])
    t = pick_threshold(np.vstack([oof, pv]), np.r_[tr["y"].values, va["y"].values])
    # save per-email probabilities (rows follow the split order in row_order.json) for later analysis
    np.save(out / "oof_train_probs.npy", oof)
    np.save(out / "val_probs.npy", pv)
    np.save(out / "test_probs.npy", pt)
    (out / "row_order.json").write_text(json.dumps({n: p["id"].astype(str).tolist() for n, p in
                                                    [("train", tr), ("val", va), ("test", te)]}))
    res = {"model": EMBED_MODEL + " + LR", "flags": sorted(FLAGS), "threshold": t,
           **evaluate(pt, model.predict_proba(feats["pool"]), te["y"].values, pool["y"].values, t, rng)}
    (out / "results_embed.json").write_text(json.dumps(res, indent=2))
    for k in ["test_argmax", "test_tuned", "pooled_2026_argmax", "pooled_2026_tuned"]:
        m = res[k]
        print(f"{k}: macroF1={m['macro_f1']:.3f} {m['macro_f1_ci']}  action recall={m['action_recall']:.3f} "
              f"precision={m['action_precision']:.3f}  n_action={m['n_action']}")


# ---------------------------------------------------------------- DistilBERT fine-tune
class Clf(nn.Module):
    def __init__(self, n_tab):
        super().__init__()
        self.enc = AutoModel.from_pretrained(FT_MODEL)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(self.enc.config.hidden_size + n_tab, 3)

    def forward(self, ids, mask, tab):
        cls = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.head(self.drop(torch.cat([cls, tab], dim=1)))


def encode(tok, df, doms):
    e = tok(df["text"].tolist(), truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
    return e["input_ids"], e["attention_mask"], torch.tensor(make_tab(df, doms))


def train_predict(train_df, pred_dfs, doms, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(FT_MODEL)
    ids, mask, tab = (x.to(DEV) for x in encode(tok, train_df, doms))
    y = torch.tensor(train_df["y"].values).to(DEV)
    counts = np.bincount(train_df["y"].values, minlength=3)
    w = torch.tensor(len(train_df) / (3 * counts), dtype=torch.float32).to(DEV)
    if "noweight" in FLAGS:
        w = torch.ones(3, dtype=torch.float32).to(DEV)
    model = Clf(tab.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(train_df) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    lossf = nn.CrossEntropyLoss(weight=w)
    model.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(len(train_df), device=DEV)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            loss = lossf(model(ids[b], mask[b], tab[b]), y[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
    model.eval()
    outs = []
    with torch.no_grad():
        for df in pred_dfs:
            i2, m2, t2 = (x.to(DEV) for x in encode(tok, df, doms))
            p = []
            for i in range(0, len(df), 64):
                p.append(torch.softmax(model(i2[i:i + 64], m2[i:i + 64], t2[i:i + 64]), dim=1).cpu().numpy())
            outs.append(np.vstack(p))
    del model
    torch.cuda.empty_cache()
    return outs


def run_finetune(inp, outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tr, va, te = load(inp)
    pool = pd.concat([va, te], ignore_index=True)
    doms = top_domains(tr)

    oof = None if "fast" in FLAGS else np.zeros((len(tr), 3))
    if oof is not None:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for k, (a, b) in enumerate(cv.split(tr, tr["y"], groups=tr["conversation_id"])):
            print("OOF fold", k + 1, "of 5", flush=True)
            oof[b] = train_predict(tr.iloc[a].reset_index(drop=True), [tr.iloc[b].reset_index(drop=True)], doms, SEED)[0]
        np.save(out / "oof_train_probs.npy", oof)
    (out / "row_order.json").write_text(json.dumps({n: p["id"].astype(str).tolist() for n, p in
                                                    [("train", tr), ("val", va), ("test", te)]}))

    per_seed, t = {}, None
    for seed in FT_SEEDS:
        print("final model, seed", seed, flush=True)
        pv, pt, pp = train_predict(tr, [va, te, pool], doms, seed)
        if t is None:  # threshold from seed 0 only, reused for all seeds
            if oof is not None:
                t = pick_threshold(np.vstack([oof, pv]), np.r_[tr["y"].values, va["y"].values])
            else:  # "fast" mode: validation only
                t = pick_threshold(pv, va["y"].values)
        per_seed[seed] = evaluate(pt, pp, te["y"].values, pool["y"].values, t, rng)
        np.save(out / f"test_probs_seed{seed}.npy", pt)
        np.save(out / f"val_probs_seed{seed}.npy", pv)
    summary = {}
    for k in ["test_argmax", "test_tuned", "pooled_2026_argmax", "pooled_2026_tuned"]:
        for metric in ["macro_f1", "action_recall", "action_precision"]:
            v = [per_seed[s][k][metric] for s in FT_SEEDS]
            summary[f"{k}.{metric}"] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v}
    res = {"model": FT_MODEL, "flags": sorted(FLAGS), "threshold": t, "per_seed": per_seed, "summary": summary}
    (out / "results_ft.json").write_text(json.dumps(res, indent=2))
    for k, v in summary.items():
        print(f"{k}: {v['mean']:.3f} +/- {v['std']:.3f}")


if __name__ == "__main__":
    mode, inp, outdir = sys.argv[1:4]
    {"embed": run_embed, "finetune": run_finetune}[mode](inp, outdir)
