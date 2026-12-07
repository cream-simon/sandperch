"""KcELECTRA-base 파인튜닝: 악성 정도(score 0~1) 회귀 (시그모이드 + soft-label BCE).
사용: python -I src/train_kcelectra.py --n_train 50000 --epochs 1 --out models/kc_smoke
"""
import argparse, json, time, math
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--n_train", type=int, default=0, help="0=전체")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--max_len", type=int, default=96)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="beomi/KcELECTRA-base-v2022")
a = ap.parse_args()

P = "data_raw/extracted/content/data/processed/"


def load(name):
    d = pd.read_csv(P + name + ".csv", encoding="utf-8-sig")
    scale = d.source.isin(["khaters", "komultitext"]).map({True: 0.55, False: 1.0})
    d["score"] = (d.score / scale).clip(0, 1)
    return d


def tier(s):
    return np.digitize(s, [0.3, 0.6])


torch.manual_seed(0)
tr, va = load("train"), load("val")
if a.n_train:
    tr = tr.sample(a.n_train, random_state=0)
tests = {n: load("test_" + n) for n in ["kold", "khaters", "komultitext", "aihub"]}

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1).cuda()


def batches(d, bs, shuffle):
    idx = np.random.permutation(len(d)) if shuffle else np.argsort(d.text.str.len().values)
    for i in range(0, len(d), bs):
        j = idx[i:i + bs]
        enc = tok(list(d.text.values[j]), truncation=True, max_length=a.max_len,
                  padding=True, return_tensors="pt")
        yield j, {k: v.cuda() for k, v in enc.items()}, torch.tensor(d.score.values[j], dtype=torch.float32).cuda()


@torch.no_grad()
def predict(d):
    model.eval()
    out = np.zeros(len(d), dtype=np.float32)
    for j, enc, _ in batches(d, 256, False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[j] = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
    model.train()
    return out


def metrics(d, r):
    yb = (d.score >= 0.5).astype(int)
    tt, tp = tier(d.score.values), tier(r)
    hide = tp == 2
    row = {"n": len(d), "spearman": float(spearmanr(r, d.score)[0]),
           "auto_hide_precision": float((tt[hide] >= 1).mean()) if hide.any() else None,
           "auto_hide_false": float((tt[hide] == 0).mean()) if hide.any() else None,
           "tier_acc": float((tt == tp).mean()),
           "toxic_recall": float((tp[tt >= 1] >= 1).mean()) if (tt >= 1).any() else None}
    if 0 < yb.sum() < len(yb):
        row["auc"] = float(roc_auc_score(yb, r))
    return row


opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = a.epochs * math.ceil(len(tr) / a.bs)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
lossf = torch.nn.BCEWithLogitsLoss()
model.train()
t0, step = time.time(), 0
for ep in range(a.epochs):
    for _, enc, y in batches(tr, a.bs, True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(**enc).logits.squeeze(-1)
        loss = lossf(logit.float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 100 == 0:
            el = time.time() - t0
            print(f"ep{ep} step {step}/{steps} loss {loss.item():.4f} {el:.0f}s eta {el/step*(steps-step):.0f}s", flush=True)

res = {}
for name, d in {"val": va, **tests}.items():
    res[name] = metrics(d, predict(d))
    print(name, res[name], flush=True)
res["train_seconds"] = time.time() - t0
res["args"] = vars(a)
model.save_pretrained(a.out); tok.save_pretrained(a.out)
json.dump(res, open(a.out + "/metrics.json", "w"), ensure_ascii=False, indent=1)
