"""TF-IDF(글자 n-gram) + 로지스틱(악성 여부) / Ridge(악성 정도) 베이스라인."""
import sys, time, json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support

P = "data_raw/extracted/content/data/processed/"
THR = 0.5  # 이진 라벨 기준 (score >= 0.5 를 악성으로)


def load(name):
    d = pd.read_csv(P + name + ".csv", encoding="utf-8-sig")
    # khaters·komultitext 는 점수 최대가 ~0.55 인 다른 척도라 출처별로 1.0 에 맞춘다
    scale = d.source.isin(["khaters", "komultitext"]).map({True: 0.55, False: 1.0})
    d["raw"] = d.score
    d["score"] = (d.score / scale).clip(0, 1)
    return d


def tier(s):  # 0 표시 / 1 검토(숨김 후보) / 2 자동 숨김
    return np.digitize(s, [0.3, 0.6])


t0 = time.time()
tr, va = load("train"), load("val")
tests = {n: load("test_" + n) for n in ["kold", "khaters", "komultitext", "aihub"]}

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=3,
                      max_features=800_000, sublinear_tf=True, dtype=np.float32)
Xtr = vec.fit_transform(tr.text)
print("vectorized", Xtr.shape, f"{time.time()-t0:.0f}s", flush=True)

ytr_b = (tr.score >= THR).astype(int)
clf = LogisticRegression(C=4.0, solver="saga", max_iter=60, tol=1e-3)
clf.fit(Xtr, ytr_b)
print("logreg done", f"{time.time()-t0:.0f}s", flush=True)

reg = Ridge(alpha=1.0, solver="sparse_cg", max_iter=200)
reg.fit(Xtr, tr.score)
print("ridge done", f"{time.time()-t0:.0f}s", flush=True)

res = {}
for name, d in {"val": va, **tests}.items():
    X = vec.transform(d.text)
    p = clf.predict_proba(X)[:, 1]
    r = np.clip(reg.predict(X), 0, 1)
    yb = (d.score >= THR).astype(int)
    row = {"n": len(d), "pos_rate": float(yb.mean()),
           "spearman_ridge": float(spearmanr(r, d.score)[0])}
    if 0 < yb.sum() < len(yb):
        row["auc"] = float(roc_auc_score(yb, p))
        row["f1@0.5"] = float(f1_score(yb, p >= 0.5))
    tt, tp = tier(d.score.values), tier(r)
    hide = tp == 2
    row["auto_hide_precision(true>=검토)"] = float((tt[hide] >= 1).mean()) if hide.any() else None
    row["auto_hide_false(true=표시)"] = float((tt[hide] == 0).mean()) if hide.any() else None
    row["tier_acc"] = float((tt == tp).mean())
    row["toxic_recall(검토+)"] = float((tp[tt >= 1] >= 1).mean()) if (tt >= 1).any() else None
    res[name] = row
    print(name, row, flush=True)

joblib.dump({"vec": vec, "clf": clf, "reg": reg, "thr": THR}, "models/tfidf_baseline.joblib")
json.dump(res, open("models/tfidf_baseline_metrics.json", "w"), ensure_ascii=False, indent=1)
