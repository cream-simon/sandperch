"""KcELECTRA 예측을 저장하고, val 로 임계값을 정해 출처별 테스트로 확인한다."""
import json, os
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

P = "data_raw/extracted/content/data/processed/"
M = "models/kc_full"
OUT = "models/kc_full/preds.npz"


def load(name):
    d = pd.read_csv(P + name + ".csv", encoding="utf-8-sig")
    d["raw"] = d.score
    scale = d.source.isin(["khaters", "komultitext"]).map({True: 0.55, False: 1.0})
    d["score"] = (d.score / scale).clip(0, 1)
    return d


sets = {"val": load("val"), **{n: load("test_" + n) for n in ["kold", "khaters", "komultitext", "aihub"]}}

if not os.path.exists(OUT):
    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForSequenceClassification.from_pretrained(M).cuda().eval()
    preds = {}
    for n, d in sets.items():
        out = np.zeros(len(d), dtype=np.float32)
        idx = np.argsort(d.text.str.len().values)
        for i in range(0, len(d), 256):
            j = idx[i:i + 256]
            enc = tok(list(d.text.values[j]), truncation=True, max_length=96, padding=True, return_tensors="pt")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out[j] = torch.sigmoid(model(**{k: v.cuda() for k, v in enc.items()}).logits.squeeze(-1).float()).cpu().numpy()
        preds[n] = out
    np.savez(OUT, **preds)
preds = dict(np.load(OUT))

# 정의: 악성 = 정답 점수(재조정) >= TOX. 자동 숨김 = 예측 >= t_hide, 검토 = 예측 >= t_rev
for TOX in (0.3, 0.5):
    print(f"\n===== 악성 기준 TOX={TOX} (재조정 점수) =====")
    v, pv = sets["val"], preds["val"]
    y = (v.score >= TOX).values
    rows = []
    for t in np.arange(0.2, 0.95, 0.025):
        h = pv >= t
        if h.sum() >= 30:
            rows.append((t, h.mean(), y[h].mean(), (h & y).sum() / y.sum()))
    # 정밀도 95% 를 처음 넘는 가장 낮은 t (=재현율 최대)
    cand = [r for r in rows if r[2] >= 0.95]
    t_hide = cand[0][0] if cand else None
    print("val 자동숨김 후보(t, 숨김비율, 정밀도, 재현율):")
    for r in rows[::3]:
        print("  t=%.3f hide=%.3f prec=%.3f rec=%.3f" % r)
    print("선택 t_hide(val 정밀도>=95%):", t_hide)
    if t_hide is None:
        continue
    print("출처별 테스트, 같은 t_hide 적용:")
    for n in ["kold", "khaters", "komultitext", "aihub"]:
        d, p = sets[n], preds[n]
        yy, h = (d.score >= TOX).values, p >= t_hide
        # 원래 점수 기준(÷0.55 안 한 것)도 같이: 척도 가정 검증용
        yraw = (d.raw >= TOX).values
        print("  %-12s n_hide=%5d  prec(재조정)=%s  prec(원점수)=%s  재현율=%.3f" % (
            n, h.sum(), "%.3f" % yy[h].mean() if h.any() else "-",
            "%.3f" % yraw[h].mean() if h.any() else "-", (h & yy).sum() / max(yy.sum(), 1)))
