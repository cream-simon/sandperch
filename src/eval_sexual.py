"""라벨링 끝난 eval/label_me.csv 로 모델의 검토·자동 숨김 성능을 잰다."""
import json
import pandas as pd
L = pd.read_csv("eval/label_me.csv", encoding="utf-8-sig")
H = pd.read_csv("eval/hidden_meta.csv")
D = L.merge(H, on="id")
D["label"] = D.label.astype(str).str.strip()
n_all = len(D)
D = D[D.label.isin(["0", "1", "2"])].copy()
D["label"] = D.label.astype(int)
print(f"라벨 {len(D)}/{n_all}건 (미라벨·? 제외 {n_all-len(D)}건)")
if len(D) < 50:
    raise SystemExit("라벨이 너무 적다 (50건 미만)")
print("라벨 분포:", D.label.value_counts().sort_index().to_dict())
th = json.load(open("models/kc_full/thresholds.json"))
rv, hd = th["review_hold"], th["auto_hide"]
y1, y2 = D.label >= 1, D.label == 2
for name, t, y in [("검토 보류(>=1 을 잡아야)", rv, y1), ("자동 숨김(2 를 잡아야)", hd, y2)]:
    h = D.pred >= t
    print(f"{name} t={t}: 처리 {h.sum()}건 | 재현율 {(h & y).sum()}/{y.sum()} = {(h & y).sum()/max(y.sum(),1):.2f}"
          f" | 정밀도 {(y[h].mean() if h.any() else float('nan')):.2f}")
print("\n자동 숨김의 정상(0) 오탐:", int(((D.pred >= hd) & (D.label == 0)).sum()), "건")
print("\n놓친 것(라벨>=1 인데 예측<검토), 예측 높은 순:")
for r in D[y1 & (D.pred < rv)].sort_values("pred", ascending=False).head(15).itertuples():
    print(f"  라벨{r.label} 예측{r.pred:.2f} [{r.set}] {r.text[:70]}")
print("\n임계값을 바꾸면 (검토 이상 재현율 / 정상 오탐률):")
for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
    h = D.pred >= t
    print(f"  t={t}: 재현율 {(h & y1).sum()/max(y1.sum(),1):.2f} / 정상 오탐 {(h & (D.label==0)).sum()/max((D.label==0).sum(),1):.2f}")
