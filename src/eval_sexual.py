"""eval/label_me.csv 로 모델의 검토·자동 숨김 성능을 잰다.
label(사용자) 이 있으면 그것을, 없으면 claude_est(Claude 추정)를 쓴다. 두 출처는 구분해 보고한다."""
import json
import pandas as pd
L = pd.read_csv("eval/label_me.csv", encoding="utf-8-sig", dtype=str).fillna("")
H = pd.read_csv("eval/hidden_meta.csv").astype({"id": str})
D = L.merge(H, on="id")
D["src"] = (D.label != "").map({True: "사용자", False: "추정"})
D["y"] = D.label.where(D.label != "", D.claude_est)
n_all = len(D)
D = D[D.y.isin(["0", "1", "2"])].copy()
D["y"] = D.y.astype(int)
print(f"사용 {len(D)}/{n_all}건 (사용자 {int((D.src=='사용자').sum())}, Claude 추정 {int((D.src=='추정').sum())}, '?'·미라벨 제외 {n_all-len(D)})")
print("라벨 분포:", D.y.value_counts().sort_index().to_dict())
th = json.load(open("models/kc_full/thresholds.json"))
rv, hd = th["review_hold"], th["auto_hide"]
y1, y2 = D.y >= 1, D.y == 2
def rep(name, t, y, m=slice(None)):
    h = D.pred >= t
    k = (h & y).sum()
    print(f"{name} t={t}: 처리 {h.sum()}건 | 재현율 {k}/{y.sum()} = {k/max(y.sum(),1):.2f} | 정밀도 {(y[h].mean() if h.any() else float('nan')):.2f}")
rep("검토 보류(>=1 을 잡아야)", rv, y1)
rep("자동 숨김(2 를 잡아야)", hd, y2)
print("자동 숨김된 정상(0):", int(((D.pred >= hd) & (D.y == 0)).sum()), "건")
print("\n임계값별 (검토 이상 재현율 / 정상 오탐률 / 정상 오탐 건수):")
for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
    h = D.pred >= t; z = D.y == 0
    print(f"  t={t}: 재현율 {(h&y1).sum()/y1.sum():.2f} / 정상 오탐 {(h&z).sum()/z.sum():.2f} ({int((h&z).sum())}/{int(z.sum())})")
print("\n사용자 라벨 10건만으로:")
U = D[D.src == "사용자"]
for r in U.sort_values("pred").itertuples(): print(f"  라벨{r.y} 예측{r.pred:.2f} {r.text[:50]}")
print("\n놓친 것(라벨>=1 인데 예측<검토), 예측 높은 순 15건:")
for r in D[y1 & (D.pred < rv)].sort_values("pred", ascending=False).head(15).itertuples():
    print(f"  [{r.src}] 라벨{r.y} 예측{r.pred:.2f} {r.text[:60]}")
