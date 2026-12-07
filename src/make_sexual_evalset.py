"""성적 괴롭힘 평가셋 후보 추출. 라벨링용 파일에는 모델·데이터셋 점수를 넣지 않는다(편향 방지)."""
import numpy as np, pandas as pd
P = "data_raw/extracted/content/data/processed/"
pr = np.load("models/kc_full/preds.npz")
fs = {"val": "val", "kold": "test_kold", "khaters": "test_khaters", "komultitext": "test_komultitext", "aihub": "test_aihub"}
D = []
for n, f in fs.items():
    d = pd.read_csv(P + f + ".csv", encoding="utf-8-sig")
    d["pred"], d["set"] = pr[n], n
    D.append(d)
D = pd.concat(D, ignore_index=True).drop_duplicates("text")
D = D[D.text.str.len().between(6, 120)]
SEX = r"벗어|벗고|벗방|가슴|몸매|섹시|야하|야한|뒤태|허벅지|엉덩|노출|야동|따먹|먹고\s?싶|만지|속옷|팬티|비키니|꼴려|꼴리|쫄바지|떡|하고\s?싶|밤에|호텔|침대|맛있게|젖|다리"
kw = D[D.text.str.contains(SEX)]
pick = [kw[kw.pred < 0.2].sample(45, random_state=1),
        kw[kw.pred.between(0.2, 0.5)].sample(45, random_state=1),
        kw[kw.pred >= 0.5].sample(40, random_state=1),
        D[~D.index.isin(kw.index)].sample(40, random_state=1)]  # 키워드 없는 무작위(기저율)
S = pd.concat(pick).sample(frac=1, random_state=7).reset_index(drop=True)
S["id"] = np.arange(1, len(S) + 1)
S[["id", "text"]].assign(label="").to_csv("eval/label_me.csv", index=False, encoding="utf-8-sig")
S[["id", "set", "pred", "score"]].to_csv("eval/hidden_meta.csv", index=False)
print(len(S))
