# sandperch — 유튜브 댓글 악성도 판정·단계별 숨김

금지어 사전이 놓치는 악성 댓글을 모델로 판정해, 채널 주인이 단계별(표시 / 검토 보류 / 자동 숨김)로 걸러내게 하려는 프로젝트. **연구·실험 단계이며 아직 실서비스용이 아니다.**

**모델:** `sandperch-kc-v1` — [모델 카드](MODEL_CARD.md), 가중치는 [Releases](https://github.com/cream-simon/sandperch/releases) (비공개).

## 현재 상태
| 항목 | 상태 |
|---|---|
| TF-IDF(글자 n-gram)+Ridge 베이스라인 | 완료 (`src/baseline_tfidf.py`) |
| KcELECTRA-base 파인튜닝(점수 회귀) | 완료 (`src/train_kcelectra.py`, 2에폭 약 82분) |
| 임계값 보정 | 잠정값만 있음 (`src/calibrate.py`) |
| 추론 코드·로컬 API | 완료 (`src/moderator.py`) |
| 성적 괴롭힘 평가셋(170건) | 사용자 라벨 10건 + Claude 추정 160건, 잠정 평가 완료 (`eval/`) |
| FastText 비교 | 안 함 |
| 유튜브 API 연동 | 안 함 |

## 결과 (정답 점수 ≥0.3 을 악성으로 본 val·test, 같은 평가셋)
| 평가셋 | AUC TF-IDF → KcELECTRA | 검토 이상 재현율 |
|---|---|---|
| kold | 0.73 → 0.89 | 54% → 63% |
| khaters | 0.58 → 0.84 | 63% → 71% |
| komultitext | 0.74 → 0.87 | 79% → 84% |
| aihub | 0.81 → 0.86 | 66% → 82% |

잠정 임계값(`config/thresholds.json`): 검토 보류 0.30, 자동 숨김 0.5 (val 자동 숨김 정밀도 91%, 재현율 30%).

성적 표현 평가셋 167건(사용자 라벨 10 + **Claude 추정 157**, 키워드 추출·예측 구간 층화라 대표성 없음): 검토 이상 재현율 0.35→81%, 0.30→85%, 0.25→88%(정상 오탐 12%·15%·22%). 사용자 10건은 모두 점수 0.29 이상. **정식 수치가 아니다.**

## 알려진 한계
- **자동 숨김 정밀도 95%는 달성하지 못했다.** 높은 임계값에서도 약 92%에서 멈춘다. 일부 원인은 `khaters` 라벨 노이즈로 보이나 확정은 아니다.
- `khaters`·`komultitext` 는 점수 최대값이 약 0.55인 다른 척도라 ÷0.55 로 재조정했다. **이 가정은 검증하지 못했다.**
- 데이터에 기사 제목 등 **맥락이 없어** 댓글 문장 하나만 본다. "맥락 기반"이라는 목표는 아직 근거가 없다.
- **욕설 없는 성희롱에 약하다**(예: "더우면 벗어" 0.335 → 표시). 즉석 6문장 시험이라 통계적 의미는 없다.
- 학습·평가 데이터는 뉴스·커뮤니티 댓글이라 유튜브 채팅과 분포가 다르다.

## 데이터 (저장소에 없음)
`data.zip` (KOLD·K-HATERS·KoMultiText·AIHub 통합 CSV, `source, split, text, score`)를 직접 받아 `data_raw/extracted/content/data/processed/` 에 푼다. 각 데이터셋의 이용 조건을 따른다. 재배포하지 않는다.

## 실행
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# AMD(Strix Halo, gfx1151) 환경: AMD 인덱스만 사용. PyPI 를 함께 쓰면 CUDA 빌드가 깔려 GPU 가 안 잡힌다.
pip install "torch==2.11.0+rocm7.13.0" --index-url https://repo.amd.com/rocm/whl/gfx1151/
# NVIDIA 라면 일반 torch 를 설치하고 코드의 "cuda" 는 그대로 동작한다.

python -I src/baseline_tfidf.py
python -I src/train_kcelectra.py --epochs 2 --out models/kc_full
python -I src/calibrate.py         # 임계값은 config/thresholds.json 을 쓴다
python -I src/moderator.py demo    # 또는 serve (127.0.0.1 전용)
```
`config/thresholds.json` 예: `{"review_hold": 0.30, "auto_hide": 0.5}`

## 성적 괴롭힘 평가셋
`eval/README.md` 참고. 라벨링 후 `python -I src/eval_sexual.py`. 후보 문장은 제3자 데이터에서 뽑은 것이라 저장소에 포함하지 않았다(`src/make_sexual_evalset.py` 로 재생성).
