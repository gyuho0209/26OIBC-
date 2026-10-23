**결과: 0~3단계 모두 끝났고 멈춘 단계는 없습니다. 스레드 수 4·1 재현 시험은 둘 다 종료 코드 0입니다. 제출 파일 SHA256은 원본과 같고 forecast_kwh 차이는 0입니다. [DGH] 판정은 차이 없음(유지)입니다(A +0.08백만 원, fold2 가드 위반).**

# 무인 실행 보고 (2026-10-24 새벽)

- 원본 데이터 행은 출력하지 않았습니다(CLAUDE.md 임시 규칙). 확인은 해시, 행 수, 합계, 판정 통계로만 했습니다.
- `data/raw/`에는 오늘 03:00 이후 수정된 파일이 0개입니다.
- 기존 제출 폴더 4개(`e4ens5_mirror`, `e4ens5_mirror_dg`, `e4cs5_mirror`, `e4cs5_mirror_dg`)는 SHA256이 기대값 그대로이고, 오늘 03:00 이후 수정된 파일이 0개입니다.
- push는 하지 않았습니다. 파일·폴더도 지우지 않았습니다.
- 실행 내내 전원이 연결돼 있었습니다(시작 시와 끝난 뒤 `Win32_Battery` BatteryStatus = 2).

## 단계별 결과

| 단계 | 내용 | 결과 | 기록 |
|---|---|---|---|
| 0 | CLAUDE.md 전략 절 [DG-final] 다음 줄에 [DGH] 규칙 추가 | 1~3단계 전에 커밋함 | 커밋 c2f245d |
| 1-0 | 짧은 시험: OMP_NUM_THREADS가 LightGBM(num_threads=0)에 적용되는지 | 적용됨. CPU/벽시계 비율이 미설정 17.48, 4일 때 4.05, 1일 때 1.15 | tools/omp_probe.py |
| 1 | 시험 A: `OMP_NUM_THREADS=4`, `run_all --name e4ens5_mirror_t4 --dg-name e4ens5_mirror_t4_dg` | **종료 코드 0** (해시 4개 일치), **31분 49초** | outputs/thread_t4_run.log |
| 2 | [DGH] 판정 (학습 없음) | **차이 없음(유지)**. A +0.083백만 원, R80 +0.106%, fold2 가드 위반 | outputs/dgh_run.log, experiment_log 5행 |
| 3 | 시험 B: `OMP_NUM_THREADS=1`, `run_all --name e4ens5_mirror_t1 --dg-name e4ens5_mirror_t1_dg` | **종료 코드 0** (해시 4개 일치), **44분 33초** | outputs/thread_t1_run.log |

## 0. [DGH] 규칙 추가 (커밋 c2f245d)

- 규칙 문구는 요청 원문 그대로입니다.
- 형식은 그 절의 다른 규칙에 맞췄습니다.
  - 목록 표시는 `\- [DGH]`로 썼습니다.
  - 요청의 줄바꿈은 공백 하나로 이어 한 줄로 만들었습니다.
- 2단계 스크립트는 계산 전에 CLAUDE.md에 이 규칙이 있는지 확인하고, 없으면 멈춥니다.

## 1·3. 스레드 수 재현 시험

### 1-0. 짧은 시험 (합성 데이터, tools/omp_probe.py)

- 설정은 E4와 같은 LightGBM 파라미터입니다(num_threads=0, deterministic=True, force_row_wise=True).
- 합성 데이터 30만 행 × 60열로 150회 반복 학습했습니다.
- `OMP_NUM_THREADS`를 바꿔 각각 새 프로세스로 실행했습니다.

| OMP_NUM_THREADS | vcomp omp_get_max_threads | 벽시계(초) | CPU(초) | CPU/벽시계 | 학습 중 최대 OS 스레드 | 예측 합 |
|---|---|---|---|---|---|---|
| (미설정) | 22 | 5.9 | 103.1 | 17.48 | 50 | −8.9268393620 |
| 4 | 4 | 6.6 | 26.6 | 4.05 | 14 | −8.9268393620 |
| 1 | 1 | 12.7 | 14.6 | 1.15 | 8 | −8.9268393620 |

- LightGBM Windows 빌드는 MSVC OpenMP(vcomp)를 쓰고, 이 런타임이 환경변수를 읽습니다.
- num_threads=0이면 LightGBM이 런타임 기본값을 따릅니다. 실제 동시 실행 스레드 수(CPU/벽시계)가 설정값과 맞으므로 적용된다고 판단했습니다.
- `run_all.py`는 하위 단계에 `os.environ`을 그대로 넘깁니다. 따라서 preprocess·train_final·make_dg_submission·selftest 모두 같은 스레드 수로 돌았습니다.

### 1·3. run_all 결과

| 항목 | 시험 A (OMP=4) | 시험 B (OMP=1) | 참고: 2026-10-22 재현 (미설정, 22스레드) |
|---|---|---|---|
| 종료 코드 | **0** (해시 같음) | **0** (해시 같음) | 0 |
| 전체 소요 | **31분 49초** | **44분 33초** | — |
| 1) preprocess | 0분 14초 | 0분 14초 | — |
| 2) train_final | 29분 55초 | 42분 33초 | 25분 39초 |
| 3) make_dg_submission (selftest 61/61 포함) | 1분 37초 | 1분 41초 | 1분 41초 |
| 4) 검증기 2종 × 2폴더 | 모두 0 | 모두 0 | 0 |
| E4 forecast.csv SHA256 | E962C6AD… = 기대 | E962C6AD… = 기대 | — |
| DG forecast.csv SHA256 | 0DE387AB… = 기대 | 0DE387AB… = 기대 | — |
| composition.csv (2개) | CE8A2F44… = 기대 | CE8A2F44… = 기대 | — |
| forecast_kwh 최대 절대 차이 (E4·DG) | 0 / 0 kWh | 0 / 0 kWh | — |
| 다른 행 수 (E4·DG) | 0 / 0 (17,520행 중) | 0 / 0 (17,520행 중) | — |
| 묶음별 예측 합계 차이 (MWh) | G1·G2 모두 +0.000000 (E4·DG) | G1·G2 모두 +0.000000 (E4·DG) | — |

- 비교 기준은 원본 `e4ens5_mirror`, `e4ens5_mirror_dg`입니다. 비교는 tools/compare_forecast.py로 했고, 요약만 출력합니다.
- 묶음 합계(MWh, 세 실행 모두 같음):
  - E4: G1 30,391.355761, G2 30,691.068898
  - DG: G1 30,154.722762, G2 30,452.228331
- 참고 열(2026-10-22)은 다른 날 실행한 값이라 소요 시간은 대략 비교만 가능합니다.
- 1스레드에서도 train_final이 약 1.7배 느려지는 데 그쳤습니다. 학습 시간 가운데 LightGBM이 아닌 단일 스레드 처리(피처 생성 등) 비중이 큰 것으로 보입니다. [추론, 단계 안 시간은 재지 않음]
- 결론 [확인]: 이 PC·이 환경에서 OpenMP 스레드 수 1, 4, 22(원본 생성 시 미설정으로 추정)는 제출 파일 바이트를 바꾸지 않습니다.
- 다른 CPU·OS에서도 같은지는 확인하지 않았습니다. [미확인]

## 2. [DGH] 판정 (src/cv3_dgh.py, 학습 없음)

- 후보 = cs 저장 예측 × (1 + s_b(t − t̄)), 기준 = cs+DG입니다.
- 기준 W는 로그 `cv3csdg:<세트>:<fold>`와 1원 이내로 같습니다. cs 단독 W도 `cv3cstgt`와 같습니다.
- 단일 s·t̄도 cv3csdg 행과 같습니다.

### 시간대별 기울기 (fold 학습 구간 고정값)

| fold | 시간대 (ts 시) | s_b (%/년) | 대상 발전소 | 30곳 이상 | −3~0% 안 | 사용값 (%/년) |
|---|---|---|---|---|---|---|
| fold2 | 아침 7~10 | +2.942 | 45 | O | X | −0.554 (단일 s) |
| fold2 | 한낮 11~15 | +0.427 | 45 | O | X | −0.554 (단일 s) |
| fold2 | 오후 16~19 | −2.046 | 31 | O | O | **−2.046 (s_b)** |
| fold3 | 아침 7~10 | −1.869 | 104 | O | O | **−1.869 (s_b)** |
| fold3 | 한낮 11~15 | −1.153 | 106 | O | O | **−1.153 (s_b)** |
| fold3 | 오후 16~19 | +0.956 | 104 | O | X | −1.019 (단일 s) |

- 단일 s: fold2 −0.554%/년(47곳), fold3 −1.019%/년(106곳).
- fold1은 대상 8곳이라 [DG]처럼 판정에서 뺐습니다.

### W (백만 원)

| 세트 | fold | cs | cs+DG (기준) | cs+DGH (후보) | ΔW (DGH − DG) |
|---|---|---|---|---|---|
| S1 | fold2 | 106.579 | 106.358 | 106.480 | +0.121 |
| S1 | fold3 | 198.948 | 196.852 | 196.915 | +0.063 |
| S2 | fold2 | 107.626 | 107.329 | 107.398 | +0.069 |
| S2 | fold3 | 198.596 | 196.415 | 196.492 | +0.077 |

### 판정 v2 (fold2·3)

| 항목 | 값 | 조건 |
|---|---|---|
| A | **+0.083백만 원** | J1 A ≤ −2M: X |
| R | +0.062% (fold2 +0.089%, fold3 +0.036%) | — |
| R_S1 / R_S2 | +0.073% / +0.052% | 둘 다 < 0: X |
| R 80번째 / 95번째 백분위 | +0.106% / +0.147% | J2 R80 < 0: X, J1 R95 < 0: X |
| fold 가드 하한 (5번째 백분위) | fold2 +0.001M, fold3 −0.203M | **fold2 위반** |
| 판정 | **차이 없음(유지)** (\|A\| < 2M) | CAP 적용 후에도 같음. 운영 모델 E4 유지 |

### 시간대별 ΔW (참고, 판정에 안 씀, 두 세트 평균, 백만 원)

| fold | 아침 | 한낮 | 오후 | 그 밖 |
|---|---|---|---|---|
| fold2 | 0.000 (단일 s) | 0.000 (단일 s) | +0.095 | 0.000 |
| fold3 | +0.103 | −0.033 | 0.000 (단일 s) | 0.000 |

- 실행 전 예상은 "한낮 보정이 약해져 차이 없음 또는 악화"였습니다. 판정(차이 없음, 소폭 악화)은 예상 범위 안입니다. [확인]
- 다만 경로는 예상과 달랐습니다. [확인]
  - fold3 한낮 s_b(−1.153)는 단일 s(−1.019)보다 오히려 강했고, 한낮은 약간 좋아졌습니다(−0.033M).
  - 악화는 s_b를 쓴 fold2 오후(+0.095M)와 fold3 아침(+0.103M)에서 나왔습니다.
- 시간대 기울기는 fold마다 부호가 바뀝니다. fold2는 아침·한낮이 양수이고, fold3는 오후가 양수입니다.
- 시간대로 나누면 발전소 수와 맑은 시각이 줄어 기울기가 불안정해지는 것으로 보입니다. [추론]
- (참고, 판정에 안 씀) cs+DGH − cs 단독: A −1.116M, tier_v2 계산값은 리더보드 후보입니다. 그러나 cs+DG 대비로는 이득이 없습니다.
- experiment_log에 추가한 행: `cv3dgh:S1:fold2`, `cv3dgh:S1:fold3`, `cv3dgh:S2:fold2`, `cv3dgh:S2:fold3`, `memo:DGH 판정`.

## 바뀐 파일

| 파일 | 내용 |
|---|---|
| CLAUDE.md | [DGH] 규칙 1줄 (커밋 c2f245d) |
| src/cv3_dgh.py | 새 파일. [DGH] 판정 스크립트 (`--no-log`로 표만 출력 가능) |
| tools/omp_probe.py | 새 파일. OMP 스레드 적용 짧은 시험 (합성 데이터, Windows 전용) |
| tools/compare_forecast.py | 새 파일. 두 제출 폴더 forecast.csv 요약 비교 (행 내용 출력 안 함) |
| outputs/experiment_log.csv | +5행 (cv3dgh 4, memo:DGH 판정 1) |
| outputs/submission_log.csv | +4행: e4ens5_mirror_t4·_t4_dg·_t1·_t1_dg "생성만" 행. 시험용이며 제출하지 않음 |
| outputs/selftest_log.csv | +122행 (make_dg_submission 안의 selftest 61개 × 2회, 모두 일치) |
| outputs/thread_t4_run.log, outputs/thread_t1_run.log, outputs/dgh_run.log | 실행 기록 |
| outputs/report_overnight_20261024.md | 이 보고서 |

- git 밖에 남은 것:
  - 시험 폴더 `outputs/submissions/e4ens5_mirror_t4`, `_t4_dg`, `_t1`, `_t1_dg`. git 제외 폴더이며, 삭제는 사용자가 정합니다.
  - train_final 중간 산출물 `data/processed/test_pred_sites_e4ens5_mirror_t4.parquet`, `data/processed/test_pred_sites_e4ens5_mirror_t1.parquet`.
- `data/processed/`는 run_all의 preprocess 단계가 두 번 다시 만들었습니다. 같은 입력·코드라 바이트는 같다고 기록돼 있고(2026-10-22 확인), 이번에 만든 제출 파일 해시도 원본과 같습니다.
