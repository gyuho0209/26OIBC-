# 재현 절차 (코드 제출 패키지)

작성 2026-10-22. 제출 파일 2종을 배포 데이터만으로 처음부터 다시 만드는 절차다.
2026-10-22에 고친 코드로 다시 만든 결과가 기존 제출 파일과 **바이트 단위로 같았다** (SHA256 4개 일치, `outputs/repro_run_20261022.log`).
새 폴더 시험 (2026-10-22): 로컬 `git clone`(a169bf7) + 배포 zip의 `handover 2/01_participant_dataset/` 내용을 `data/raw/`에 풂 + 새 `.venv`(`py -3.13`, requirements.txt 그대로) → `python src/run_all.py` 종료 코드 0, 27분 51초(preprocess 17초, train_final 25분 50초, make_dg_submission 1분 40초, 검증기 4회 각 1초 미만), 제출 파일 4개 SHA256(원본·LF) 모두 기존과 같음, forecast_kwh 최대 절대 차이 0.
새 폴더 시험 cs 포함 (2026-10-23, 무인 실행): 로컬 `git clone`(a53dd74) + 같은 data/raw(해시 10/10) + 새 `.venv`(버전 9/9 일치) → `python src/run_all.py --with-cs` 종료 코드 0, 57분 58초(preprocess 18초, E4 train_final 25분 53초, DG 1분 51초, cs train_final 27분 56초, cs DG 1분 51초, 검증기 8회 각 1초 미만), 제출 파일 4개 폴더 8개 SHA256(원본 기준) 모두 원래 저장소와 같음, forecast_kwh 최대 절대 차이 0 (`outputs/report_repro_cs_20261023.md`).
`--with-fx` (2026-11-03 추가): 코드와 이 문서만 더했고 `--dry-run`까지만 확인했다. **이 경로의 재현 실행은 아직 하지 않았다.** 아래 F1 기대 해시는 2026-11-02에 `train_final.py`·`make_dg_submission.py`를 직접 실행해 만든 파일(리더보드 5회차 제출)의 값이다.
G1 (`e4csfxg5_*`, 2026-11-03 생성): **`run_all.py`에 G1 경로와 GFS 다운로드 단계는 아직 없다.** 지금은 3절 "G1 경로"의 명령을 손으로 실행해야 한다. G1은 외부 데이터 NOAA GFS를 쓴다 (1절). G1 제출 파일은 한 번 만들었고, 다시 만들어 해시를 대조하지는 않았다. (→ 2026-11-03 G1이 리더보드 최고점이 되어 11/23 전에 `run_all` 경로 추가와 재현 확인이 필요하다) (→ 2026-11-03 `--with-gfs`를 추가했다. 코드와 이 문서만 더했고 `--dry-run`과 읽기 전용 시험까지만 확인했다. **이 경로의 재현 실행은 아직 하지 않았다.** 아래 G1 기대 해시는 2026-11-03에 `train_final.py`·`make_dg_submission.py`를 직접 실행해 만든 파일(리더보드 6회차 제출)의 값이다)
G2 (`e4csfxgr5_*`, 2026-11-03 생성, 이 기록을 쓴 2026-11-04 기준 **미제출** (→ 정정: 2026-11-04 04:52 리더보드 7회차 제출, S 6,457,043,299. 이 줄과 아래 표의 "미제출"은 이 기록을 쓴 시점의 상태다)): **`run_all.py`에 G2 경로는 아직 없다.** `--with-gfs`는 G1까지만 만들고, G2 폴더를 만들거나 G2 해시를 비교하는 인자는 없다. 지금은 3절 "G2 경로 (손 실행)"의 명령을 손으로 실행하고 5절 기대 해시와 손으로 대조해야 한다. G2 제출 파일은 한 번 만들었고, 다시 만들어 해시를 대조하지는 않았다. `run_all` 경로는 [G2-LB] 결과를 본 뒤에 추가한다. (→ 2026-11-04 `--with-g2`를 추가했다. 코드와 이 문서만 더했고 `--dry-run`과 읽기 전용 시험까지만 확인했다. **이 경로의 재현 실행은 아직 하지 않았다.** 아래 G2 기대 해시는 2026-11-03에 `train_final.py`·`make_dg_submission.py`를 직접 실행해 만든 파일(리더보드 7회차 제출)의 값이다) (→ 정정: 2026-11-04 재현 완료: 커밋 `abfdc91`, 새 폴더 clone, GFS 새로 받기, 12개 파일 해시 일치, manifest SHA256 일치, 실측 약 2시간 1분. 이 단락의 "경로는 아직 없다", "다시 만들어 해시를 대조하지는 않았다", "재현 실행은 아직 하지 않았다"는 이 기록을 쓴 시점의 상태다. 재현 기록은 3절 G2 경로의 "재현 실행 기록 (2026-11-04)")
P3 (`e4csfxgrc5_*`, 2026-11-05 생성, 이 기록을 쓴 시점 기준 **미제출**): **`run_all.py`에 P3 경로는 없다.** 3절 "P3 경로"의 명령을 손으로 실행한다. 외부 소스로 CatBoost와 의존 패키지 10개를 더 쓴다(1절 둘째 표). 제출 파일은 한 번 만들었고, 다시 만들어 해시를 대조한 적이 없다. (→ 2026-11-06 01:21 리더보드 8회차 제출, S 6,459,975,945. 현재 최고점이자 운영 모델이다. 2026-11-06 `run_all.py --with-p3`를 추가했고 **새 폴더 재현은 아직 실행하지 않았다.** 이 줄의 앞부분은 기록을 쓴 시점의 상태다) (→ 2026-11-06 새 폴더 재현 완료: 커밋 `0947d19`, GFS 저장본 복사, `run_all.py --with-cs --with-g2 --with-p3` 종료 코드 0, 8개 폴더 16개 파일 해시 일치, manifest SHA256 일치, 단계 합계 149분 50초. 이 단락의 "다시 만들어 해시를 대조한 적이 없다"와 "새 폴더 재현은 아직 실행하지 않았다"는 쓴 시점의 상태다. 기록은 3절 P3 경로의 "재현 실행 기록 (2026-11-06)")
P8 (`e4csfxgrdc5_*`, 2026-11-06 생성, 2026-11-06 23:15 리더보드 9회차 제출, S 6,460,152,986, **현재 최고점**): 2026-11-07 `run_all.py --with-p8`를 추가했다. 증류 학생(G2 경로, 정답 = 실측 기상 교사 OOF)과 P3의 CatBoost 몫을 50:50으로 결합한다. 새 외부 소스·패키지는 없다(`data/raw/train/observed_*.parquet`는 배포 데이터). **새 폴더 재현은 이 줄을 쓴 시점에 아직 실행하지 않았다.** 3절 "P8 경로". (→ 2026-11-07 새 폴더 재현 완료: 커밋 `5c47f85`, `run_all.py --with-cs --with-g2 --with-p3 --with-p8` 종료 코드 0, 10개 폴더 20개 파일 해시 일치, 단계 합계 205분 01초. 기록은 3절 P8 경로의 "재현 실행 기록 (2026-11-07)") (→ 2026-11-08 10회차 P13이 최고점이 됨)
P13 (`e4csfxgrdcm5_*`, 2026-11-07 생성, 2026-11-08 00:09 리더보드 10회차 제출, S 6,461,031,923, **현재 최고점**): 2026-11-08 `run_all.py --with-p13`를 추가했다. P8과 같은 학생·CatBoost에서 학습량만 늘린 것(학생 1800라운드, CatBoost 2400회)이고 정답은 같은 실행의 P8 단계가 만든 교사 OOF 저장본이다. 새 외부 소스·패키지는 없다. **새 폴더 재현은 이 줄을 쓴 시점에 아직 실행하지 않았다.** 3절 "P13 경로". (→ 2026-11-08 00:42 새 폴더 재현을 시작한 뒤 사용자 결정으로 중단, 재현은 대회 마감 뒤 최종 최고점으로 한 번만 한다) (→ 2026-11-11 12회차 P21이 최고점이 됨)
P15 (`e4csfxgrdcmt5_*`, 2026-11-08 생성, 이 기록을 쓴 시점 기준 **미제출** (→ 2026-11-08 19:16 리더보드 11회차 제출, S 6,459,154,545, 10회차보다 −1,877,378 악화, 최고점 아님)): P13의 학생·CatBoost에 학습 구간 실적으로 고정한 발전소 통계 열 site_ratio 하나를 더한 것이다. 새 외부 소스·패키지는 없다. **`run_all.py`에 P15 경로는 없다.** 3절 "P15 경로"의 명령을 손으로 실행한다.
P21 (`e4csfxgrdcmw5_*`, 2026-11-11 생성, 2026-11-11 03:30 리더보드 12회차 제출, S 6,461,437,667, 10회차보다 +405,744 → [P21-LB] 차이 없음, **현재 최고점**): 10회차 P13의 발전소별 예측에서 지금 0으로 예측하는 황혼 행만 학습 구간 고정 통계로 채운 것이다(모델 학습 없음). 새 외부 소스·패키지는 없다. **`run_all.py`에 P21 경로는 없다.** 3절 "P21 경로"의 명령을 손으로 실행한다. 재현은 대회 마감 뒤 최종 최고점으로 한 번만 한다(2026-11-08 사용자 결정).

| 제출 폴더 | 내용 |
|---|---|
| `e4ens5_mirror` | E4 모델(LightGBM, 피처 84개), 전체 학습 구간 재학습, 시드 5개 발전소별 예측 중앙값, 구성 mirror |
| `e4ens5_mirror_dg` | 위 예측 × (1 + s(t − t̄)) 후처리 ([DG], 학습 없음). s = −0.510 %/년, t̄ = 2024-05-23 |
| `e4cs5_mirror` (`--with-cs`) | E4와 같은 피처·설정에서 학습 목표만 청천 기준 비율 (`config/cs_cfg.json`, `"target": "cs"`). 시드 5개 중앙값, 구성 mirror (2026-10-23 생성) |
| `e4cs5_mirror_dg` (`--with-cs`) | `e4cs5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음 |
| `e4csfx5_mirror` (`--with-fx`) | cs 설정에 [FX] F1 피처 67개를 더한 모델(피처 151개, `config/csfx_cfg.json`, `"fx": "F1"`). 시드 5개 중앙값, 구성 mirror (2026-11-02 생성) |
| `e4csfx5_mirror_dg` (`--with-fx`) | `e4csfx5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 리더보드 5회차 제출 파일 |
| `e4csfxg5_mirror` (`--with-gfs`) | `e4csfx5_mirror` 설정에 GFS 피처 6개를 더한 모델(피처 157개, `config/csfxg_cfg.json`, `"gfs": "G1"`). 시드 5개 중앙값, 구성 mirror (2026-11-03 생성) |
| `e4csfxg5_mirror_dg` (`--with-gfs`) | `e4csfxg5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 이 기록을 쓴 2026-11-03 기준 미제출 (→ 2026-11-03 19:03 리더보드 6회차 제출, S 6,454,669,672. 현재 최고점·운영 모델) (→ 2026-11-04 7회차 `e4csfxgr5_mirror_dg`가 6,457,043,299로 최고점이 되어 이 파일은 더 이상 최고점이 아니다) |
| `e4csfxgr5_mirror` (`--with-g2`) | `e4csfxg5_mirror` 설정에 권역 청천 비율 피처 6개를 더한 모델(피처 163개, `config/csfxg2_cfg.json`, `"gfs": "G2"`). 시드 5개 중앙값, 구성 mirror (2026-11-03 생성) |
| `e4csfxgr5_mirror_dg` (`--with-g2`) | `e4csfxgr5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 이 기록을 쓴 2026-11-04 기준 미제출 (→ 정정: 2026-11-04 04:52 리더보드 7회차 제출, S 6,457,043,299. 현재 최고점) |
| `e4csfxgrc5_mirror` (`--with-p3`) | 0.5 × `e4csfxgr5_mirror` + 0.5 × CatBoost(G2와 같은 피처 163개, 시드 5개 중앙값). 구성 mirror (2026-11-05 생성) |
| `e4csfxgrc5_mirror_dg` (`--with-p3`) | `e4csfxgrc5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 이 기록을 쓴 2026-11-05 기준 미제출 (→ 2026-11-06 01:21 리더보드 8회차 제출, S 6,459,975,945. 현재 최고점·운영 모델) |
| `e4csfxgrdc5_mirror` (`--with-p8`) | 0.5 × 증류 학생(G2와 같은 피처 163개·설정, 학습 정답 = 실측 기상 교사 OOF, 시드 5개 중앙값) + 0.5 × CatBoost(`e4csfxgrc5_mirror`의 몫). 구성 mirror (2026-11-06 생성) |
| `e4csfxgrdc5_mirror_dg` (`--with-p8`) | `e4csfxgrdc5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 2026-11-06 23:15 리더보드 9회차 제출, S 6,460,152,986 (현재 최고점) |
| `e4csfxgrdcm5_mirror` (손 실행, `run_all` 없음) (→ 2026-11-08 `--with-p13` 추가) | 0.5 × 학생m(P8 학생과 같고 1800라운드, 정답 = P8 교사 OOF 저장본) + 0.5 × CatBoostm(P3 설정, 2400회). 구성 mirror (2026-11-07 생성, 3절 "P13 경로") |
| `e4csfxgrdcm5_mirror_dg` (손 실행) (→ `--with-p13`) | `e4csfxgrdcm5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 이 기록을 쓴 2026-11-08 기준 미제출 (→ 2026-11-08 00:09 리더보드 10회차 제출, S 6,461,031,923, 현재 최고점) |
| `e4csfxgrdcmt5_mirror` (손 실행, `run_all` 없음) | 0.5 × 학생t(P13 학생m + site_ratio 열, 164열, 1800라운드, 정답 = P8 교사 OOF 저장본) + 0.5 × CatBoostt(P3 설정, 2400회, 164열). 구성 mirror (2026-11-08 생성, 3절 "P15 경로") |
| `e4csfxgrdcmt5_mirror_dg` (손 실행) | `e4csfxgrdcmt5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 이 기록을 쓴 2026-11-08 기준 미제출 (→ 2026-11-08 19:16 리더보드 11회차 제출, S 6,459,154,545, [P15-LB] 악화) |
| `e4csfxgrdcmw5_mirror` (손 실행, `run_all` 없음) | 10회차 `e4csfxgrdcm5_mirror` 발전소별 예측(0.5 × 학생m + 0.5 × CatBoostm)에서 지금 0으로 예측하는 황혼 행(저녁·아침)만 학습 구간 고정 통계로 채움(모델 학습 없음). 구성 mirror (2026-11-11 생성, 3절 "P21 경로") |
| `e4csfxgrdcmw5_mirror_dg` (손 실행) | `e4csfxgrdcmw5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 2026-11-11 03:30 리더보드 12회차 제출, S 6,461,437,667 ([P21-LB] 차이 없음, 현재 최고점) |

제출하지 않은 실험(G3, G4, P2, P1, G5)은 문서 끝 "부록: 제출하지 않은 실험 (재현 대상 아님)"에 있고, 이 표와 5절 해시 표에는 넣지 않았다. P3(`e4csfxgrc5_*`)는 생성 기준을 넘어 [P3-SUB]대로 본문에 적었고, 이 기록을 쓴 2026-11-05 기준 리더보드에는 내지 않았다. (→ 2026-11-06 8회차로 제출했다)

## 1. 환경

- Python **3.13.7** (64-bit). 패키지는 `requirements.txt`에 실제 설치 버전으로 고정했다 (pandas 3.0.6, numpy 2.5.3, pyarrow 25.0.1, lightgbm 4.7.0 등).
- 설치 (프로젝트 폴더에서, PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"          # 한글 출력 인코딩 오류 방지 (하위 프로세스 포함)
```

- Windows PowerShell에서 출력을 파일로 돌리거나(`>`, `Tee-Object`) `-I`(격리 모드)로 실행할 때는 `-X utf8`을 붙인다.
  예: `.venv\Scripts\python.exe -X utf8 src\make_dg_submission.py --src e4csfxgrdcmw5_mirror --name e4csfxgrdcmw5_mirror_dg`
  - `-I`는 `PYTHONIOENCODING`을 무시해, 출력이 콘솔 기본 코드 페이지(cp949)로 나가 `t̄`(U+0304)·`—`(U+2014)에서 `UnicodeEncodeError`로 멈춘다 (2026-11-23 새 폴더 P21 재현의 `make_dg_submission` 첫 실행, 파일은 쓰기 전에 멈춤).
  - `-X utf8`은 하위 프로세스로 넘어가지 않는다. `make_dg_submission`이 띄우는 selftest를 위해 위의 `$env:PYTHONIOENCODING` 줄도 함께 둔다. 없으면 DG 파일은 저장되지만 selftest가 멈춰 종료 코드 1이 된다.

- 확인한 하드웨어 (2026-10-22 실측 환경)

| 항목 | 값 |
|---|---|
| 기종 | Samsung 960XGK 노트북 (전원 연결 상태) |
| CPU | Intel Core Ultra 7 155H, 코어 16개 / 논리 프로세서 22개, 최대 3.8 GHz |
| 메모리 | 31.6 GB (학습 중 여유 14 GB 이상 권장) |
| OS | Windows 11 Pro 10.0.26200 |

- 노트북은 **반드시 전원을 연결**한다. 배터리로 돌면 학습이 6~20배 느려진다 (`docs/RUNBOOK.md` 1-0).

### 외부 소스 (10/28 공지 기준)

운영 공지 10/28(외부 소스 이용 안내)은 코드 패키지도 외부 소스로 본다. 우리 코드의 외부 소스는 아래 PyPI 패키지 9개뿐이다 (`requirements.txt`). (→ 2026-11-03 정정: G1부터 외부 데이터 NOAA GFS도 쓴다. 아래 "외부 데이터" 절. 패키지는 이 9개 그대로다) (→ 2026-11-05 추가: P3 실험용 CatBoost와 의존 패키지 10개. 아래 둘째 표. 제출 경로에는 쓰지 않는다) (→ 2026-11-06 CatBoost와 의존 패키지 10개를 `requirements.txt`에 넣어 20개가 됐다. 8회차 재현 경로 `--with-p3`에 쓴다) (→ 2026-11-06 추가: P4 실험용 XGBoost 3.4.1 하나. 아래 셋째 표. 제출 경로에는 쓰지 않아 `requirements.txt`는 20개 그대로다)
라이선스 칸은 2026-10-28 `.venv` 파이썬의 `importlib.metadata.metadata(<패키지>)`에서 `License`, `License-Expression`, `License ::`로 시작하는 classifier 값을 그대로 옮겼다. 설치 버전은 9개 모두 `requirements.txt`와 같았다.

| 패키지 | 버전 | 출처 | 받는 방법 | License | License-Expression | 라이선스 classifier |
|---|---|---|---|---|---|---|
| pandas | 3.0.6 | PyPI | `pip install -r requirements.txt` | 전문 31줄, 첫 줄 `BSD 3-Clause License` | 메타데이터 없음 | `License :: OSI Approved :: BSD License` |
| numpy | 2.5.3 | PyPI | `pip install -r requirements.txt` | 메타데이터 없음 | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | 메타데이터 없음 |
| pyarrow | 25.0.1 | PyPI | `pip install -r requirements.txt` | 메타데이터 없음 | `Apache-2.0` | 메타데이터 없음 |
| lightgbm | 4.7.0 | PyPI | `pip install -r requirements.txt` | 메타데이터 없음 | `MIT` | 메타데이터 없음 |
| scipy | 1.18.1 | PyPI | `pip install -r requirements.txt` | 전문 915줄, 첫 줄 `Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.` | 메타데이터 없음 | `License :: OSI Approved :: BSD License` |
| narwhals | 2.26.0 | PyPI | `pip install -r requirements.txt` | 메타데이터 없음 | `MIT` | 메타데이터 없음 |
| python-dateutil | 2.9.0.post0 | PyPI | `pip install -r requirements.txt` | `Dual License` | 메타데이터 없음 | `License :: OSI Approved :: BSD License`, `License :: OSI Approved :: Apache Software License` |
| six | 1.17.0 | PyPI | `pip install -r requirements.txt` | `MIT` | 메타데이터 없음 | `License :: OSI Approved :: MIT License` |
| tzdata | 2026.5 | PyPI | `pip install -r requirements.txt` | `Apache-2.0` | 메타데이터 없음 | 메타데이터 없음 |

- pandas·scipy의 `License`는 라이선스 전문이라 첫 줄과 줄 수만 적었다. scipy 전문에는 Windows 바이너리에 함께 들어가는 구성요소가 적혀 있다: OpenBLAS `BSD-3-Clause`, LAPACK `BSD-3-Clause-Open-MPI`, GCC runtime library `GPL-3.0-or-later WITH GCC-exception-3.1`.
- 비상업(NC) 라이선스 표기는 없다. 9개 `License` 값에서 commercial 관련 단어가 나온 곳은 scipy 전문 속 GPL-3.0 본문 두 곳뿐이다 (6조 c항 목적 코드 전달 방식의 "noncommercially", "User Product" 정의의 "commercial").

**P3 실험용 패키지 11개 (2026-11-05 설치, 규칙 [P3-SCREEN]):** 제출 경로(`run_all.py`)는 CatBoost를 쓰지 않으므로 `requirements.txt`에는 넣지 않았고, 아래 표의 버전을 명시해 따로 설치했다. CatBoost가 제출 파일에 쓰이면 `requirements.txt`와 `run_all.py`에 함께 넣어야 한다. 사전학습 가중치는 쓰지 않는다. 우리 코드가 직접 쓰는 것은 catboost뿐이다. 나머지 10개는 catboost 휠의 필수 의존 패키지다. (→ 2026-11-05 추가: P3 제출 파일을 만들었다. 절차는 3절 "P3 경로". 리더보드 제출 전이라 `requirements.txt`·`run_all.py`에는 아직 넣지 않았다) (→ 2026-11-06 `requirements.txt`에 넣었다. 새 `.venv`는 `pip install -r requirements.txt`만 하면 된다. 아래 명령은 기존 `.venv`에 더할 때만 쓴다)

받는 방법 (프로젝트 폴더, PowerShell, `.venv`):

```powershell
.venv\Scripts\python.exe -m pip install catboost==1.2.10 matplotlib==3.11.2 plotly==7.1.0 pillow==13.0.0 fonttools==4.68.0 contourpy==1.4.0 pyparsing==3.3.3 packaging==26.3 kiwisolver==1.5.1 graphviz==0.21 cycler==0.12.1
```

라이선스 칸은 `importlib.metadata`의 값을 그대로 옮겼고, 이름이 없는 칸은 `LICENSE` 파일을 읽어 `파일 확인`에 적었다. 접근 날짜 2026-11-05. 휠 주소와 전체 메타데이터는 `outputs/p3_pip_report_install.json`, `outputs/p3_licenses.json`에 있다.

| 패키지 | 버전 | 출처 | 용도 | License | License-Expression | 라이선스 classifier | 파일 확인 | 휠 | 휠 SHA256 |
|---|---|---|---|---|---|---|---|---|---|
| catboost | 1.2.10 | PyPI | P3 학습기 | `Apache License, Version 2.0` | 메타데이터 없음 | 메타데이터 없음 | 휠의 dist-info에 LICENSE 파일 없음. 메타데이터 값만 확인 | `catboost-1.2.10-cp313-cp313-win_amd64.whl` | `5ede858e634d6d0f521bf6dd6fad9374f23d37049ee48e0779ccd2a372632cb1` |
| matplotlib | 3.11.2 | PyPI | catboost 의존 패키지 | 전문 1253줄, 첫 줄 `License agreement for matplotlib versions 1.3.0 and later` | 메타데이터 없음 | `License :: OSI Approved :: Python Software Foundation License` | 파일 확인: Matplotlib 자체 라이선스(비독점·무상·전 세계, 복제·배포·사용 허용). 함께 들어간 글꼴·구성요소의 SIL OFL 1.1, MIT, Apache-2.0, BSD 계열 본문 포함 | `matplotlib-3.11.2-cp313-cp313-win_amd64.whl` | `bc067c462a86f0e57bf52fc6e058d90171a5420007dac00c46e90153050c69a7` |
| plotly | 7.1.0 | PyPI | catboost 의존 패키지 | 메타데이터 없음 | `MIT` | `License :: OSI Approved :: MIT License` | 메타데이터 값으로 충분 | `plotly-7.1.0-py3-none-any.whl` | `dbb7fa18afce40d0a8e80d1bf162eceb3faa0ce5a77fe741ad09a74cf78f53f3` |
| pillow | 13.0.0 | PyPI | catboost 의존 패키지 | 메타데이터 없음 | `MIT-CMU` | 메타데이터 없음 | 메타데이터 값으로 충분 | `pillow-13.0.0-cp313-cp313-win_amd64.whl` | `9dda0788a9932776a75d8bcc020076edc308ce2508b51f6739a45e3158b3fc42` |
| fonttools | 4.68.0 | PyPI | catboost 의존 패키지 | `MIT` | 메타데이터 없음 | 메타데이터 없음 | 메타데이터 값으로 충분 | `fonttools-4.68.0-cp313-cp313-win_amd64.whl` | `6ed796b220654b4d37ad20af73419ec7969b669dd678cab88afb602c5683a331` |
| contourpy | 1.4.0 | PyPI | catboost 의존 패키지 | 메타데이터 없음 | `BSD-3-Clause` | 메타데이터 없음 | 메타데이터 값으로 충분 | `contourpy-1.4.0-cp313-cp313-win_amd64.whl` | `6507a016976a75a15aee47809a34605de6244ccc056e6164bf9fb14b27eecad4` |
| pyparsing | 3.3.3 | PyPI | catboost 의존 패키지 | 메타데이터 없음 | `MIT` | 메타데이터 없음 | 메타데이터 값으로 충분 | `pyparsing-3.3.3-py3-none-any.whl` | `ece8c00a69cf01b45d0b1dedabb469c90d8caf996d4fda40f147627a122849a4` |
| packaging | 26.3 | PyPI | catboost 의존 패키지 | 메타데이터 없음 | `Apache-2.0 OR BSD-2-Clause` | 메타데이터 없음 | 메타데이터 값으로 충분 | `packaging-26.3-py3-none-any.whl` | `d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c` |
| kiwisolver | 1.5.1 | PyPI | catboost 의존 패키지 | 전문 71줄, 첫 줄 `=========================` | 메타데이터 없음 | `License :: OSI Approved :: BSD License` | 파일 확인: Modified BSD License (파일 본문에 이름 표기) | `kiwisolver-1.5.1-cp313-cp313-win_amd64.whl` | `dc23390afe9f4ef9ac3bcc72a03a56eebbde03f4c571a32cb38f859cff9a6524` |
| graphviz | 0.21 | PyPI | catboost 의존 패키지 | 메타데이터 없음 | `MIT` | 메타데이터 없음 | 메타데이터 값으로 충분 | `graphviz-0.21-py3-none-any.whl` | `54f33de9f4f911d7e84e4191749cac8cc5653f815b06738c54db9a15ab8b1e42` |
| cycler | 0.12.1 | PyPI | catboost 의존 패키지 | 전문 27줄, 첫 줄 `Copyright (c) 2015, matplotlib project` | 메타데이터 없음 | `License :: OSI Approved :: BSD License` | 파일 확인: 이름 표기 없음. 본문이 BSD 3조항 문구와 같음(내 판단), classifier는 BSD | `cycler-0.12.1-py3-none-any.whl` | `85cef7cff222d8644161529808465972e51340599459b8ac3ccbac5a854e0d30` |

- 설치 기록: 직전 dry-run이 설계안 4장 표와 일치(11개 버전, catboost 휠 SHA256)해 설치했다. 첫 설치 시도는 DNS 오류(`getaddrinfo failed`)로 아무것도 깔리지 않았고, 같은 명령을 dry-run부터 다시 해 설치했다. `outputs/p3_piplist_diff.txt`는 추가 11줄뿐이고 기존 패키지 변경은 없다. `pip check` 이상 없음. 설치 뒤 numpy 2.5.3, pandas 3.0.6, lightgbm 4.7.0 그대로다.
- 비상업(NC) 라이선스 표기는 없다. 11개의 메타데이터 `License`와 dist-info 라이선스 파일, matplotlib 글꼴 라이선스에서 `noncommercial`·`commercial use`·`personal use only`·`research use only`를 찾은 결과 pillow `LICENSE` 424줄 1곳이다. 함께 들어간 구성요소의 GPL v2 본문 3조 c항으로, 소스 제공 방식에 관한 조항이고 사용을 제한하지 않는다.
- 이 검색은 라이선스 파일에 한정된다. catboost 휠은 dist-info에 라이선스 파일이 없어 메타데이터 값(`Apache License, Version 2.0`)만 확인했다.

**P4 실험용 패키지 1개 (2026-11-06 설치, 규칙 [P4-SCREEN]):** 제출 경로(`run_all.py`)는 XGBoost를 쓰지 않으므로 `requirements.txt`에는 넣지 않았다(20개 그대로). 사전학습 가중치는 쓰지 않는다. 의존 패키지 numpy·scipy는 이미 설치된 버전(2.5.3·1.18.1)으로 충족돼 새로 깔린 패키지는 xgboost 하나다. 설치 조건과 확인 과정은 `docs/PLAN_p4_20261106.md` 4장, 기록은 `outputs/p4_install/`(dry-run 보고서, 설치 출력, `pip list` 전후, `pip check`)에 있다. 접근 날짜 2026-11-06.

받는 방법 (프로젝트 폴더, `.venv`, 해시 고정):

```powershell
.venv\Scripts\python.exe -m pip install --no-deps --require-hashes -r outputs\p4_install\req_xgboost.txt   # xgboost==3.4.1 --hash=sha256:2d30fa51…
```

| 패키지 | 버전 | 출처 | 용도 | License | License-Expression | 라이선스 classifier | 파일 확인 | 휠 | 휠 SHA256 |
|---|---|---|---|---|---|---|---|---|---|
| xgboost | 3.4.1 | PyPI | P4 학습기 | 메타데이터 없음 | `Apache-2.0` | 메타데이터 없음 | dist-info에 `licenses/LICENSE` 있음 | `xgboost-3.4.1-py3-none-win_amd64.whl` (48,942,686바이트, 압축 전 57.8 MB) | `2d30fa513673101f542fdcbd18f30c8f96c064046f798635ac08663e9969f81b` |

- 설치 기록: 사용자가 정한 조건 (a) 기존 20개 패키지 변경 없음, (b) 라이선스 Apache-2.0, (c) 새 패키지 합계 300 MB 이하를 dry-run으로 모두 확인한 뒤 설치했다. `pip list` 차이는 `xgboost==3.4.1` 한 줄뿐이고 `pip check` 이상 없음. 휠 주소 `https://files.pythonhosted.org/packages/2f/3c/925394671f6a1668e2a71886de66e80be694eaf37f615cec74eefaf43107/xgboost-3.4.1-py3-none-win_amd64.whl`.
- 결정성 메모: 같은 시드·같은 `nthread`면 예측이 바이트까지 같고, `nthread` 4와 8은 합성 데이터에서 값이 달랐다(설계 2장). 그래서 `nthread` 8로 고정한다.

- 외부 데이터·외부 API·사전학습 모델은 쓰지 않는다. 인터넷 연결이 필요 없다. (→ 10/28 공지 기준 외부 소스는 위 표의 PyPI 공개 패키지뿐) (→ 2026-11-03 정정: G1(`e4csfxg5_*`)부터 외부 데이터 NOAA GFS DSWRF를 쓴다(아래 절). GFS를 받을 때만 인터넷이 필요하고, 학습·추론은 받아 둔 저장본만 읽어 외부 API를 호출하지 않는다. `run_all.py`의 기본·`--with-cs`·`--with-fx` 경로는 GFS를 쓰지 않아 원래 문장이 그대로 맞다. 사전학습 모델은 G1에서도 쓰지 않는다)

### 외부 데이터: NOAA GFS DSWRF (G1부터, 10/28 공지 ⑧)

G1 피처 6개(`gfs_sw`, `gfs_sw_lead1`, `gfs_sw_day`, `gfs_sw_dmax`, `gfs_sw_dmin`, `gfs_kt`)의 재료인 지표면 하향 단파복사(DSWRF) 예보다. 대회 제공 데이터가 아니다. 공지 확인 목록 8개와 확인 과정은 `docs/PLAN_gfs_20261103.md` 5장·8장·9-9에 있다.

**`run_all.py`에는 G1 경로와 GFS 다운로드 단계가 아직 없다.** 아래 받는 방법과 3절 "G1 경로"를 손으로 실행한다. (→ 2026-11-03 `run_all.py --with-gfs`가 아래 받기·점검과 `manifest.csv` 해시 대조를 학습 전에 실행한다. 재현 실행은 아직 하지 않았다. 3절 "G1 경로")

**기록 시각 (2026-11-03):** 이 절을 포함한 GFS 기록은 G1 제출(리더보드 6회차, 19:03) 전인 18:08:36에 작업 트리에 저장했지만, **저장소 커밋은 제출 뒤인 19:19:11(`2c625d5`)이다. 커밋이 제출보다 16분 늦었다.** 18:08은 파일 수정 시각이고, 저장소 기록으로 남은 시각은 커밋 시각이다. `2c625d5`의 내용은 18:08 저장본 그대로이고, 이 문단과 제출 표시는 뒤 커밋에서 더했다.

**출처**

| 구분 | 주소 | 이번 사용 |
|---|---|---|
| 주 출처 | AWS `noaa-gfs-bdp-pds`: `https://noaa-gfs-bdp-pds.s3.amazonaws.com` (안내 https://registry.opendata.aws/noaa-gfs-bdp-pds) | 전부. `manifest.csv` 30,256행 모두 이 주소다 |
| 예비 | Google `global-forecast-system`: `storage.googleapis.com/global-forecast-system` | 쓰지 않았다. Google 안내 페이지는 오류로 읽지 못해 라이선스 문구를 확인하지 못했다(NODD 범위로 봄). `fetch_gfs.py`에는 주소를 바꾸는 인자가 없고, manifest에 주소가 들어가므로 Google에서 받으면 manifest SHA256이 달라진다 |

**라이선스 원문 (2026-11-03 대조)**

| 출처 | 원문 | 주소 |
|---|---|---|
| AWS NODD | "NOAA data disseminated through NODD are open to the public and can be used as desired." | https://registry.opendata.aws/noaa-gfs-bdp-pds |
| NWS | "in the public domain, unless specifically noted otherwise, and may be used without charge for any lawful purpose" | https://www.weather.gov/disclaimer |

- GFS 파일 자체의 근거는 NODD 문장이고, NWS 문장은 NWS 웹 페이지의 정보를 대상으로 한다.
- 두 문장 모두 "상업"이라는 단어는 없다. 상업 이용을 포함한다는 것은 우리가 읽은 판단이고, 운영측 확인 답변은 이 문서에 기록돼 있지 않다.
- 같은 NODD 페이지의 조건: "NOAA requests attribution for the use or dissemination of unaltered NOAA data.", "it is not permissible to state or imply endorsement by or affiliation with NOAA.", "If you modify NOAA data, you may not state or imply that it is original, unaltered NOAA data."
- NWS 문장은 "so long as you do not:"으로 이어진다. 조건은 자기 것이라 주장하지 않기, 보증·제휴를 암시하지 않기, 내용을 고쳐 공식 자료로 내놓지 않기다 (요약).

**출처 표기 문구 (이 문서와 발표 자료에 쓴다)**

> NOAA Global Forecast System (GFS) was accessed on 2026-11-03 from https://registry.opendata.aws/noaa-gfs-bdp-pds. G1 피처는 GFS DSWRF를 33~39°N·125~130°E 사각형에서 시간 평균·영역 평균으로 가공한 값이며, 원본 그대로의 NOAA 자료가 아니다.

앞 문장은 안내 페이지의 인용 형식이고, 날짜는 전체 다운로드 날짜다. 보증·제휴로 읽히는 표현은 쓰지 않는다.

**받는 방법**

```powershell
python src/fetch_gfs.py --plan      # 접속 없이 계획만 출력
python src/fetch_gfs.py             # 전체 받기. 끊기면 같은 명령으로 이어받는다 (인터넷 필요)
python src/fetch_gfs.py --verify    # 접속 없이 저장본 점검, manifest.csv 작성, SHA256 출력
```

| 항목 | 값 |
|---|---|
| 대상 실행 | 매일 00 UTC, 2021-03-23(v16 첫 00 UTC 실행) ~ 2026-05-30(평가 구간 마지막 대상일 2026-05-31의 실행) |
| 늦은 4일 | 2021-06-14, 2022-11-30, 2023-01-20, 2023-05-01 실행은 받지 않고, 그 대상일의 GFS 피처는 NaN이다. grib 또는 `.idx` 일부가 실행 후 8시간(전날 17:00 KST)이 지나 올라온 날이다. 4일 모두 학습 구간이다 |
| 예보 시간 | f020~f035 16개 (ts 6~20의 시간 평균에 필요한 파일) |
| 받는 방식 | `.idx`에서 `:DSWRF:surface:` 위치를 찾아 그 메시지만 HTTP Range로 받는다. AWS 계정이 필요 없다. 원본 GRIB는 저장하지 않는다 |
| 영역 | 33~39°N·125~130°E, 25×21 = 525점. 남한 경위도 범위를 둥근 수로 정했고 `sites.csv` 좌표는 보지 않았다 |
| 피처에 쓰는 방식 | 격자점 단순 평균 하나를 한 시각의 모든 발전소에 같은 값으로 쓴다. 발전소별 격자·관측소를 고르지 않는다 |
| 저장 | `data/external/gfs/runs/YYYYMMDD.npz`, `data/external/gfs/manifest.csv`. `data/`는 git에 없어 새 PC에서는 받아야 한다 |
| 규모 (2026-11-03 실측) | 12:26~13:00 KST, 메시지 30,256개, 요청 60,512회, 25.82 GB 전송, 약 33분, 실패 0회. 저장본 `.npz` 합계 44.5 MB |
| 패키지 | 새 패키지 없음. `gfs_grib.py`, `fetch_gfs.py`, `gfs_features.py`는 표준 라이브러리와 위 표의 numpy·pandas만 쓴다. 해독기 대조용 `src/diag_gfs_decoder.py`만 임시 가상환경의 eccodes를 썼고, 제출 파일 생성 경로에는 들어가지 않는다 |

**공개 시각 근거 (−665분)**

- 쓰는 실행은 대상일 전날 00 UTC(09:00 KST) 하나다. 근거는 NCEP 생산 시각표(`www.nco.ncep.noaa.gov/pmb/nwprod/prodstat/`, 2026-11-02 15:17 UTC 조회, 00 UTC 주기, 30일 이동평균)다. f036까지 03:51:47 UTC, f039를 포함한 48시간 제품이 03:55:00 UTC에 끝난다.
- 03:55 UTC는 전날 12:55 KST이고, 대상일 0시 기준 **−665분**이다. 기준 −420분(전날 17:00 KST)보다 4시간 5분 이르다.
- **한계:** 이 시각표는 조회 시점의 30일 평균이고, 2021~2026년 날짜별 공식 기록은 찾지 못했다. 참고로 버킷 게시 시각으로 본 평가 구간 365회 게시 지연은 최대 5.93시간(중앙값 3.96), 8시간 초과 0회다.

**파일 해시**

- `data/external/gfs/manifest.csv` SHA256 `55449808E53C1A519128B6B0F99D3A8BF1580E6A40A60E10F426EEF14B779673`, 저장 실행 **1,891회**, 30,256행(메시지별 주소·바이트 범위·SHA256·Last-Modified·ETag). LF로 저장돼 원본·LF 해시가 같다.
- `src/gfs_features.py`가 이 해시와 실행 수를 확인하고, 다르면 G1 피처를 만들지 않는다. `run_all.py --with-gfs`도 학습 전에 같은 해시를 대조한다.
- 저장본 점검 (`--verify`, 종료 코드 0, 2026-11-03): 평가 구간 365회 없음 0·NaN 0, 값 범위 0~983 W/m².

**한계**

- 다시 받기 대조는 같은 날 표본 73개뿐이다 (12:18~12:20에 받은 표본과 전체 다운로드의 SHA256이 모두 같음). 날짜를 두고 다시 받아 본 적은 없다.
- AWS 안내에서 보관 기간을 약속하는 문구를 찾지 못했다.
- GFS v16.4.0의 시행 여부를 확인하지 못했다. 시행됐다면 평가 구간과 겹칠 수 있다 (PLAN 8장 d).
- `fetch_gfs.py`의 받기 단계는 `train_final.py`와 같은 전원 규칙(`power_gate`·`power_watch`)을 쓴다. 배터리로 확인되면 멈추고(받는 중이면 종료 코드 3), 전원 상태를 알 수 없으면(Windows 밖 등) 경고만 출력하고 계속한다. 절전 방지(`SetThreadExecutionState`)는 Windows에서만 호출하고 다른 OS에서는 건너뛴다. Windows 밖에서 실제로 실행해 확인하지는 않았다.

### G2 권역 피처 (같은 GFS 저장본)

**`run_all.py`에 G2 경로는 아직 없다.** 절차는 3절 "G2 경로 (손 실행)"이다. (→ 2026-11-04 `run_all.py --with-g2`를 추가했다. 3절 "G2 경로". 재현 실행은 아직 하지 않았다)

G2는 G1 피처 157개 뒤에 권역 청천 비율 6개를 더한 모델이다(피처 163개). **새 외부 소스와 새 다운로드는 없다.** 위 GFS 저장본을 그대로 읽고, `manifest.csv` SHA256도 위 값 그대로다. `src/gfs_features.py`가 G2에서도 이 해시와 실행 수를 확인한다.

피처 6개: `gfs_kt_sudo`, `gfs_kt_gangwon`, `gfs_kt_chungcheong`, `gfs_kt_honam`, `gfs_kt_yeongnam`, `gfs_kt_jeju`.

**권역 표.** 규칙 커밋 `da79ea3`의 `docs/PLAN_gfs_20261103.md` 10-2와 같고, 코드는 `gfs_features.G2_REGIONS`다. 범위는 양 끝을 포함한다.

| 권역 | 행정구역 | 위도 (°N) | 경도 (°E) | 격자점 | 고정 중심 | 열 |
|---|---|---|---|---|---|---|
| 수도권 | 서울·인천·경기 | 37.0~38.25 | 126.25~127.5 | 36 | 37.625, 126.875 | `gfs_kt_sudo` |
| 강원 | 강원 | 37.25~38.5 | 127.75~129.25 | 42 | 37.875, 128.5 | `gfs_kt_gangwon` |
| 충청 | 대전·세종·충남·충북 | 36.25~36.75 / 37.0 | 126.0~128.0 / 127.75~128.0 | 27 + 2 = 29 | 36.625, 127.0 | `gfs_kt_chungcheong` |
| 호남 | 광주·전북·전남 | 34.25~36.0 | 126.0~127.75 | 64 | 35.125, 126.875 | `gfs_kt_honam` |
| 영남 | 부산·대구·울산·경북·경남 | 34.75~36.0 / 36.25~37.0 | 128.0~129.5 / 128.25~129.5 | 42 + 24 = 66 | 35.875, 128.75 | `gfs_kt_yeongnam` |
| 제주 | 제주 | 33.0~33.75 | 126.0~127.0 | 20 | 33.375, 126.5 | `gfs_kt_jeju` |

여섯 권역은 525점 중 257점을 쓰고 서로 겹치지 않는다. 나머지 268점(바다, 휴전선 북쪽, 일부 섬)은 권역 열에 쓰지 않으며 G1 열에는 그대로 쓰인다.

- **계산:** `gfs_kt_<권역>` = min(H̄_r(ts) ÷ max(G_r(ts), 50), 3.0). H̄_r은 권역 격자점의 단순 평균(면적 가중 없음), G_r은 `pipeline.ghi_clear_hourly(ts, 권역 고정 중심)`이다. NaN 위치는 `gfs_kt`와 같다.
- **쓰는 방식:** 한 시각에 모든 발전소가 같은 값이고 권역마다 별도 열이다. 발전소별로 권역을 고르는 코드와 피처는 없고, `gfs_features.py`는 `sites.csv`를 읽지 않는다.
- **원천 시각·종류:** −665분(G1과 같은 실행), `external_gfs`·`solar_calc`.
- **허용 근거:** [공식, 게시판 공개 질문 답변 11/03] "미리 정한 몇 개 권역의 평균을 별도 열로 만들어 모든 발전소에 똑같이 넣는 것도 허용, 발전소마다 권역을 골라 붙이지 않으면 됨. 제공된 위경도를 모델 입력으로 함께 쓰는 것은 됨" (사용자 전달 문구, `docs/INQUIRY_20261011.md`). 질문 예시는 5권역이고 G2는 제주를 더한 6권역이다. 발전소 유무를 보지 않기 위해 제주를 넣었다.
- **권역을 정한 방법:** 시·도 위치에 대한 일반 지리 지식으로 정했다. 시·도 경계 파일을 받으면 외부 소스가 늘어나므로 직사각형으로 근사했다.
- **점검:** `gfs_features.check_regions`가 겹침 없음, 점 수 합 257, 시·도청 소재지 17곳 일치를 확인한다. 시 단위 표본 34곳 중 4곳(여주, 철원, 제천, 김천)은 근사 때문에 다른 권역에 들지만 경계를 고치지 않았다. 도시 좌표는 일반 지식으로 적었고 공식 자료와 대조하지 않았다.
- **한계:** 권역 표를 정할 때 발전소 분포를 보지 않았지만, 프로젝트 전체로 보면 위경도 구간별 비중을 출력한 진단이 이전에 있었다 (PLAN 10-2). GFS v16.4.0 시행 여부를 확인하지 못한 점은 G1과 같다.

**출처 표기 문구 (G2를 쓸 때 위 문구에 덧붙인다)**

> G2 권역 피처는 같은 GFS DSWRF를 6개 권역의 격자점에서 시간 평균·권역 평균한 뒤 청천 일사로 나눈 값이며, 원본 그대로의 NOAA 자료가 아니다.

## 2. 데이터 배치

배포 파일을 아래처럼 `data/raw/`에 그대로 둔다. 코드는 `data/raw/`를 읽기만 한다.
아래 SHA256은 우리가 받은 배포본 기준이다. 다르면 배포본이 바뀐 것이므로 결과 해시도 달라질 수 있다.

```
data/raw/
  sites.csv                 93D166FFFD009C3643DB748FC6D5A1D48851E5F70B314171130E6AB6B7997EA2
  smp.csv                   396BFADB73332F5B8CE61821AD9425EE93052CED2B71F0666CF071D2B95FA79C  (검증기의 채점 시각 목록용, SMP 값은 쓰지 않음)
  train/generation.parquet  A2C334A5D2DD0983BE78C7AC138E25A013CF70FD9D027515953129EA79964E95
  train/smp.csv             6AE610FC3E527E603681DA3867ECD79D210ED24A17E676AC16149BA7D349645B
  train/forecast_wa.parquet A2BDA6853D5DCC2DC140E976C1CBC75D0D9A085B41BA17F5AC994704D364A784
  train/forecast_wb.parquet E8E5DE90652C1E949E695B3F8B7F3E1001D3C4A02E3961A42BCA1921D2439483
  train/observed_wa.parquet E002265B5A7B92D8272DB4F72043AFDDC472BDE9A4C1704B3A266002655BA2B9  ([DG] 맑은 시각 선택용, 학습 구간만)
  train/observed_wb.parquet D4CB3EE33F0555083285E65CD7D43C2D0A16E19FCC62B4CFFA95799131817AAC
  test/forecast_wa.parquet  610029E17C00CEC1498FC2E48A980269496ECE977E81D3D57302361A064A5EAB
  test/forecast_wb.parquet  FE03948B231C50E4688F1F4CDCEF1613CB36C72B0E1F93972824B707ABE04219
```

- `data/`와 `outputs/submissions/`는 git에 올리지 않는다 (`.gitignore`).
- 설정 파일 2개(`best_stage1_cfg.json`, `composition_mirror.csv`)는 원래 `data/processed/`에 만들어지는 파일이라 git에 없다.
  그래서 같은 내용의 사본을 `config/`에 두었다 (`.gitattributes`로 바이트 그대로 저장). `run_all.py`가 config/ 사본의 원본 SHA256을 확인하고, `data/processed/`에 없으면 복사, 있으면 원본 SHA256이 같은지 확인한다.
  - `config/best_stage1_cfg.json`: E4 설정 `{"mode": "both", "m2": true, "cs": true, "ctx": true, "weight": "smpkcap"}`. 원래 `src/exp_features.py`(피처 비교 실험)가 쓴 파일이다.
  - `config/composition_mirror.csv`: 구성 mirror (253곳, G1 128곳 21,372.5 kW / G2 125곳 21,282.9 kW). `sites.csv`의 `wa_station`·`capacity_kw`만으로 만든 구조적 분할이고 오차는 쓰지 않는다.
    `src/optimize_composition.py`의 `mirror_split(sites, 설비용량 합, np.random.default_rng(42))`로 다시 만들면 이 파일과 같다 (2026-10-22 확인).
  - `config/cs_cfg.json` (`--with-cs`만): `best_stage1_cfg.json`의 cfg에 `"target": "cs"` 한 줄만 더한 파일. `data/processed/`로 복사하지 않고 `train_final.py --cfg config/cs_cfg.json`으로 바로 읽는다. 원본 SHA256 `C9D2C088539E884D4CCC362339F3D303B7A45C544BEFFCD3DD3C71BF6306A44E`.
  - `config/csfx_cfg.json` (`--with-fx`만): cfg가 `cs_cfg.json`의 cfg에 `"fx": "F1"`을 더한 파일. `data/processed/`로 복사하지 않고 `train_final.py --cfg config/csfx_cfg.json`으로 바로 읽는다. 다른 config 파일과 달리 LF로 저장돼 있어 원본·LF 해시가 같다. 원본 SHA256 `9C4ABE69AD56ABFF23F3FE8B1A9A30E0C4EE2E2FA29D76BE031E98D25B56E12E`.
  - `config/csfxg_cfg.json` (`--with-gfs`만): cfg가 `csfx_cfg.json`의 cfg에 `"gfs": "G1"`을 더한 파일. `data/processed/`로 복사하지 않고 `train_final.py --cfg config/csfxg_cfg.json`으로 바로 읽는다. LF로 저장돼 있어 원본·LF 해시가 같다. 원본 SHA256 `754CB910B627190E5341844F4A63D66EF50BA15ACB16055D0795BA9FE30CDBFF`.
  - `config/csfxg2_cfg.json` (`--with-g2`만, `run_all.py`가 학습 전에 원본 SHA256을 확인한다): cfg가 `csfxg_cfg.json`의 cfg에서 `"gfs"` 값만 `"G2"`로 다른 파일. `data/processed/`로 복사하지 않고 `train_final.py --cfg config/csfxg2_cfg.json`으로 바로 읽는다. LF로 저장돼 있어 원본·LF 해시가 같다. 원본 SHA256 `29DD7E6489BB5BB8F2EEE6F09696477AC747D2ACB5AF7A06FA440D6223BA89E4`.

## 3. 실행

### 한 번에 (권장)

```powershell
.venv\Scripts\python.exe src\run_all.py                 # 새 PC: e4ens5_mirror, e4ens5_mirror_dg 생성
.venv\Scripts\python.exe src\run_all.py --dry-run       # 실행할 명령만 보기
.venv\Scripts\python.exe src\run_all.py --with-cs       # 위 2종 + 청천 기준 목표 2종(e4cs5_mirror, e4cs5_mirror_dg), 약 1시간
.venv\Scripts\python.exe src\run_all.py --with-cs --with-fx   # 위 4종 + cs+F1 2종(e4csfx5_mirror, e4csfx5_mirror_dg), 약 1시간 30분 (예상)
.venv\Scripts\python.exe src\run_all.py --with-cs --with-gfs  # 기본·cs 4종 + GFS 받기 + cs+F1+G1 2종(e4csfxg5_mirror, e4csfxg5_mirror_dg), 약 2시간 (예상). 받을 것이 있을 때만 인터넷 필요
.venv\Scripts\python.exe src\run_all.py --with-cs --with-fx --with-gfs   # 8종 전부, 약 2시간 30분 (예상)
.venv\Scripts\python.exe src\run_all.py --with-cs --with-g2    # 기본·cs 4종 + GFS 받기 + cs+F1+G2 2종(e4csfxgr5_mirror, e4csfxgr5_mirror_dg), 약 2시간 10분 (예상, → 정정: 2026-11-04 실측 약 2시간 1분, 4절). 받을 것이 있을 때만 인터넷 필요
.venv\Scripts\python.exe src\run_all.py --with-cs --with-g2 --with-p3   # 위 + G2와 CatBoost 50:50 결합 2종(e4csfxgrc5_mirror, e4csfxgrc5_mirror_dg, 리더보드 8회차). 약 2시간 30분(GFS 복사) 또는 약 3시간 5분(새로 받기) (예상, 재현 실행 전. 3절 "P3 경로") (→ 정정: 2026-11-06 실측 약 2시간 30분(149분 50초, GFS 복사), 4절)
.venv\Scripts\python.exe src\run_all.py --with-cs --with-g2 --with-p3 --with-p8   # 위 + 증류 학생과 CatBoost 50:50 결합 2종(e4csfxgrdc5_mirror, e4csfxgrdc5_mirror_dg, 리더보드 9회차·최고점). 약 3시간 20분(GFS 복사) (예상, 재현 실행 전. 3절 "P8 경로") (→ 정정: 2026-11-07 실측 약 3시간 25분(205분 01초, GFS 복사), 4절)
.venv\Scripts\python.exe src\run_all.py --with-cs --with-fx --with-gfs --with-g2   # 10종 전부, 약 3시간 10분 (예상)
.venv\Scripts\python.exe src\run_all.py --with-cs --with-g2 --with-p3 --with-p8 --with-p13   # 위 P8까지 + 학습량 결합 2종(e4csfxgrdcm5_mirror, e4csfxgrdcm5_mirror_dg, 리더보드 10회차·최고점). 약 6시간 50분(GFS 복사) (예상, 재현 실행 전. 3절 "P13 경로")
```

`--with-cs`는 기본 단계(1~4) 뒤에 5) cs `train_final`, 6) cs `make_dg_submission`, 7) cs 두 폴더 검증기 2종을 더 실행하고, SHA256은 4개 폴더를 비교한다. 기본 실행(인자 없음)은 바뀌지 않는다 (`--dry-run` 출력 동일, 2026-10-23 확인).

`--with-fx`는 앞 단계 뒤에 cs+F1 `train_final`, `make_dg_submission`, 두 폴더 검증기 2종을 더 실행하고, SHA256 비교에 2개 폴더를 더한다. 단계 번호는 `--with-cs`가 있으면 8~10, 없으면 5~7이다. 기본 실행과 `--with-cs`는 바뀌지 않는다 (인자 조합 6가지 `--dry-run` 출력 바이트 동일, 2026-11-03 확인).

- `e4cs5_mirror`·`e4cs5_mirror_dg`가 필요하다. F1의 `make_dg_submission`이 새로 계산한 s·t̄가 [DG-final]과 같은지 이 두 폴더(이름 고정)로 확인하기 때문이다. 폴더가 없고 이번 실행에서 그 이름으로 만들지도 않으면 `run_all.py`가 학습 전에 멈추므로, 새 PC에서는 `--with-cs`를 함께 준다.
- F1 경로의 `train_final.py`는 배터리로 확인되면 학습 전·학습 중 모두 멈추고(학습 중이면 종료 코드 3), 가용성 검사 경고가 있어도 멈춘다. 전원 상태를 알 수 없으면(Windows 밖 등) 경고만 출력하고 계속한다. Windows 밖에서 이 경로를 실제로 실행해 확인하지는 않았다.
- 이미 만든 PC에서 다시 확인하려면 `--name`, `--dg-name`, `--fx-name`, `--fx-dg-name`에 새 이름을 준다. 기존 `e4cs5_mirror`·`e4cs5_mirror_dg`를 읽으므로 `--with-cs`는 없어도 된다.

`--with-gfs`는 입력 확인 뒤, 전처리 전에 GFS를 받아 점검하고, 맨 뒤에 cs+F1+G1 `train_final`, `make_dg_submission`, 두 폴더 검증기 2종을 더 실행하고, SHA256 비교에 2개 폴더를 더한다. 자세한 내용은 아래 "G1 경로"에 있다. 기본·`--with-cs`·`--with-fx` 경로는 바뀌지 않는다 (아래 "G1 경로"의 `--dry-run` 비교).

`--with-g2`는 `--with-gfs`와 같은 방식이다. 입력 확인 뒤, 전처리 전에 GFS를 받아 점검하고(`--with-gfs`와 함께 주면 한 번만 실행한다), 맨 뒤에 cs+F1+G2 `train_final`, `make_dg_submission`, 두 폴더 검증기 2종을 더 실행하고, SHA256 비교에 2개 폴더를 더한다. G1 폴더는 읽지 않으므로 `--with-gfs`는 없어도 된다. 자세한 내용은 아래 "G2 경로"에 있다. 기존 경로는 바뀌지 않는다 (아래 "G2 경로"의 `--dry-run` 비교).

`run_all.py`는 아래 순서를 차례로 실행한다. 단계가 실패하면 그 자리에서 멈추고, 마지막에 단계별 소요 시간과 SHA256 비교를 출력한다.
종료 코드는 0 = 모두 통과·해시 일치, 1 = 단계 실패, 3 = 해시 다름이다.
같은 이름의 제출 폴더가 이미 있으면 시작하지 않는다. 이미 만든 PC에서 다시 확인하려면 `--name <새 이름> --dg-name <새 이름>`을 쓴다.

### 단계별 (같은 내용)

```powershell
$py = ".venv\Scripts\python.exe"
& $py src\preprocess.py                                                  # 1) data/raw → data/processed
& $py src\train_final.py --name e4ens5_mirror `
    --cfg data\processed\best_stage1_cfg.json `
    --composition data\processed\composition_mirror.csv `
    --seeds 7,42,123,2024,31337                                          # 2) 전체 기간 재학습 → 평가 구간 예측
& $py src\make_dg_submission.py --src e4ens5_mirror --name e4ens5_mirror_dg   # 3) [DG] 후처리
foreach ($n in "e4ens5_mirror", "e4ens5_mirror_dg") {                   # 4) 검증기 2종 (둘 다 종료 코드 0)
    & $py src\check_submission.py outputs\submissions\$n
    & $py tools\official_validator.py --composition outputs\submissions\$n\composition.csv `
        --forecast outputs\submissions\$n\forecast.csv --data data\raw
}
```

cs 경로 (`--with-cs`와 같은 내용):

```powershell
& $py src\train_final.py --name e4cs5_mirror --cfg config\cs_cfg.json `
    --composition data\processed\composition_mirror.csv `
    --seeds 7,42,123,2024,31337                                          # 5) cs 전체 기간 재학습 → 평가 구간 예측
& $py src\make_dg_submission.py --src e4cs5_mirror --name e4cs5_mirror_dg     # 6) [DG] 후처리
# 7) e4cs5_mirror, e4cs5_mirror_dg 폴더에 4)와 같은 검증기 2종
```

F1 경로 (`--with-cs --with-fx`와 같은 내용):

```powershell
& $py src\train_final.py --name e4csfx5_mirror --cfg config\csfx_cfg.json `
    --composition data\processed\composition_mirror.csv `
    --seeds 7,42,123,2024,31337                                          # 8) cs+F1 전체 기간 재학습 → 평가 구간 예측
& $py src\make_dg_submission.py --src e4csfx5_mirror --name e4csfx5_mirror_dg # 9) [DG] 후처리
# 10) e4csfx5_mirror, e4csfx5_mirror_dg 폴더에 4)와 같은 검증기 2종
```

G1 경로 (`--with-cs --with-gfs`와 같은 내용):

```powershell
& $py src\fetch_gfs.py                                                   # 0a) GFS 받기, 이미 받은 실행은 건너뜀 (받을 것이 있을 때만 인터넷 필요, 1절)
& $py src\fetch_gfs.py --verify                                          # 0b) 저장본 점검, manifest.csv 작성
(Get-FileHash data\external\gfs\manifest.csv -Algorithm SHA256).Hash     # 0c) 55449808E53C1A519128B6B0F99D3A8BF1580E6A40A60E10F426EEF14B779673 이어야 한다
# 1)~7) 위 기본·cs 경로
& $py src\train_final.py --name e4csfxg5_mirror --cfg config\csfxg_cfg.json `
    --composition data\processed\composition_mirror.csv `
    --seeds 7,42,123,2024,31337                                          # 8) cs+F1+G1 전체 기간 재학습 → 평가 구간 예측
& $py src\make_dg_submission.py --src e4csfxg5_mirror --name e4csfxg5_mirror_dg   # 9) [DG] 후처리
# 10) e4csfxg5_mirror, e4csfxg5_mirror_dg 폴더에 4)와 같은 검증기 2종
```

- **순서:** 0a)~0c)는 입력 확인 뒤, 전처리 전에 실행한다. 받기 실패나 해시 불일치를 학습 전에 잡기 위해서다. 이때는 출력 폴더가 아직 없으므로, 끊기면 같은 명령으로 다시 시작해 이어받을 수 있다. 전원이 끊겨도 `fetch_gfs.py`가 멈춘다 (1절). `manifest.csv` 해시가 다르면 `run_all.py`는 학습하지 않고 종료 코드 1로 멈춘다.
- **단계 번호:** 학습 단계 번호는 앞 단계에 따라 달라진다. `--with-gfs`만 주면 5~7, `--with-cs`나 `--with-fx` 중 하나와 주면 8~10, 둘 다와 주면 11~13이다.
- **필요한 폴더:** `e4ens5_mirror`(`make_dg_submission.py` 끝의 `selftest.py`가 읽음)와 `e4cs5_mirror`·`e4cs5_mirror_dg`(새로 계산한 s·t̄가 [DG-final]과 같은지 확인)다. 세 폴더 모두 이름이 고정이다. 폴더가 없고 이번 실행에서 그 이름으로 만들지도 않으면 `run_all.py`가 GFS를 받기 전에 멈추므로, 새 PC에서는 `--with-cs`를 함께 주고 `--name`·`--cs-name`·`--cs-dg-name`은 기본값으로 둔다. F1 폴더는 읽지 않으므로 `--with-fx`는 없어도 된다.
- **이미 만든 PC에서 다시 확인:** `--name`, `--dg-name`, `--gfs-name`, `--gfs-dg-name`에 새 이름을 준다. 위 세 폴더가 이미 있으므로 `--with-cs`는 없어도 된다. GFS 저장본이 온전하면 받을 것이 없어 접속하지 않는다.
- `--verify`는 `manifest.csv`를 저장본에서 다시 쓴다. 저장본이 같으면 내용도 같다. `manifest.csv`에는 메시지별 주소·SHA256·Last-Modified·ETag가 들어가므로, 서버의 파일이나 그 게시 정보가 바뀌면 해시가 달라진다.
- 이 경로의 `train_final.py`도 F1 경로처럼 배터리면 멈추고, 가용성 검사 경고가 있어도 멈춘다. `fetch_gfs.py`도 같은 전원 규칙을 쓰고(1절) 절전 방지 호출은 Windows에서만 하므로, 코드상 Windows 밖에서도 `--with-gfs`의 0a)가 돈다 (실행해 확인하지는 않았다). 그래서 LF 해시 비교는 G1에서 실제로 쓰이지 않고, 표에 같은 형식으로 적어 두기만 했다.
- 위 명령은 생성 기록(`outputs/submission_log.csv`)의 cfg·구성·시드에 맞춰 적었다. **이 경로를 실행해 해시를 확인하지는 않았다.** 확인한 것은 `--dry-run`과 읽기 전용 시험이다 (아래).
- **확인 (2026-11-03):** `--with-gfs` 없는 인자 조합 11가지의 `--dry-run` 출력이 수정 전과 바이트 단위로 같았다. `compare()`로 현재 `outputs/submissions`의 8개 폴더 16개 파일을 대조해 모두 일치했다. 학습과 검증기 호출을 스텁으로 바꾼 시험에서 단계 순서, 폴더가 없을 때 중단, 해시가 다를 때 중단을 확인했다. 실제 학습, GFS 다시 받기, `--verify`는 실행하지 않았다.

G2 경로 (`--with-cs --with-g2`와 같은 내용):

```powershell
& $py src\fetch_gfs.py                                                   # 0a) GFS 받기, 이미 받은 실행은 건너뜀 (받을 것이 있을 때만 인터넷 필요, 1절)
& $py src\fetch_gfs.py --verify                                          # 0b) 저장본 점검, manifest.csv 작성
(Get-FileHash data\external\gfs\manifest.csv -Algorithm SHA256).Hash     # 0c) 55449808E53C1A519128B6B0F99D3A8BF1580E6A40A60E10F426EEF14B779673 이어야 한다
# 1)~7) 위 기본·cs 경로
& $py src\train_final.py --name e4csfxgr5_mirror --cfg config\csfxg2_cfg.json `
    --composition data\processed\composition_mirror.csv `
    --seeds 7,42,123,2024,31337                                          # 8) cs+F1+G2 전체 기간 재학습 → 평가 구간 예측
& $py src\make_dg_submission.py --src e4csfxgr5_mirror --name e4csfxgr5_mirror_dg   # 9) [DG] 후처리
# 10) e4csfxgr5_mirror, e4csfxgr5_mirror_dg 폴더에 4)와 같은 검증기 2종
```

- **순서:** 0a)~0c)는 G1 경로와 같고, 입력 확인 뒤 전처리 전에 실행한다. `--with-gfs`와 함께 주면 한 번만 실행한다. `manifest.csv` 해시가 다르면 `run_all.py`는 학습하지 않고 종료 코드 1로 멈춘다.
- **단계 번호:** G2 학습 단계 번호는 앞 단계에 따라 달라진다. `--with-g2`만 주면 5~7, `--with-cs`·`--with-fx`·`--with-gfs` 중 하나와 주면 8~10, 둘과 주면 11~13, 셋 모두와 주면 14~16이다.
- **필요한 폴더:** G1 경로와 같다. `e4ens5_mirror`(`make_dg_submission.py` 끝의 `selftest.py`가 읽음)와 `e4cs5_mirror`·`e4cs5_mirror_dg`(새로 계산한 s·t̄가 [DG-final]과 같은지 확인)이고 이름이 고정이다. 폴더가 없고 이번 실행에서 그 이름으로 만들지도 않으면 `run_all.py`가 GFS를 받기 전에 멈추므로, 새 PC에서는 `--with-cs`를 함께 주고 `--name`·`--cs-name`·`--cs-dg-name`은 기본값으로 둔다. G1·F1 폴더는 읽지 않아 `--with-gfs`·`--with-fx`는 없어도 된다.
- **이미 만든 PC에서 다시 확인:** `--name`, `--dg-name`, `--g2-name`, `--g2-dg-name`에 새 이름을 준다. 위 세 폴더가 이미 있으므로 `--with-cs`는 없어도 된다. GFS 저장본이 온전하면 받을 것이 없어 접속하지 않는다.
- **비교:** 끝에 5절 표의 G2 4행을 비교한다. Windows에서는 원본 해시가 같아야 통과하고 다르면 종료 코드 3이다. G1 폴더는 `--with-gfs`를 줄 때만 비교한다.
- **전원·Windows:** 이 경로의 `train_final.py`도 F1·G1 경로처럼 배터리로 확인되면 학습 전·학습 중 모두 멈추고(학습 중이면 종료 코드 3), 가용성 검사 경고가 있어도 멈춘다. 전원 상태를 알 수 없으면 경고만 출력하고 계속한다. `fetch_gfs.py`도 같은 전원 규칙을 쓰고(1절) 절전 방지 호출은 Windows에서만 하므로, 코드상 Windows 밖에서도 `--with-g2`의 0a)가 돈다 (실행해 확인하지는 않았다). 그래서 LF 해시 비교는 G2에서 실제로 쓰이지 않고, 표에 같은 형식으로 적어 두기만 했다.
- **확인 (2026-11-04):** `--with-g2` 없는 인자 조합 18가지(`--with-gfs` 7가지 포함)의 `--dry-run` 출력이 수정 전과 바이트 단위로 같았다. `--with-g2` 조합 9가지는 `--dry-run` 종료 코드 0이다. 학습·검증기·`fetch_gfs.py` 호출을 막은 시험에서 단계 순서와 번호, `--with-gfs`와 함께 줄 때 받기 한 번, 폴더가 없을 때 중단, `manifest.csv`·config 해시가 다를 때 중단, G2 해시가 다를 때 종료 코드 3을 확인했다(실패 0건). `compare()`로 현재 `outputs/submissions`의 10개 폴더 20개 파일을 대조해 모두 일치했다. 실제 학습, GFS 다시 받기, `--verify`는 실행하지 않았다. (→ 정정: 이 확인 뒤인 2026-11-04 재현 실행에서 모두 실행했다. 아래 "재현 실행 기록")
- **기대 해시의 기준:** G2 기대 해시(5절)는 2026-11-03 손 실행(`train_final.py`·`make_dg_submission.py` 직접 호출)으로 만든 파일 기준이며, `run_all.py --with-g2`로 다시 만든 적은 없다. (→ 2026-11-04 재현 완료: 커밋 `abfdc91`, 새 폴더 clone, GFS 새로 받기, 12개 파일 해시 일치, manifest SHA256 일치, 실측 약 2시간 1분. 이 문장은 재현 전 상태이고, 다시 만든 기록은 바로 아래 "재현 실행 기록")
- **소요 시간은 예상값(미측정):** `--with-g2`의 소요 시간(위 3절 명령 줄과 4절의 합계)은 예상값이며 `run_all`로 잰 값이 아니다. 4절의 G2 행(약 37분)은 손 실행 때의 파일 시각이다. (→ 2026-11-04 재현 완료: `run_all --with-cs --with-g2` 실측 약 2시간 1분(121분 12초), 4절 아래쪽 실측 행)
- **재현 실행 기록 (2026-11-04, `run_all.py --with-cs --with-g2`):**
  - **준비:** 로컬 저장소를 새 폴더로 `git clone`(커밋 `abfdc91`, 미커밋 항목 0개) → 기존 프로젝트의 `data/raw/`를 새 폴더에 복사(`run_all`이 배포 파일 10개와 `config/` 사본의 원본 SHA256 일치를 확인함. 배포 zip을 다시 푼 것은 아니다) → 새 `.venv`(Python **3.13.7**, `pip install -r requirements.txt`로 고정 버전 9개 그대로 설치: pandas 3.0.6, numpy 2.5.3, pyarrow 25.0.1, lightgbm 4.7.0, scipy 1.18.1, narwhals 2.26.0, python-dateutil 2.9.0.post0, six 1.17.0, tzdata 2026.5). GFS 저장본은 복사하지 않고 AWS에서 새로 받았다(저장 폴더가 비어 있는 상태에서 시작).
  - **이어받기 실측:** 1차 실행은 15:01에 받기를 시작해 15:09:58에 충전기를 뺀 것(배터리)이 감지되어, `fetch_gfs.py`가 받던 실행을 버리고 **종료 코드 3**으로 멈췄고 `run_all`은 종료 코드 1로 끝났다(8분 34초, 227회, 3.11 GB, 실패 0). 충전기를 다시 연결한 뒤 같은 명령(`run_all.py --with-cs --with-g2`)으로 재개했고, 15:22:47에 `fetch_gfs.py`가 "전체 1891회 중 **완료 227회, 남은 1,664회**"로 시작해 **남은 1,664회만** 받고 29분 22초에 종료 코드 0으로 끝났다. 받기 시간은 합쳐 37분 56초이고 1차 실행의 227회는 다시 받지 않았다.
  - **결과:** 재개한 실행은 **종료 코드 0**, 112분 38초이고 1차 실행 8분 34초를 더한 실측은 121분 12초(약 2시간 1분)다. 단계별 시간은 4절 아래쪽 실측 행에 적었다. `fetch_gfs --verify`·0c) `manifest.csv` SHA256 일치(`55449808E53C1A51…`, 새로 받은 파일의 manifest가 기존과 같다 = URL·Last-Modified·ETag·SHA256이 모두 같다). `selftest` 85/85 일치 3회, `check_submission`·`official_validator` 12회 모두 통과.
  - **해시 비교:** 6개 폴더(`e4ens5_mirror`, `e4ens5_mirror_dg`, `e4cs5_mirror`, `e4cs5_mirror_dg`, `e4csfxgr5_mirror`, `e4csfxgr5_mirror_dg`)의 `forecast.csv`·`composition.csv` 12개 파일이 5절 기대값과 모두 일치했다(Windows 원본 해시 기준, LF 해시도 같음). G2 쪽은 `e4csfxgr5_mirror` forecast `6D58DBAC…ACC0D`, `e4csfxgr5_mirror_dg` forecast `36810B43…D1C`, composition `CE8A2F44…C90EE`이다. 예측 합계 60,605.6 / 60,133.6 MWh(−0.779%)도 5절 합계와 같다. `forecast_kwh` 값의 최대 절대 차이는 따로 재지 않았다(바이트 단위로 같아 필요 없음).
  - **한계:** Windows 한 대에서 한 번 실행한 결과다. Windows 밖 실행과 배포 zip에서 새로 푼 `data/raw`로의 재현은 이번에 하지 않았다. 새 폴더의 `outputs/submission_log.csv`에는 `run_all`이 줄을 추가했지만 원래 저장소의 파일은 건드리지 않았다.
- **코드와 생성 기록:** 코드는 `9a128f1`이다. 2026-11-03 20:29~21:06 파일을 만들 때는 커밋 전이었다. 2026-11-04에 코드와 config의 수정 시각이 생성 시각보다 이르고 작업 트리가 커밋본과 같음을 확인했다. 시드와 cfg는 `outputs/submission_log.csv`의 생성 기록과 같다. 파일은 손으로 실행해 만들었고, **`run_all.py --with-g2`로 다시 만들어 해시를 확인하지는 않았다.** (→ 정정: 2026-11-04 `run_all --with-cs --with-g2`로 새 폴더(커밋 `abfdc91`)에서 다시 만들어 12개 파일 해시가 모두 일치했다. 위 "재현 실행 기록")
- **제출 전 점검은 재현과 별개다:** `check_fx_sub.py e4csfxgr5_mirror_dg --preset G2`가 [G2-SUB] 조건 7개를 본다. `e4csfxg5_mirror_dg` 폴더와 cv3 fold3 저장 예측(`cv3_gfs.py`, `cv3_g2.py`)을 읽으므로, 제출 파일만 다시 만들 때는 필요 없다.

(새 PC에서 단계별로 할 때는 1) 다음에 `config\best_stage1_cfg.json`, `config\composition_mirror.csv`를 `data\processed\`로 복사한다. `run_all.py`는 이 복사를 자동으로 한다.)

- `train_final.py`는 학습 전에 묶음 구성 검사, 평가 구간 가용성 검사(R5), 누출 검사(원천 시각·원천 종류)를 하고, 저장 전에 제출 검사를 한다. 하나라도 실패하면 제출 파일을 만들지 않는다.
- `train_final.py`와 `make_dg_submission.py`는 같은 이름의 출력이 있으면 덮어쓰지 않고 멈춘다.
- `make_dg_submission.py`는 끝에 `check_submission.py`와 `selftest.py`를 실행한다. selftest는 `outputs/submissions/e4ens5_mirror`를 읽으므로 2)를 먼저 해야 한다.
- `make_dg_submission.py`는 `--src` 폴더의 생성 기록(`outputs/submission_log.csv`에 `train_final.py`가 쓴 줄)의 cfg로 원본(E4, cs, cs+F1, cs+F1+G1 또는 cs+F1+G2)을 정하고, 기록이 없으면 만들지 않고 멈춘다. 그래서 `--src` 폴더는 `train_final.py`로 만들어야 한다.
- 이 경로에서는 기상 지점 간 거리를 계산하지 않는다 (`load_forecasts(..., nbr=False)` 기본값). 위경도는 태양 위치 계산과 피처(`lat`, `lon`)에만 쓴다.

### P3 경로 (`--with-p3`, 2026-11-06 새 폴더 재현 완료)

`e4csfxgrc5_mirror`는 G2 파일과 CatBoost 예측의 50:50 결합이고, `e4csfxgrc5_mirror_dg`는 그 뒤 [DG]를 적용한 파일이다. 규칙은 CLAUDE.md [P3]·[P3-SUB]다.

**계산 순서:**

1. **S:** `e4csfxgr5_mirror/forecast.csv`를 그대로 쓴다. SHA256 `6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D`이 다르면 만들지 않는다. G2 모델은 다시 학습하지 않는다.
2. **C:** CatBoost 시드 5개(7, 42, 123, 2024, 31337)를 전체 학습 구간으로 학습해 평가 구간을 예측하고, 발전소별 중앙값을 내어 구성 그대로 묶음 합을 낸다.
3. **B:** 0.5 × S + 0.5 × C. 비율은 고정이고 인자로 바꿀 수 없다.
4. **DG:** 예측 = max(0, B × (1 + s(t − t̄))). s·t̄는 [DG-final]의 값(s −0.510%/년, t̄ 4.392년, 2024-05-23)이다.

**학습 조건:** 입력 163열(`config/csfxg2_cfg.json`, G2와 같음), 목표 cs, 가중치 train SMP × k × 가동 설비용량 × d, 학습 행(ts ≤ 2025-06-01 00:00, exclude 아님, 태양고도 > 0, 2,186,599행)은 G2와 같다. `pipeline.train_predict`를 그대로 호출하고 그 안의 fit만 CatBoost로 바꾼다(`src/cv3_p3.py`의 `train_predict_cb`). 학습 구간 실적과 train SMP만 쓰고 평가 구간 실적·SMP는 읽지 않는다.

**CatBoost 설정:** CatBoost 1.2.10 설정: loss_function MAE, leaf_estimation_method Exact, grow_policy SymmetricTree(기본), depth 8, iterations 1200, learning_rate 0.06, bootstrap_type Bernoulli·subsample 0.8, rsm 0.8, nan_mode Min(기본, LightGBM과 결측 처리가 다름), thread_count 8, random_seed는 시드 값, allow_writing_files False, 나머지 기본값. 사전학습 가중치는 쓰지 않는다. `verbose=100`은 진행 출력 간격이고 값에 영향이 없다(selftest로 확인).

**패키지:** `requirements.txt`에 20개로 고정돼 있다. 그중 `catboost==1.2.10`과 의존 패키지 10개의 출처·버전·라이선스·휠 해시는 1절 둘째 표에 있다.

한 번에 (새 PC):

```powershell
.venv\Scripts\python.exe src\run_all.py --with-cs --with-g2 --with-p3
```

- `--with-p3`만의 단계는 11) `make_p3_submission.py --name e4csfxgrc5_mirror --repro`, 12) `make_dg_submission.py`, 13) 검증기 2종이다. 11)은 입력 `e4csfxgr5_mirror/forecast.csv` 해시가 다르면 학습 전에 멈춘다.
- `--repro`는 새 폴더에 없을 수 있는 것에 기대는 확인을 건너뛴다: 생성 기준(experiment_log), 규칙 문구·권역 표 커밋 대조(CLAUDE.md, git), selftest(DG 단계가 대신함), E4 재현(run_all 해시 비교가 대신함), cv3_p3 저장본 비교(입력 열 해시로 대체). 입력 해시, 권역 표 점검, 버전·CatBoost 설정, GFS manifest, 전원, 결측 위치, 누출 검사, 가용성 검사는 그대로 한다.
- `make_p3_submission.py --repro --check-only --name <새 이름>`은 학습 없이 사전 확인까지만 하고 파일을 만들지 않는다.

손으로 실행할 때 (기존 `.venv`에 패키지를 더하는 경우):

```powershell
& $py -m pip install catboost==1.2.10 matplotlib==3.11.2 plotly==7.1.0 pillow==13.0.0 fonttools==4.68.0 contourpy==1.4.0 pyparsing==3.3.3 packaging==26.3 kiwisolver==1.5.1 graphviz==0.21 cycler==0.12.1
# 1)~10) 위 G2 경로 (e4csfxgr5_mirror·e4csfxgr5_mirror_dg가 있어야 한다)
& $py src\make_p3_submission.py --no-other-training                     # 11) 사전 확인 → CatBoost 시드 5개 학습 → e4csfxgrc5_mirror
& $py src\make_dg_submission.py --src e4csfxgrc5_mirror --name e4csfxgrc5_mirror_dg   # 12) [DG] 후처리
& $py src\check_fx_sub.py e4csfxgrc5_mirror_dg --preset P3              # 13) [P3-SUB] 조건 검사
```

- **소요 시간 (2026-11-05 실측, 전원 연결):** 시드당 학습+예측 631~643초, 5개 합 53분 20초다(`outputs/p3_final_times.csv`). (→ 2026-11-06 새 폴더 `run_all` 재현에서는 시드당 학습+예측 632~710초, 5개 합 55분 58초, 11) 단계 전체 57분 31초)
- **[P3-SUB] 결과:** check_submission·official_validator 종료 코드 0, 연간 합계 60,094.2 MWh(`e4csfxgr5_mirror_dg` 대비 −0.065%), 묶음별 최댓값 시각 G1·G2 모두 ts 13시, ts 21~5시 합계 0, 차이 크기 (1) 1.524%, (2) 1.260%, (2)÷(1) = 0.827배.
- **판정:** 2026-11-05 판정 v2 리더보드 후보, A −1.985M, 생성 기준 A ≤ −1.2M 충족(`outputs/experiment_log.csv`의 `memo:CatBoost P3 판정`).
- **파일 해시:** `e4csfxgrc5_mirror/forecast.csv` `1C29DD94E19D5A382E26B4241854152EFA9F92B72A7E91586875D27CA0BEB554`, `e4csfxgrc5_mirror_dg/forecast.csv` `7D26B6B13153EAC7E97E7E7CF77E775E7B3764995AB3C45D94EB5F688770FB5F`. 나머지는 5절 표에 있다.
- **재현 한계:** 이 파일은 한 번 만들었고 다시 만들어 해시를 대조하지 않았다. 같은 설정 2회 학습의 일치는 fold3·S1·시드 2024에서만 확인했다(파일·값 SHA256 일치). `thread_count`를 바꾼 경우는 합성 데이터에서 4와 8의 값이 같았을 뿐이고, 다른 CPU에서는 확인하지 않았다. (→ 스레드 수 점검은 RUNBOOK [P3-THREAD]에 처리 방식을 고정했고 실행 전이다. 결과는 저장본과 달라도 설정·제출 파일을 바꾸지 않고 이 항목에 적는다) (→ 2026-11-06 점검 결과: fold2·S1·시드 2024를 실제 데이터로 `thread_count` 4로 학습한 예측이 8의 저장본과 바이트까지 같았다(1,256,595행, 다른 행 0개, 시드 하나 + mirror + DG 뒤 fold2 W 차이 0원, `outputs/p3_thread_check.json`). 같은 PC의 4·8 비교 1건이고, 다른 CPU·스레드 수(1, 16 등)는 확인하지 않았다) (→ 2026-11-06 새 폴더에서 시드 5개로 다시 만든 두 파일이 해시까지 같았다. 같은 PC·같은 CPU에서 한 번 다시 만든 결과다)
- **`run_all.py`·`requirements.txt`:** 넣지 않았다. 이 파일이 코드 제출 대상(리더보드 최고점)이 되면 둘 다 추가하고 처음부터 다시 실행해 해시를 대조해야 한다. catboost가 없는 환경에서도 selftest는 통과한다(실제 CatBoost 시험 3개만 건너뜀, 158/158). (→ 2026-11-06 둘 다 넣었다. `--with-p3` 없는 인자 조합 12가지의 `--dry-run` 출력은 수정 전과 바이트까지 같다. 학습 경로는 바꾸지 않았다. **처음부터 다시 실행해 해시를 대조하는 일은 아직 하지 않았다**) (→ 2026-11-06 새 폴더에서 처음부터 다시 실행해 16개 파일 해시가 모두 일치했다. 아래 "재현 실행 기록 (2026-11-06)")
- **새 폴더 재현 절차 (실행 전, 사용자가 충전기 연결과 3시간 이상 비는 시간을 알린 뒤 시작):** (→ 2026-11-06 사용자가 충전기 연결을 알린 뒤 이 절차대로 실행했다. 아래 기록)
  1. 커밋된 저장소를 새 폴더로 `git clone`한다(미커밋 항목 0개).
  2. 기존 프로젝트의 `data/raw/`를 새 폴더에 복사한다. 배포 파일 10개의 존재는 `run_all`이 확인한다.
  3. 새 `.venv`(Python 3.13.7)에 `pip install -r requirements.txt`를 하고, `pip list`가 고정 버전 20개와 같은지와 `pip check`를 확인한다. PyPI 접속이 있다.
  4. `data/external/gfs/`를 새 폴더에 복사한다. 2026-11-04 새로 받기 재현(`959d283`)에서 manifest가 일치했으므로 다시 받지 않는다. `fetch_gfs.py`는 받은 실행을 건너뛰고, `--verify`와 0c) `manifest.csv` SHA256 대조는 그대로 한다.
  5. `run_all.py --with-cs --with-g2 --with-p3`를 실행한다. 실행 중 다른 학습은 하지 않고 전원을 연결해 둔다.
  6. 합격 기준은 종료 코드 0과 8개 폴더 16개 파일의 해시 일치(P3 4개 포함)다. 다르면 멈추고 7절대로 값 차이를 재어 보고한다. 11)~13)에서만 실패하면 앞 폴더는 그대로 두고 그 명령을 직접 실행할 수 있다.
- **재현 실행 기록 (2026-11-06, `run_all.py --with-cs --with-g2 --with-p3`):**
  - **사전 점검:** 03:47 전원 연결(`Win32_Battery.BatteryStatus` 2), C: 여유 816.20 GB, 다른 학습 없음(세션 목록과 사용자 확인). 재현 전에 RUNBOOK [P3-THREAD] 점검을 먼저 했다(저장본과 바이트까지 같음, 위 "재현 한계").
  - **준비:** 로컬 저장소를 새 폴더(`OBIC_repro_20261106`)로 `git clone`(커밋 `0947d19`, 미커밋 항목 0개). 기존 프로젝트의 `data/raw/` 13개 파일(0.29 GB)을 복사하고 파일마다 SHA256 일치를 확인했다(배포 zip을 다시 푼 것은 아니다). `data/external/gfs/` 1,893개 파일(0.05 GB. 저장본은 사각형·권역 평균만 담아 받은 메시지 25.8 GB보다 작다)을 복사하고 크기 일치와 `manifest.csv` SHA256 `55449808…9673` 일치를 확인했다(`outputs/repro_20261106_copy.log`). 새 `.venv`(Python 3.13.7, pip 25.2)에는 `pip install -r requirements.txt`로 설치했다. 설치 전 `pip install --dry-run --report`의 설치 예정 목록이 고정 20개와 같았고(더 있음·빠짐·버전 다름 없음), 설치 뒤 `pip list`도 20개와 같았으며(pip 제외) `pip check` 이상 없음. 네트워크 접속은 PyPI(dry-run과 설치)뿐이고, 0a)는 받을 실행이 없었다.
  - **결과:** 03:58:12 시작, **종료 코드 0**, 단계 합계 149분 50초(약 2시간 30분). 0a) 받을 실행 없음(1,891/1,891), 0b) `--verify` 종료 코드 0, 0c) `manifest.csv` SHA256 일치. 단계별 시간은 4절 아래쪽 실측 행. selftest 163/163 일치 4회, `check_submission`·`official_validator` 16회 모두 종료 코드 0. 11)의 `--repro` 사전 확인(입력 G2 해시, 권역 표, 버전, CatBoost 설정, manifest, 전원, 결측 위치, 누출 검사, 가용성 검사 실패·경고 없음)을 모두 통과했고, 시드 5개 모두 시작과 끝에 전원 연결이었다.
  - **해시 비교:** 8개 폴더(`e4ens5_mirror`, `e4ens5_mirror_dg`, `e4cs5_mirror`, `e4cs5_mirror_dg`, `e4csfxgr5_mirror`, `e4csfxgr5_mirror_dg`, `e4csfxgrc5_mirror`, `e4csfxgrc5_mirror_dg`)의 `forecast.csv`·`composition.csv` 16개 파일이 5절 기대값과 모두 일치했다(Windows 원본 해시 기준, LF 해시도 같음). `run_all` 출력과 따로, 새 폴더와 원래 저장소의 16개 파일 SHA256 전체(64자)를 다시 계산해 모두 같음을 확인했다. P3는 `e4csfxgrc5_mirror` forecast `1C29DD94…B554`, `e4csfxgrc5_mirror_dg` forecast `7D26B6B1…FB5F`이다. 예측 합계 60,565.9 / 60,094.2 MWh도 [P3-SUB] 기록(60,094.2 MWh)과 같다. `forecast_kwh` 값의 최대 절대 차이는 따로 재지 않았다(바이트 단위로 같아 필요 없음). 전체 출력 `outputs/repro_20261106_run_all.log`, 진행 기록 `outputs/repro_20261106_progress.log`.
  - **한계:** Windows 한 대, 같은 CPU에서 한 번 실행한 결과다. GFS는 2026-11-04 새로 받기 재현에서 manifest가 일치했으므로 이번에는 복사했다. Windows 밖 실행, 다른 CPU, 배포 zip에서 새로 푼 `data/raw`로의 재현은 하지 않았다. 새 폴더의 `outputs/submission_log.csv`·`selftest_log.csv`·`p3_final_times.csv`에는 실행이 줄을 추가했지만 `run_all`은 원래 저장소의 파일을 건드리지 않았다(원래 저장소 `selftest_log.csv`의 2026-11-06 163줄은 재현 전에 selftest가 여는 파일을 확인하려고 원래 저장소에서 selftest를 한 번 돌린 기록이다). 새 폴더는 지우지 않고 두었다.

### P8 경로 (2026-11-06 손 실행으로 생성, 2026-11-07 `run_all --with-p8` 추가)

`e4csfxgrdc5_mirror`는 증류 학생과 CatBoost의 50:50 결합이고, `e4csfxgrdc5_mirror_dg`는 그 뒤 [DG]를 적용한 파일이다. 규칙은 CLAUDE.md [P8-SCREEN]·[P8]·[P8-SUB]·[P8-LB], 설계는 `docs/PLAN_p8_20261106.md`다. 판정은 2026-11-06 판정 v2 차이 없음(유지)이다(A −0.455M, 가드 위반 없음, `outputs/experiment_log.csv`의 `memo:증류 P8 판정`). [SUB-1106] 생성 조건(남은 제출 12회 → A ≤ −0.3M)을 충족해 사용자 승인 뒤 만들었고 **이 기록을 쓴 시점에 미제출**이다. `run_all.py` 반영은 리더보드 결과를 본 뒤 정한다. (→ 2026-11-06 23:15 리더보드 9회차 제출, S 6,460,152,986, 현재 최고점. 2026-11-07 `run_all.py --with-p8`를 추가했다. 아래 "한 번에 (새 PC)")

**계산 순서:**

1. **교사 OOF:** 학습 구간 전체(ts ≤ 2025-06-01 00:00)에서 교사를 블록 4개 OOF로 학습해 학습 행마다 ŷ_T(이용률, 0~1.2)를 만든다. 교사 시드 7.
2. **학생 S:** G2와 같은 train_final 경로(`config/csfxg2_cfg.json`, 같은 프레임·같은 cfg·같은 학습 행·`pipeline.train_predict`)로 시드 5개(7, 42, 123, 2024, 31337)를 학습한다. 학습 정답 y만 ŷ_T로 바꾸고, 그 뒤 cs 변환(r = clip(ŷ_T ÷ d, 0, 3), 가중치 × d)은 그대로다. 발전소별 중앙값을 내어 구성 그대로 묶음 합을 낸다.
3. **C:** CatBoost는 다시 학습하지 않는다. `e4csfxgrc5_mirror`를 만든 시드 5개 발전소별 중앙값(`data/processed/test_pred_sites_e4csfxgrc5_mirror.parquet`, SHA256 `FCA8AB9683AECFFFD0EC7612D5073F209AF64342DE17284B45E5B8AA0391C53F`)의 묶음 합이다. 쓰기 전에 두 가지를 확인한다. 시드 5개 저장본의 중앙값이 이 파일과 같아야 하고, 0.5 × `e4csfxgr5_mirror`(SHA256 `6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D`) + 0.5 × 이 몫을 저장 경로로 다시 만든 `forecast.csv`가 `e4csfxgrc5_mirror/forecast.csv` 해시 `1C29DD94E19D5A382E26B4241854152EFA9F92B72A7E91586875D27CA0BEB554`와 같아야 한다.
4. **B:** 0.5 × S + 0.5 × C (`cv3_p3.blend`, 비율 고정).
5. **DG:** 예측 = max(0, B × (1 + s(t − t̄))). s −0.510%/년(기울기 대상 208곳), t̄ 4.392년(2024-05-23)이고 [DG-final] 값과 같다(`make_dg_submission.py`가 기존 cs+DG 파일로 확인).

**교사 정의:** LightGBM, G2와 같은 설정(`pipeline.LGB_PARAMS`, 600그루, L1)·가중치(train SMP × k × 설비용량 × d)·cs 목표·mode both다. 피처는 G2 163열 + 실측 13열 = 176열이다. 실측 13열: obs_wa_cloud, obs_wa_temp, obs_wa_humidity, obs_wa_rain, obs_wa_wind_speed, obs_wb_cloud, obs_wb_temp, obs_wb_rel_hum, obs_wb_uv_idx, obs_wb_vis, obs_wb_wind_speed, obs_wb_dew_point, obs_wb_precip_1h.
- **실측 열:** 값은 대상 시각의 실측 하나다. 파생(`_m2`·`_lead1`·일 요약·지점 평균)은 만들지 않고, A가 비었을 때 B로 채우지도 않는다.
- **관측소 연결:** `data/raw/train/observed_wa.parquet`는 `sites.wa_station`, `observed_wb.parquet`는 `sites.wb_station`으로 붙인다.
- **원천 종류:** 실측은 원천 종류 `observed_weather`(금지 종류 그대로), 원천 시각 대상일 24:00(+1440분)으로 등록한다. 교사 cfg에만 둔 예외 플래그 `teacher_obs`({"cols": 실측 13열, "before": 2025-06-01 01:00})가 있을 때만 `pipeline.check_no_leak`이 그 열을 검사에서 뺀다. 나머지 163열은 평소대로 검사한다. `pipeline.train_predict`는 플래그가 있으면 학습·예측 프레임이 모두 before 이전 행인지 확인한다.

**실측 정리 규칙 (`cv3_p8.clean_obs`):**
1. (관측소, ts) 중복 키는 평균한다. A 6개, B 0개다.
2. 물리 범위 밖 값은 NaN으로 둔다: 운량 0~100, 습도 0~100, 기온 −50~50, 이슬점 −60~50, A 풍속 0~60 m/s, B 풍속 0~216 km/h, 자외선 지수 0~20, 시정 0~100 km, 강수량 0~200 mm. 해당 행은 A 풍속 14행, B 운량 433행, B 자외선 380행, B 풍속 206행이다.
3. B 실측 8열 전체를 대상 시각 2021-11-01 01:00 ~ 2021-12-01 00:00(양끝 포함)에서 NaN으로 둔다. 해당 행은 52,560행이다.

실측 파일은 pyarrow 행 필터(ts < before)로 읽는다. 평가 구간에는 실측 파일이 없다.

**블록·OOF 절차 (`cv3_p8.block_bounds`·`teacher_oof`):**
- **블록 나누기:** 대상일(ts − 1시간의 날짜) 순서로 연속한 블록 4개로 나눈다. 경계는 학습 행(exclude 아님) 수가 4등분되도록 날짜 단위로 정한다. 날짜별 행 수의 앞쪽 누적 합 ÷ 전체가 k/4 이상이 되는 첫 날짜가 블록 k+1의 첫날이고, 하루는 쪼개지 않는다.
- **이번 블록:** 경계는 2023-07-14, 2024-05-29, 2024-11-22이고, 블록 학습 행은 547,401 / 547,703 / 546,055 / 545,440이다.
- **OOF 학습:** 블록마다 블록 밖 학습 행(약 164만 행)으로 교사를 학습해 블록의 모든 행을 예측한다. 장애 표시 행도 예측은 한다. 모든 행은 정확히 한 번 예측된다.
- **OOF 값:** 교사 kWh 예측 ÷ 설비용량을 0~1.2로 자른 값이 ŷ_T다.
- **교사 OOF 파일:** `data/processed/p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet`(2,190,128행, SHA256 `90AA9C07C8B01807972BC56A47E46EC3389771CB0BBFBDE8A93A2E23EF34F283`). ŷ_T 배열 바이트 해시 `990b5f00c5a7fb44e09bd48ed982700a8b70b5d1d81fff6c6966d3b2bc3b67f4`는 같은 이름 .json에 있다.
- **교사 실측 열 gain 비중:** 블록별 19.1 / 21.6 / 17.2 / 22.6%.

**학생 추론 경로:** 학생 cfg는 G2 cfg 그대로다.
- **피처:** 163열 해시는 `cv3_p3.FEATS_SHA` `1223ec34…684b`이고, 교사 플래그는 없다.
- **실측 열 없음:** 학생 학습·추론 프레임에 실측 열이 없다(`cv3_p8.student_cfg`·`frames_clean`).
- **검사:** 누출 검사(기준 전일 17:00)와 평가 구간 가용성 검사를 학생 cfg로 했고, 실패 0·경고 0이다. 원천 종류는 observed_weather 0열, actual_energy 0열, smp 0열이다(`outputs/availability_report_e4csfxgrdc5_mirror.csv`).
- **정답 교체:** 학생 학습 2,186,599행의 정답을 ŷ_T로 바꿨다. ŷ_T − y(설비용량 대비 %)는 평균 +0.173, 절댓값 평균 5.805, p5 −13.26, p95 +14.96이다.

한 번에 (새 PC, 2026-11-07 추가):

```powershell
.venv\Scripts\python.exe src\run_all.py --with-cs --with-g2 --with-p3 --with-p8
```

- `--with-p8`만의 단계: 0)에서 `requirements.txt` 20개 = 설치 버전을 확인하고, `make_p8_submission`이 읽는 `e4csfxgr5_mirror`·`e4csfxgrc5_mirror`(와 CatBoost 시드 저장본)가 있거나 이번 실행에서 만들어지는지 학습 전에 확인한다. P3 폴더 이름이 기본값이 아니면 멈춘다.
- 단계: 14) `make_p8_submission.py --name e4csfxgrdc5_mirror --repro`(교사 OOF 4회 → 학생 시드 5개 → 결합), 15) `make_dg_submission.py`, 16) 검증기 2종. 14)는 입력 해시 2개나 CatBoost 몫 재현 해시가 다르면 학습 전에 멈춘다.
- `--repro`는 P3와 같은 원칙으로, 새 폴더에 없을 수 있는 것에 기대는 확인을 건너뛴다: 생성 조건(experiment_log), 규칙 문구·권역 표 커밋 대조(CLAUDE.md, git), selftest(DG 단계가 대신함), E4 재현(run_all 해시 비교가 대신함). 입력 해시·CatBoost 몫 재현, 권역 표 점검, 피처 해시, requirements, GFS manifest, 전원, 결측 위치, 학생 피처 = G2·실측 열 없음, 누출·가용성 검사, 실측 확인·교사 누출 검사·블록 확인은 그대로 한다.
- `make_p8_submission.py --repro --check-only --name <새 이름>`은 학습 없이 사전 확인까지만 하고 파일을 만들지 않는다(2026-11-07 원래 저장소에서 통과).

손으로 실행할 때:

```powershell
# 1)~11) 위 P3 경로까지 (e4csfxgr5_mirror·e4csfxgrc5_mirror와 CatBoost 시드 저장본 test_pred_cb_e4csfxgrc5_mirror_seed*.parquet가 있어야 한다)
& $py src\make_p8_submission.py --no-other-training                      # 사전 확인 → 교사 OOF 4회 → 학생 시드 5개 → e4csfxgrdc5_mirror
& $py src\make_dg_submission.py --src e4csfxgrdc5_mirror --name e4csfxgrdc5_mirror_dg   # [DG] 후처리
& $py src\check_fx_sub.py e4csfxgrdc5_mirror_dg --preset P8               # [P8-SUB] 조건 검사
```

- **사전 확인 (`make_p8_submission`):**
  - [P8-SUB] 생성 조건(`cv3_p8.gate_from_log`)
  - 입력 해시 2개와 CatBoost 몫 재현
  - 규칙·권역 표·버전·CatBoost 설정, GFS manifest, 전원
  - selftest 205/205
  - E4 시드 42 fold1 재현(차이 0원)
  - 결측 위치, 학생 피처 해시 = G2·실측 열 없음
  - 학생 누출·가용성 검사(실패·경고 없음)
  - 실측 확인·교사 누출 검사(플래그 있으면 통과, 빼면 실패)·블록 확인
- **소요 시간 (2026-11-06 실측, 전원 연결):** 교사 블록당 228~239초(4회 15분 41초), 학생 시드당 325~338초(5회 27분 22초)다(`outputs/p8_final_times.csv`). 사전 확인을 합친 전체는 22:15~23:02, 약 47분이다.
- **[P8-SUB] 결과:**
  - 입력 해시: G2 `6D58DBAC…CC0D`, CatBoost `1C29DD94…B554`가 일치하고, CatBoost 몫 재현 해시도 같다.
  - check_submission·official_validator 종료 코드 0.
  - 연간 합계 60,072.5 MWh: `e4csfxgrc5_mirror_dg` 60,094.2 MWh 대비 −0.036%, 기준 ±3%.
  - 묶음별 최댓값 시각: G1·G2 모두 ts 13시.
  - ts 21~5시 합계 0 kWh.
  - 차이 크기: (1) fold3 S1·S2 평균 1.563%, (2) 평가 구간 1.258%, (2)÷(1) = 0.805배, 기준 0.5~2배.
  - 학생 시드 5개 메타의 피처 해시 = G2이고, 가용성 통과, 같은 교사 OOF(시드 7)다.
- **예측 합계 (MWh, DG 전):**
  - 학생 60,562.2, CatBoost 60,526.2, 결합 60,544.2(G1 30,129.6 / G2 30,414.6).
  - DG 뒤 60,072.5(G1 29,894.8 / G2 30,177.7).
- **파일 해시 (원본, Windows):** `e4csfxgrdc5_mirror/forecast.csv` `760ED735F61E8E1FB8F0DD0EAF0B74667961A9D000196558AD879A272CFAF032`, `e4csfxgrdc5_mirror_dg/forecast.csv` `B41A651FB824833540E27D4D09E9E2ACCBE78DD9547E1C325BC0B71937FC6B72`, 두 `composition.csv` `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`(다른 제출 파일과 같음). 학생 발전소별 중앙값 `data/processed/test_pred_sites_e4csfxgrdc5_mirror.parquet` `40988747F67722F0D8492B2C4E6D0B5005F6F3DAF7FB9698B89B4997050FBF5D`. LF 해시는 5절 표에 있다.
- **재현 한계:** 이 파일은 한 번 만들었고 다시 만들어 해시를 대조하지 않았다. LightGBM `deterministic=True`, 같은 PC라 같은 값이 나와야 한다는 것은 추론이다. 교사 OOF는 G2와 같은 LightGBM 경로라 E4·G2 재현 확인과 같은 성질을 기대한다. `run_all.py`에는 없다(리더보드 결과를 본 뒤 정한다). 코드 제출 대상(리더보드 최고점)이 되면 `run_all.py`에 넣고 새 폴더에서 처음부터 다시 실행해 해시를 대조해야 한다. (→ 2026-11-07 9회차가 최고점이 되어 `run_all.py --with-p8`를 넣었다. 새 폴더 재현은 이 줄을 쓴 시점에 실행 전이다) (→ 2026-11-07 새 폴더 재현 완료, 아래 기록)
- **재현 실행 기록 (2026-11-07, `run_all.py --with-cs --with-g2 --with-p3 --with-p8`, 사용자 무인 실행 사전 승인):**
  - **사전 점검:** 02:59 전원 연결(`BatteryStatus.PowerOnline` True), C: 여유 813.3 GB, 다른 학습 없음(python 프로세스 0개, 세션 obic-44 idle). HEAD `5c47f85`, 미커밋 0개. 기존 재현 폴더(`OBIC_repro_20261104`·`20261106`)는 지우지 않았다.
  - **준비:**
    - 로컬 저장소를 새 폴더 `OBIC_repro_20261107`로 `git clone`했다(`5c47f85`, 미커밋 0개).
    - `data/raw` 13개(0.29 GB)를 복사하고 파일마다 SHA256 일치를 확인했다.
    - `data/external/gfs` 1,893개(0.05 GB)를 복사하고 크기 일치와 `manifest.csv` SHA256 `55449808…9673` 일치를 확인했다(`outputs/repro_20261107_copy.log`).
    - 새 `.venv`(Python 3.13.7, pip 25.2)에 `pip install -r requirements.txt`로 설치했다. 설치 전 `--dry-run --report`의 설치 예정 20개가 고정 20개와 같았고, 설치 뒤 `pip list` 20개 일치, `pip check` 이상 없음.
    - 네트워크 접속은 PyPI(dry-run과 설치)뿐이고, 0a)는 받을 실행이 없었다.
  - **결과:** 03:01:58 시작, 06:27:00 끝, **종료 코드 0**, 단계 합계 205분 01초.
    - 0a)~0c) 통과(manifest 일치). selftest 210/210 일치 5회. 원래 저장소의 212개 중 XGBoost 시험 2개는 xgboost가 `requirements.txt` 밖이라 새 `.venv`에서 빠진다. `check_submission`·`official_validator` 20회 모두 종료 코드 0.
    - 14) `--repro` 사전 확인을 모두 통과했다: 입력 해시 2개, CatBoost 몫 재현 해시, 권역 표, 피처 해시, requirements 20개, manifest, 전원, 결측 위치, 학생 피처 = G2·실측 열 없음, 누출·가용성 검사 실패·경고 없음, 실측·교사 누출 검사, 블록 경계 2023-07-14 / 2024-05-29 / 2024-11-22.
    - 교사 실측 열 gain 비중(19.1 / 21.6 / 17.2 / 22.6%)과 ŷ_T − y 통계(평균 +0.173%, 절댓값 평균 5.805%)가 2026-11-06 생성 때와 같았다.
  - **해시 비교:** 10개 폴더 20개 파일이 5절 기대값과 모두 일치했다(Windows 원본 해시 기준, LF 해시도 같음). `run_all` 출력과 따로, 새 폴더와 원래 저장소의 20개 파일 SHA256 전체(64자)를 다시 계산해 모두 같음을 확인했다. P8은 `e4csfxgrdc5_mirror` forecast `760ED735…F032`, `e4csfxgrdc5_mirror_dg` forecast `B41A651F…6B72`(리더보드 9회차 제출 파일)다. 전체 출력 `outputs/repro_20261107_run_all.log`, 진행 기록 `outputs/repro_20261107_progress.log`.
  - **단계별 시간:**
    - E4 train_final 27분 00초, cs train_final 28분 42초, G2 train_final 33분 05초, P3 make_p3_submission 57분 55초.
    - P8 make_p8_submission 48분 08초: 교사 4회 17분 44초, 학생 시드 5분 35초~6분 07초(합 28분 52초), 프레임·검사 약 1분 30초.
    - DG 단계는 각 1분 50초~2분 01초, 나머지 1분 미만.
  - **한계:** Windows 한 대, 같은 CPU에서 한 번 실행한 결과다. GFS는 복사했다. Windows 밖 실행, 다른 CPU, 배포 zip에서 새로 푼 `data/raw`로의 재현은 하지 않았다. 새 폴더는 지우지 않고 두었다.

### P13 경로 (2026-11-07 손 실행으로 생성, `run_all` 없음) (→ 2026-11-08 리더보드 10회차·최고점, `run_all --with-p13` 추가)

한 번에 (새 PC, 2026-11-08 추가):

```powershell
.venv\Scripts\python.exe src\run_all.py --with-cs --with-g2 --with-p3 --with-p8 --with-p13
```

- `--with-p13`만의 단계: 0)에서 `--with-p8`의 확인(requirements 20개 = 설치 버전 등)에 더해, `make_p13_submission`이 읽는 P8 교사 OOF·P8 학생 시드·P3 CatBoost 시드 저장본과 `e4csfxgrdc5_mirror_dg`가 있거나 이번 실행에서 만들어지는지 학습 전에 확인한다. P3·P8 폴더 이름이 기본값이 아니면 멈춘다. P13 폴더 이름은 고정이다.
- 단계: 17) `make_p13_submission.py --repro`(학생m 시드 5개 → CatBoostm 시드 5개 → 결합, 시드마다 절단 시점 대조), 18) `make_dg_submission.py`, 19) 검증기 2종.
- `--repro`는 P3·P8과 같은 원칙으로, 새 폴더에 없을 수 있는 것에 기대는 확인을 건너뛴다: 생성 조건(experiment_log), 규칙 문구(CLAUDE.md), selftest(DG 단계가 대신함), E4 재현(run_all 해시 비교가 대신함).
  - 교사 OOF는 같은 실행의 P8 단계가 다시 만든 파일이라, 파일 SHA256은 출력만 하고 ŷ_T 바이트 해시·메타·행으로 판단한다.
  - 구성 파일 해시, 절단 시점 대조, 권역 표·피처 해시·버전·CatBoost 설정·requirements, GFS manifest, 전원, 결측 위치, 누출·가용성 검사는 그대로 한다.
- `make_p13_submission.py --repro --check-only`는 학습 없이 사전 확인까지만 하고 파일을 만들지 않는다(2026-11-08 원래 저장소에서 통과).
- 예상 시간: P8까지 205분(2026-11-07 실측) + P13 단계 약 205분(학생m 5시드 93분 + CatBoostm 5시드 100분 + 사전 확인·DG·검증기 약 12분) = 약 6시간 50분.
- **재현 실행 기록 (2026-11-08):** 2026-11-08 00:42 사용자 결정으로 중단(재현은 대회 마감 뒤 최종 최고점으로 한 번만 한다). 커밋 `a643058`을 새 폴더 `OBIC_repro_20261108`로 clone했고 data/raw SHA256·GFS manifest·새 `.venv` 20개가 일치했다. 00:28:32에 `run_all.py --with-cs --with-g2 --with-p3 --with-p8 --with-p13`를 시작해 2) E4 `train_final`(시드 7·42 완료, 123 학습 중)에서 프로세스 트리를 종료했고, 종료 뒤 python 프로세스 0개를 확인했다(`RUN_ALL_EXIT=1`). 해시 대조는 없다. 폴더는 지우지 않았다. 기록 `outputs/repro_20261108_progress.log`·`_run_all.log`·`_copy.log`.

`e4csfxgrdcm5_mirror`는 학습량을 늘린 학생m과 CatBoostm의 50:50 결합이고, `e4csfxgrdcm5_mirror_dg`는 그 뒤 [DG]를 적용한 파일이다. 규칙은 CLAUDE.md [P13]·[P13-SUB]·[P13-LB], 설계는 `docs/PLAN_p13_20261107.md`다.
- **판정:** 2026-11-07 판정 v2 리더보드 후보다(A −0.625M, 가드 위반 없음, `outputs/experiment_log.csv`의 `memo:학습량 P13 판정`).
- **생성 근거:** [SUB-1106] 생성 조건(남은 제출 11회 → A ≤ −0.3M)을 충족해, 결과 전 사용자 사전 승인으로 만들었다. **이 기록을 쓴 시점에 미제출**이다.
- **`run_all.py`:** 리더보드 결과를 본 뒤 정한다.

**P8과 다른 것은 학습량 하나다:**
- **학생m:** P8 학생과 같은 LightGBM(`pipeline.LGB_PARAMS`)이고 1800라운드다(P8 600라운드, cfg `"n_rounds": 1800`).
- **CatBoostm:** P3 CatBoost와 같은 설정(`cv3_p3.CB_PARAMS`)이고 2400회다(P3 1200회).
- **그대로인 것:** 학습률·나무 설정·피처 163열(`cv3_p3.FEATS_SHA` `1223ec34…684b`)·cs 목표·가중치·학습 행·구성·시드 5개(7, 42, 123, 2024, 31337)·비율 50:50·DG.

**계산 순서:**

1. **학생m S:** P8 학생과 같은 train_final 경로(`config/csfxg2_cfg.json`, `train_frames(ts ≤ TRAIN_END)`, `test_frames`, `fx_cfg`, `pipeline.train_predict`)로 시드 5개를 1800라운드 학습한다.
   - 학습 정답은 P8 제출용 교사 OOF 저장본 `data/processed/p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet`(SHA256 `90AA9C07C8B01807972BC56A47E46EC3389771CB0BBFBDE8A93A2E23EF34F283`, ŷ_T 바이트 해시 `990b5f00c5a7fb44e09bd48ed982700a8b70b5d1d81fff6c6966d3b2bc3b67f4`, 교사 시드 7) 그대로다.
   - 교사는 다시 학습하지 않는다. 저장본은 3절 "P8 경로"의 교사 OOF와 같은 파일이다.
2. **CatBoostm C:** `make_p3_submission`과 같은 경로(`pipeline.train_predict` 안 fit만 CatBoost)로 시드 5개를 2400회 학습한다. 정답은 실적이다.
3. **B:** 각각 발전소별 중앙값 → 구성 그대로 묶음 합 → 0.5 × S + 0.5 × C (`cv3_p3.blend`).
4. **DG:** 예측 = max(0, B × (1 + s(t − t̄))). s −0.510%/년(기울기 대상 208곳), t̄ 4.392년(2024-05-23)이고 [DG-final] 값과 같다(`make_dg_submission.py` 재계산 차이 3.6e-12 kWh).

**절단 시점 대조 (`cv3_p13.train_two`):** 학습한 모델 하나로 끝 시점과 절단 시점을 함께 예측한다(LightGBM `num_iteration`, CatBoost `ntree_end`).
- 학생m 600라운드 예측은 P8 학생 시드 저장본(`data/processed/test_pred_ds_e4csfxgrdc5_mirror_seed<시드>.parquet`)과, CatBoostm 1200회 예측은 P3 CatBoost 시드 저장본(`test_pred_cb_e4csfxgrc5_mirror_seed<시드>.parquet`)과 최대 차이 1e-6 kWh 이내여야 한다.
- 이번 생성에서는 10개 모두 0 kWh였다. 학습량 말고는 P8·P3 제출 파일과 같은 경로·정답·설정이라는 확인이다.

**구성:** `e4csfxgrdc5_mirror_dg`의 `composition.csv`(SHA256 `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`, mirror) 그대로다.

손으로 실행할 때:

```powershell
# 3절 "P8 경로"까지 (교사 OOF 저장본, P8 학생 시드 저장본, P3 CatBoost 시드 저장본, e4csfxgrdc5_mirror_dg가 있어야 한다)
& $py src\make_p13_submission.py --no-other-training                      # 사전 확인 → 학생m 시드 5개 → CatBoostm 시드 5개 → e4csfxgrdcm5_mirror
& $py src\make_dg_submission.py --src e4csfxgrdcm5_mirror --name e4csfxgrdcm5_mirror_dg   # [DG] 후처리
& $py src\check_fx_sub.py e4csfxgrdcm5_mirror_dg --preset P13              # [P13-SUB] 조건 검사
```

- **사전 확인 (`make_p13_submission`):**
  - [P13-SUB] 생성 조건(`cv3_p13.gate_from_log`)
  - 입력 해시: 교사 OOF 파일, 구성 파일, 절단 대조 저장본 10개 존재
  - 규칙·권역 표·버전·CatBoost 설정, GFS manifest, 전원
  - selftest 232/232
  - E4 시드 42 fold1 재현(차이 0원)
  - 결측 위치, 피처 해시 = G2·실측 열 없음
  - 누출·가용성 검사(실패·경고 없음, `outputs/availability_report_e4csfxgrdcm5_mirror.csv`)
  - 교사 OOF 행 2,190,128 = 학습 프레임 행, ŷ_T 해시 일치
- **소요 시간 (2026-11-07 실측, 전원 연결):** 학생m 시드당 학습+예측 1,107~1,134초(5회 93분 27초), CatBoostm 시드당 1,125~1,264초(5회 100분 17초)다(`outputs/p13_final_times.csv`). 사전 확인을 합친 전체는 약 20:42~0:00, 약 3시간 18분이다.
- **예측 합계 (MWh):**
  - DG 전: 학생m 60,520.4, CatBoostm 60,508.1, 결합 60,514.3(G1 30,126.2 / G2 30,388.1).
  - DG 뒤 60,042.9(G1 29,891.5 / G2 30,151.5).
- **파일 해시 (원본, Windows):**
  - `e4csfxgrdcm5_mirror/forecast.csv` `277A03E716A3CC663C9E5736FE9FA23F991D3689256B73B6A97003AFC843801B`
  - `e4csfxgrdcm5_mirror_dg/forecast.csv` `24B90D986432B3538CFCB04598458E48ACA73C15E9D849FFBC710CB0D2AB1FA2`
  - 두 `composition.csv` `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`(다른 제출 파일과 같음)
  - 학생m·CatBoostm 발전소별 중앙값 `data/processed/test_pred_sites_e4csfxgrdcm5_mirror.parquet` `E430298622BFB5FA1E7DFEB29B517DE9A4DB9113D73EF807E3F51289D6CBE709`
  - LF 해시는 5절 표에 있다.
- **재현 한계:** 이 파일은 한 번 만들었고 다시 만들어 해시를 대조하지 않았다. 절단 시점 대조로 P8·P3 제출 경로와 같은 계산임은 확인했지만, 1800라운드·2400회 끝 시점 값 자체의 재현은 추론이다(LightGBM `deterministic=True`, CatBoost 스레드 8 고정, 같은 PC). `run_all.py`에 없다. 코드 제출 대상(리더보드 최고점)이 되면 `run_all.py`에 넣고 새 폴더에서 다시 실행해 해시를 대조해야 한다.

### P15 경로 (2026-11-08 손 실행으로 생성, `run_all` 없음)

`e4csfxgrdcmt5_mirror`는 P13의 학생m·CatBoostm에 입력 열 site_ratio 하나를 더한 학생t·CatBoostt의 50:50 결합이고, `e4csfxgrdcmt5_mirror_dg`는 그 뒤 [DG]를 적용한 파일이다. 규칙은 CLAUDE.md [P15]·[P15-SUB]·[P15-LB], 설계는 `docs/PLAN_p15_20261108.md`다.
- **판정:** 2026-11-08 판정 v2 리더보드 후보다(A −0.504M, 가드 위반 없음, `outputs/experiment_log.csv`의 `memo:발전소 통계 P15 판정`).
- **생성 근거:** [SUB-1106] 생성 조건(남은 제출 10회 → A ≤ −0.3M)을 충족해, 결과 전 사용자 사전 승인으로 만들었다. **이 기록을 쓴 시점에 미제출**이다. (→ 2026-11-08 19:16 리더보드 11회차 제출, S 6,459,154,545, 10회차보다 −1,877,378 → [P15-LB] 악화)
- **`run_all.py`:** 없다. 리더보드 최고점이 되면 `run_all.py`에 넣고 새 폴더 재현이 필요하다(사용자 결정 2026-11-08: 재현은 대회 마감 뒤 최종 최고점으로 한 번만). (→ 11회차가 최고점이 아니어서 `--with-p15`는 추가하지 않는다, 2026-11-08 사용자 결정)
- 새 외부 소스·패키지·다운로드는 없다.

**P13과 다른 것은 입력 열 하나다:**
- **site_ratio (`src/site_ratio.py`):** 칸 = (site_id, ts의 시, 대상일(ts − 1시간의 날짜)의 월). 칸값 = [그 발전소·그 칸 통계 행의 Σ 이용률 ÷ Σ cs 분모] ÷ [같은 (시, 월)의 모든 발전소 통계 행의 Σ 이용률 ÷ Σ cs 분모].
  - 이용률 = `pipeline.train_frames`의 y(실적 ÷ 설비용량, 0~1.2, 학생 정답을 교사 OOF로 바꾸기 전의 실적), cs 분모 = `pipeline.cs_denom`(max(ghi_cs ÷ 1000, 0.05)).
  - 통계 행 = 학습 프레임(태양고도 > 0) 중 exclude 아닌 행. 그 발전소·그 칸의 통계 행이 10개 미만이거나 결측 칸(통계 행 없음, 전체 비율 0)이면 1.0, 나머지는 0~3으로 자른다.
  - **학습 행:** TRAIN_END 이전 학습 구간 전체를 P8 교사와 같은 블록 4개로 나누고(블록 경계 = 제출용 교사 OOF 메타의 bounds `2023-07-14`, `2024-05-29`, `2024-11-22`), 블록 b의 행에는 블록 밖 통계 행으로 계산한 값을 붙인다(분자·분모·전체 비율 모두).
  - **평가 행:** 학습 구간 통계 행 전체로 계산한 값.
  - 원천 시각 `leakcheck.PAST`(학습 구간 확정값), 원천 종류 train_stat. 평가 구간 site_ratio 결측 0건.
- **학생t:** P13 학생m과 같은 LightGBM(`pipeline.LGB_PARAMS`), 1800라운드, 피처 164열(G2 163열 + site_ratio, 이름·순서 해시 `b657efa22d56c0cea1478bda4c589c818b4987390803078da1cce6d424e4a54f`).
- **CatBoostt:** P13 CatBoostm과 같은 설정(`cv3_p3.CB_PARAMS`, 2400회), 피처 164열.
- **그대로인 것:** 학습률·나무 설정·cs 목표·가중치·학습 행·구성·시드 5개(7, 42, 123, 2024, 31337)·비율 50:50·DG.

**계산 순서:**

1. **site_ratio:** 위 정의로 학습 프레임(학습 행)과 평가 프레임(평가 행)에 붙인다. 학생 정답을 바꾸기 전에 계산한다.
   - 이번 생성의 값 해시(float32 바이트): 학습 `fd8e0ba0b01f6edab7509cb966d3a01d16e1cef4ce4b055cabc14e3e69192f30`, 평가 `dbd5634fb897b6bae9f3e4f7fa85554fa5a6e4b2e3df83511aca5b976dc70912`. 검증 실행(`cv3_p15` 사전 확인)에서 같은 정의로 계산한 값과 같다.
2. **학생t S:** P13 학생m과 같은 train_final 경로(`config/csfxg2_cfg.json`, `train_frames(ts ≤ TRAIN_END)`, `test_frames`, `fx_cfg`, `pipeline.train_predict`)에 site_ratio를 더해 시드 5개를 1800라운드 학습한다.
   - 학습 정답은 P8 제출용 교사 OOF 저장본 `data/processed/p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet`(SHA256 `90AA9C07C8B01807972BC56A47E46EC3389771CB0BBFBDE8A93A2E23EF34F283`, ŷ_T 바이트 해시 `990b5f00c5a7fb44e09bd48ed982700a8b70b5d1d81fff6c6966d3b2bc3b67f4`, 교사 시드 7) 그대로다. 교사는 다시 학습하지 않는다(교사 입력은 G2 163열 + 실측이고 site_ratio는 없다).
3. **CatBoostt C:** P13 CatBoostm과 같은 경로(`pipeline.train_predict` 안 fit만 CatBoost)에 site_ratio를 더해 시드 5개를 2400회 학습한다. 정답은 실적이다.
4. **B:** 각각 발전소별 중앙값 → 구성 그대로 묶음 합 → 0.5 × S + 0.5 × C (`cv3_p3.blend`).
5. **DG:** 예측 = max(0, B × (1 + s(t − t̄))), [DG-final] s·t̄ 그대로(s −0.510%/년(기울기 대상 208곳), t̄ 4.392년(2024-05-23), P13과 같은 값).

**학습마다 확인 (`cv3_p15.train_one`):** 학습 행렬 끝 열 = site_ratio, 학생t Booster 설정 = LGB_PARAMS(seed만 다름)·나무 1800개, CatBoostt 실제 설정 = P3 설정(iterations 2400·random_seed만 다름). 시드 메타에 164열 피처 해시를 기록한다(10개 모두 규칙 값). 결정성은 실험(`cv3_p15`)의 fold2·S1 시드 2024 2회 학습으로 확인했다(두 모델 값·파일 해시 같음).

**구성:** `e4csfxgrdc5_mirror_dg`의 `composition.csv`(SHA256 `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`, mirror) 그대로다.

손으로 실행할 때:

```powershell
# 3절 "P8 경로"까지 (교사 OOF 저장본, e4csfxgrdc5_mirror_dg가 있어야 한다)
& $py src\make_p15_submission.py --no-other-training                      # 사전 확인 → site_ratio → 학생t 시드 5개 → CatBoostt 시드 5개 → e4csfxgrdcmt5_mirror
& $py src\make_dg_submission.py --src e4csfxgrdcmt5_mirror --name e4csfxgrdcmt5_mirror_dg   # [DG] 후처리
& $py src\check_fx_sub.py e4csfxgrdcmt5_mirror_dg --preset P15              # [P15-SUB] 조건 검사
```

- **사전 확인 (`make_p15_submission`):**
  - [P15-SUB] 생성 조건(`cv3_p15.gate_from_log`)
  - 입력 해시: 교사 OOF 파일, 구성 파일
  - 규칙·권역 표·버전·CatBoost 설정, GFS manifest, 전원
  - selftest 245/245
  - E4 시드 42 fold1 재현(차이 0원)
  - 결측 위치, G2 163열 해시·실측 열 없음
  - 교사 OOF 행 2,190,128 = 학습 프레임 행, ŷ_T 해시 일치
  - site_ratio 블록 경계 = 교사 메타 bounds, 164열 해시, 누출 검사(actual_energy로 등록한 시험 cfg는 실패), 가용성 검사(실패·경고 없음, site_ratio 결측 0, `outputs/availability_report_e4csfxgrdcmt5_mirror.csv`)
- **소요 시간 (2026-11-08 실측, 전원 연결):** 학생t 시드당 학습+예측 1,103~1,120초(5회 92분 32초), CatBoostt 시드당 1,036~1,057초(5회 87분 10초)다(`outputs/p15_final_times.csv`). 사전 확인을 합친 전체는 16:02:49~19:06:21, 약 3시간 04분이다.
- **예측 합계 (MWh):** 
  - DG 전: 학생t 60,496.0, CatBoostt 60,665.8, 결합 60,580.9(G1 30,147.5 / G2 30,433.4).
  - DG 뒤 60,108.8(G1 29,912.5 / G2 30,196.3). 10회차 `e4csfxgrdcm5_mirror_dg`(60,042.9) 대비 +0.110%.
- **파일 해시 (원본, Windows):**
  - `e4csfxgrdcmt5_mirror/forecast.csv` `E759B729F0335EC399756C76C6A40524A8A244342E1EE57B6540E53A9CAE19DE`
  - `e4csfxgrdcmt5_mirror_dg/forecast.csv` `2BB38A57842C09291002FB8578F3D7F8FF45406C2B6FFC0F9DF02C94ECC6EC77`
  - 두 `composition.csv` `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`(다른 제출 파일과 같음)
  - 학생t·CatBoostt 발전소별 중앙값 `data/processed/test_pred_sites_e4csfxgrdcmt5_mirror.parquet` `B0D5D91D8D6F5D1C16BF3A8D06F47A252006FBAE8295973CB148F6BD2DF7AA31`
- **재현 한계:** 이 파일은 한 번 만들었고 다시 만들어 해시를 대조하지 않았다. `run_all.py`에 없다. 코드 제출 대상(리더보드 최고점)이 되면 `run_all.py`에 넣고 새 폴더에서 다시 실행해 해시를 대조해야 한다.

### P21 경로 (2026-11-11 손 실행으로 생성, `run_all` 없음)

`e4csfxgrdcmw5_mirror`는 10회차 `e4csfxgrdcm5_mirror`(P13)의 발전소별 예측에서 지금 0으로 예측하는 황혼 행만 학습 구간 고정 통계로 바꾼 DG 전 파일이다. `e4csfxgrdcmw5_mirror_dg`는 그 뒤 [DG]를 적용한 파일이다. 모델 학습은 없다. 규칙은 CLAUDE.md [P21]·[P21-SUB]·[P21-LB](2026-11-11 02:43 고정, 커밋 402795d), 설계는 `docs/PLAN_p21_20261111.md`, 근거는 진단 Q1(`docs/DIAG_E_20261109.md` 13장)이다.
- **판정:** 2026-11-11 판정 v2 리더보드 후보다(A −0.275M, 가드 위반 없음, 아침 포함, `outputs/experiment_log.csv`의 `memo:황혼 행 P21 판정`).
- **생성 근거:** [P21-SUB] 생성 조건(이 실험 전용: 리더보드 후보 + 가드 위반 없음 + 두 fold ΔW < 0)을 충족해, 결과 전 사용자 사전 승인으로 만들었다. **이 기록을 쓴 시점에 미제출**이다. (→ 2026-11-11 03:30 리더보드 12회차 제출, S 6,461,437,667, 10회차보다 +405,744 → [P21-LB] 차이 없음, 리더보드 최고점이 됨)
- **`run_all.py`:** 없다. 리더보드 최고점이 되면 `run_all.py`에 넣고 새 폴더 재현이 필요하다(재현은 대회 마감 뒤 최종 최고점으로 한 번만, 2026-11-08 사용자 결정). (→ 2026-11-11 12회차로 최고점이 됨. `run_all.py --with-p21` 추가는 사용자 결정)
- 새 외부 소스·패키지·다운로드는 없다. 평가 구간 실적·SMP는 읽지 않는다.

**정의 (`src/cv3_p21.py`):**
- **고도:** 고도(ts) = `features.solar(ts)`의 태양 고도(구간 중앙 ts − 30분), 고도(ts − 1시간) = `features.solar(ts − 1시간)`.
- **저녁 대상:** 고도(ts) ≤ 0, 고도(ts − 1시간) > 0, 지금 발전소 예측 = 0. 칸 = (ts 달력 월, floor(고도(ts − 1시간) ÷ 5°)).
- **아침 대상:** −5° < 고도(ts) ≤ 0, 고도(ts − 1시간) < 고도(ts), 지금 발전소 예측 = 0. 칸 = (ts 달력 월, floor(고도(ts) ÷ 1°)). [P21] 판정의 아침 포함 결정(fold2·fold3 모두 W 감소)에 따라 포함한다.
- **통계 값:** 칸별 이용률 clip(실적 ÷ 설비용량, 0, 1.2)의 가중 중앙값(가중치 train SMP(ts) × k(ts) × 설비용량, 유한하고 0보다 큰 행만; 값 순 누적 가중치가 처음으로 절반 이상이 되는 값).
- **통계 행:** 원본 생성량 `data/raw/train/generation.parquet`(SHA256 `A2C334A5D2DD0983BE78C7AC138E25A013CF70FD9D027515953129EA79964E95`)에서 ts ≤ TRAIN_END(2025-06-01 00:00)인 같은 고도 조건 행이다. exclude 처리는 하지 않는다.
  - 저녁 183,137행·31칸, 아침 80,334행·43칸이다.
  - 표는 `outputs/p21_stats_final.csv`(SHA256 `A74900C52D67FB1DD5201E9BF2F2B1D8E5AEE09A5629A9DAE3BFC8429662F5FC`, 칸·행 수·가중치 합·값, 집계만)다.
- **새 값:** 대상 행 = 칸 통계 × 설비용량, 통계가 없으면 0 유지(이번 평가 구간에서는 통계 없는 대상 행 0개).

**계산 순서 (`src/make_p21_submission.py`):**

1. **입력:** 10회차 발전소별 예측 `data/processed/test_pred_sites_e4csfxgrdcm5_mirror.parquet`(SHA256 `E430298622BFB5FA1E7DFEB29B517DE9A4DB9113D73EF807E3F51289D6CBE709`, 학생m kwh_st·CatBoostm kwh_cb 시드 5개 중앙값)를 쓴다. 발전소 결합 = 0.5 × kwh_st + 0.5 × kwh_cb(`cv3_p3.blend`)다.
2. **10회차 DG 전 묶음 재현:** `make_p3_submission.group_forecast`·`blend_forecast`로 다시 만들어 `e4csfxgrdcm5_mirror/forecast.csv`(SHA256 `277A03E716A3CC663C9E5736FE9FA23F991D3689256B73B6A97003AFC843801B`)와 바이트까지 같은지 확인한다.
3. **대상 행 채우기:**
   - 저녁 92,345행, 아침 39,834행, 합계 132,179행이 대상이다. 조건 중 예측이 0이 아닌 행은 0개다.
   - 대상 행에서는 학생m·CatBoostm이 둘 다 0이다.
   - 새 값 합은 저녁 29,385.8 kWh, 아침 19,819.9 kWh, 합계 49,205.7 kWh다.
4. **DG 전 묶음:** 10회차 DG 전 묶음 + 그 묶음·시각에서 바꾼 행 값의 합(바뀐 묶음·시각 1,340개, 나머지는 10회차와 같은 값)이다.
   - 발전소 값을 바꾼 뒤 다시 묶음 합을 낸 값과의 최대 차는 3.6e-12 kWh다.
   - 구성은 `e4csfxgrdcm5_mirror`의 `composition.csv`(SHA256 `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`, mirror) 그대로다.
5. **DG:** `make_dg_submission`으로 max(0, B′ × (1 + s(t − t̄)))를 적용한다. [DG-final] s·t̄는 그대로다(s −0.510%/년(기울기 대상 208곳), t̄ 4.392년(2024-05-23), P13과 같은 값).

손으로 실행할 때:

```powershell
# 3절 "P13 경로"까지 (10회차 e4csfxgrdcm5_mirror·_dg와 test_pred_sites_e4csfxgrdcm5_mirror.parquet가 있어야 한다)
& $py src\cv3_p21.py --run --log                                              # 판정 (memo:황혼 행 P21 판정, 아침 포함 여부·생성 조건)
& $py src\make_p21_submission.py                                              # 10회차 발전소별 예측 + 황혼 행 채우기 → e4csfxgrdcmw5_mirror
& $py src\make_dg_submission.py --src e4csfxgrdcmw5_mirror --name e4csfxgrdcmw5_mirror_dg   # [DG] 후처리
& $py src\make_p21_submission.py --check e4csfxgrdcmw5_mirror_dg             # [P21-SUB] 1)~9) 조건 검사
```

- **사전 확인 (`make_p21_submission`):** [P21-SUB] 생성 조건 기록(memo), CLAUDE.md [P21] 문구 = 코드, 원본 생성량·10회차 발전소별 예측·DG 전 forecast·구성 해시, 10회차 DG 전 묶음 바이트 재현.
- **소요 시간:** 따로 재지 않았다(모델 학습 없음). DG 후처리는 selftest(273/273)를 함께 돌린다.
- **예측 합계 (MWh):**
  - DG 전 60,563.5(G1 30,150.7 / G2 30,412.8).
  - DG 뒤 60,091.7(G1 29,915.8 / G2 30,175.9). 10회차 `e4csfxgrdcm5_mirror_dg`(60,042.9) 대비 +0.081%.
- **파일 해시 (원본, Windows):**
  - `e4csfxgrdcmw5_mirror/forecast.csv` `6D4A2E04812309E2CC24695E3A9D63D5DD1BFE4D12D9107C4371A7725082AC8F`
  - `e4csfxgrdcmw5_mirror_dg/forecast.csv` `A578EB21FFFB6DAD3C17F7EED5F693980B9765BDD222FFF8308C9B203A7188B2`
  - 두 `composition.csv` `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`(다른 제출 파일과 같음)
  - 발전소별 예측 `data/processed/test_pred_sites_e4csfxgrdcmw5_mirror.parquet`(kwh_st·kwh_cb·kwh_p21·changed) `D6C94DC832E0636F59D8A5A218B2DAAC07E485780159DCC2DD9DF0D7968E4B32`
  - 메타 `outputs/p21_final_meta.json`(대상·바꾼 행 수, 통계 칸 수, 해시) `CB2F0C88D691FA82CD9818572F12D51F058D66B94BCAB1EBB20E6807A390B965`
- **재현 한계:** 이 파일은 한 번 만들었고 다시 만들어 해시를 대조하지 않았다. `run_all.py`에 없다. 코드 제출 대상(리더보드 최고점)이 되면 `run_all.py`에 넣고 새 폴더에서 다시 실행해 해시를 대조해야 한다.

### P22 경로 (2026-11-13 손 실행으로 생성, `run_all` 없음, 2026-11-23 새 폴더 재현 완료)

`e4csfxgrdcmew5_mirror`는 P13(학생m·CatBoostm)에 CAMS 전 지구 예보 열 2개(`cams_kt`·`cams_tcc`, 165열)를 더해 다시 학습한 모델에 [P21] 황혼 행 채우기를 같은 규칙으로 적용한 DG 전 파일이다. `e4csfxgrdcmew5_mirror_dg`는 그 뒤 [DG]를 적용한 파일이다.
- **판정:** 2026-11-13 판정 v2 리더보드 후보다(A −1.265M, 4칸 모두 W 감소, 가드 위반 없음, `outputs/experiment_log.csv`의 `memo:P13 CAMS P22 판정`, 로그 `cv3p22:P22:<세트>:<fold>`).
- **생성 근거:** [P22-SUB]·[SUB-1106] 생성 조건(가드 위반 없음 + A ≤ −0.3M, 남은 제출 8회)을 충족해, 결과 전 사용자 사전 승인으로 만들었다. **이 기록을 쓴 시점에 미제출**이다. 제출 여부는 사용자가 정한다.
- **`run_all.py`:** 없다. 리더보드 최고점이 되면 마감 뒤 최종 최고점 재현 때 `run_all.py`에 넣는다(2026-11-08·11-11 사용자 결정).

**외부 데이터: CAMS 전 지구 예보 (ADS)**

- **출처:** Copernicus Atmosphere Monitoring Service (CAMS), Atmosphere Data Store (ADS) 데이터셋 "CAMS global atmospheric composition forecasts" (`cams-global-atmospheric-composition-forecasts`), DOI 10.24381/04a0b097.
- **라이선스:** CC-BY-4.0. 저작자 표시 문구: "Generated using Copernicus Atmosphere Monitoring Service information 2026". 발표 자료에도 같은 출처를 적는다.
- **받는 방법:** ADS 무료 계정 등록 뒤 데이터셋 라이선스(CC-BY)에 동의하고, API 키를 `~/.cdsapirc`에 둔다(키는 저장소에 넣지 않는다). 등록제 자료가 공개 자료인지는 [규정 확인 필요](CLAUDE.md [P22] 허용 근거).
- **요청 내용 (`src/cams_grib.request_for`):** `variable` = surface_solar_radiation_downwards(ssrd, 169)·surface_solar_radiation_downward_clear_sky(ssrdc, 228129)·total_cloud_cover(tcc, 164), `date` = 실행 날짜 범위, `time` = `12:00`, `leadtime_hour` = 32~47, `type` = forecast, `data_format` = grib, `area` = [39, 125, 33, 130](북·서·남·동). 실행은 2021-01-17~2026-05-29 12 UTC, 1,959회다(대상일 D의 D−2 12 UTC 실행만).
- **받기 절차 (`src/fetch_cams.py`):**
  ```powershell
  & $py -I src\fetch_cams.py --all       # 순차 요청(ADS는 사용자당 동시 대기 1건), 이어진 달을 6달까지 묶음(비용 ≤ 10,000), 받은 파일을 실행 날짜의 달로 나눠 raw/YYYYMM.grib·manifest.csv 작성
  & $py -I src\fetch_cams.py --verify    # 받기 점검 (접속 없음): 메시지 94,032개, 실행 1,959회, 사각형 195점, 값 범위, 누적 차분
  ```
  2026-11-11 17:05~11-13 01:43 KST에 받았다. 요청 41건(처음 35달은 달마다 1건, 남은 30달은 ADS 대기열 지연 때문에 6달 묶음 5건 + 202312 1건), 원본 46,827,936 B. 자료 내용은 묶음과 달 요청이 같다. 받은 원본은 `data/external/cams/` 아래에 두고 커밋하지 않는다.
- **manifest:** `data/external/cams/manifest.csv` SHA256 `1A0C95C05C26284E13FF15EF4D4C6B10705D80DD92179E001DBCF39A737A314F`(달 65행, 달별 파일 SHA256·요청 해시·작업 ID·시각), 묶음 원본 `chunks.csv` SHA256 `B79169CDAF89EDFA0AFF8E0BACB69517046AABD5EC8FFD6B0E39C01A840D52BF`. 코드 상수 `cams_features.CAMS_MANIFEST_SHA256`과 같아야 학습한다.
- **공개 시각:** 문서 원문 "12 UTC forecast data availability guaranteed by 22:00 UTC" → D−2 22:00 UTC = D−1 07:00 KST(원천 시각 −1020분, 예측 시점 D−1 17:00보다 10시간 앞). 실행별 실제 게시 시각 기록은 없다 [미확인].
- **받기 단계 패키지 (requirements.txt 밖, 학습·추론 경로는 쓰지 않음):** cdsapi 0.7.7과 의존 패키지. 휠 해시는 PyPI JSON API의 공개 digest(2026-11-13 조회, 설치 버전과 같음, 설치 휠 태그와 같은 파일)다.

| 패키지 | 버전 | 라이선스 | 휠 | SHA256 |
|---|---|---|---|---|
| cdsapi | 0.7.7 | Apache-2.0 | `cdsapi-0.7.7-py2.py3-none-any.whl` | `384c1658572d6dc53f4111f6dd46fcdfe6fea54a688af9756d71f6fe9118b66d` |
| ecmwf-datastores-client | 0.6.0 | Apache-2.0 | `ecmwf_datastores_client-0.6.0-py3-none-any.whl` | `64756b13693494f0f365ac86fa4575feed09f9cd1d78ebaf278d08a0efdbcb2f` |
| multiurl | 0.3.10 | Apache-2.0 | `multiurl-0.3.10-py3-none-any.whl` | `752f8eaeeead66443ff114069b06de2b659ac1533734c1b7f229fd3923e16c8c` |
| requests | 2.34.2 | Apache-2.0 | `requests-2.34.2-py3-none-any.whl` | `2a0d60c172f83ac6ab31e4554906c0f3b3588d37b5cb939b1c061f4907e278e0` |
| urllib3 | 2.8.0 | MIT | `urllib3-2.8.0-py3-none-any.whl` | `0cf3cae568d36aa9576b28dfb35f11328f1cb974ca7647d9475ebb86c75ac6e3` |
| charset-normalizer | 3.5.2 | MIT | `charset_normalizer-3.5.2-cp313-cp313-win_amd64.whl` | `78456a747de8dc58360ffa581f30a002baf5aa28cb262536545e91f113ed7639` |
| idna | 3.20 | BSD-3-Clause | `idna-3.20-py3-none-any.whl` | `ab7ae7122974553370f0bdb919e1a960b2cd1bc1ef0276416d896db81c14582c` |
| certifi | 2026.10.23 | MPL-2.0 | `certifi-2026.10.23-py3-none-any.whl` | `e9b54de76e530bb6cf0ccd036787103acb58fd42ba930ea8bf948ddbaa2f61d1` |
| attrs | 26.1.0 | MIT | `attrs-26.1.0-py3-none-any.whl` | `c647aa4a12dfbad9333ca4e71fe62ddc36f4e63b2d260a37a8b83d2f043ac309` |
| pytz | 2026.6 | MIT | `pytz-2026.6-py2.py3-none-any.whl` | `7fed3fee8fd6bd4a2b7b75a8d56021d0624127bf69bd5691f115db929ac570b3` |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | `tqdm-4.70.1-py3-none-any.whl` | `c293e525e6fef9c20e8728fd4612df02a0aa31bb5fe91ecd93e123b1b7bffa73` |
| colorama | 0.4.6 | BSD-3-Clause | `colorama-0.4.6-py2.py3-none-any.whl` | `4f1d9991f5acc0ca119f9d443620b77f9d6b33703e51011c16baf57afb285fc6` |

- GRIB 해독은 numpy만 쓴다(`src/cams_grib.py`). eccodes는 쓰지 않는다.

**열 정의 (`src/cams_features.py`, 원천 종류 `external_cams`, 원천 시각 −1020분):**
- ts 시 h(6~20)의 끝 예보 시간 L = 27 + h. 그 밖 시각은 NaN.
- `cams_kt` = min(S̄(L) ÷ max(C̄(L), 50), 3.0). S̄·C̄ = 사각형 33~39°N·125~130°E 안 0.4° 격자점 195개의 ssrd·ssrdc 시간 평균 일사 F = max((A(L) − A(L−1)) ÷ 3600, 0) W/m²의 단순 평균.
- `cams_tcc` = 사각형 격자점의 clip(0.5 × (tcc(L−1) + tcc(L)), 0, 1) 단순 평균.
- 값은 ts로만 정해져 한 시각에 모든 발전소가 같다. 발전소 좌표·권역 열은 쓰지 않는다. 165열 이름·순서 SHA256 `7b4c46ce73ebea4d0479516af7e17755d514466eceddbcb56ea675f726975cde`.
- 평가 구간 결측률 37.5%(= ts 6~20 밖 9시간, 빠진 날 없음). 결측 위치가 `cams_features.expected_nan`과 같아야 학습한다.

**계산 순서 (`src/make_p22_submission.py`):**

1. **학생e:** 학생 시드 7·42·123·2024·31337, train_final G2 경로(`config/csfxg2_cfg.json`, ts ≤ TRAIN_END) + 두 열, 1800라운드. 학습 정답 = `data/processed/p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet`(SHA256 `90AA9C07C8B01807972BC56A47E46EC3389771CB0BBFBDE8A93A2E23EF34F283`, ŷ_T 바이트 해시 `990b5f00c5a7fb44e09bd48ed982700a8b70b5d1d81fff6c6966d3b2bc3b67f4`) 그대로, 교사는 다시 학습하지 않는다.
2. **CatBooste:** 같은 시드 5개, P3 설정(`cv3_p3.CB_PARAMS`)에서 iterations 2400, 165열. 정답은 실적.
3. **발전소 예측:** 0.5 × 학생e 시드 5개 중앙값 + 0.5 × CatBooste 시드 5개 중앙값.
4. **[P21] 황혼 행 채우기:** 3절 "P21 경로"와 같은 정의·함수. 통계 = 원본 생성량 ts ≤ TRAIN_END(저녁+아침), 통계 표가 `outputs/p21_stats_final.csv`(SHA256 `A74900C52D67FB1DD5201E9BF2F2B1D8E5AEE09A5629A9DAE3BFC8429662F5FC`)와 바이트까지 같아야 한다. 저녁 92,345행(29,385.8 kWh), 아침 39,834행(19,819.9 kWh), 합계 132,179행·49,205.7 kWh(DG 전)를 바꿨다. 조건 중 예측이 0이 아닌 행 0개, 통계 없는 대상 행 0개(P21과 같은 행 수).
5. **DG 전 묶음:** 학생e·CatBooste 묶음 합의 50:50(`make_p3_submission.group_forecast`·`blend_forecast`) + 바꾼 행 값의 (묶음, ts) 합. 구성은 `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`(mirror) 그대로.
6. **DG:** `make_dg_submission`, [DG-final] s·t̄ 그대로.

손으로 실행할 때:

```powershell
# 3절 "P8 경로"의 교사 OOF 저장본과 CAMS 저장본(위 받기 절차)이 있어야 한다
& $py src\cv3_p22.py --run --no-other-training                                # 사전 확인 → 1단계 → 2단계 → 판정 v2 (기록 없음)
& $py src\cv3_p22.py --report-only --log                                      # cv3p22 4행 + memo:P13 CAMS P22 판정
& $py src\make_p22_submission.py --no-other-training                          # 학생e·CatBooste 시드 5개 + 황혼 채우기 → e4csfxgrdcmew5_mirror
& $py src\make_dg_submission.py --src e4csfxgrdcmew5_mirror --name e4csfxgrdcmew5_mirror_dg   # [DG] 후처리
& $py src\make_p22_submission.py --check e4csfxgrdcmew5_mirror_dg             # [P22-SUB] 점검 13개 항목
```

- **사전 확인 (`make_p22_submission`):** [P22-SUB] 생성 조건 기록, P21 판정 기록(아침 포함), 교사 OOF·구성·P21 통계 표 해시, CLAUDE.md [P22]·[P21] 문구 = 코드, 원본 생성량·GFS·CAMS manifest 해시, CAMS 받기 점검, 전원, selftest, E4 시드 42 fold1 재현, G2 163열 해시, 교사 OOF 행 = 학습 프레임, CAMS 두 열 결측 위치 = 설계, 누출 검사(원천 −419분 시험 포함), 평가 구간 가용성 검사(실패·경고 없음).
- **소요 시간:** 2026-11-13 06:36~11:01. 학습+예측 학생e 5회 89분 46초(시드당 17분 42초~18분 24초), CatBooste 5회 108분 19초(20분 00초~23분 22초), 합 198분. 09:09 충전기 분리로 감시 기능이 종료 코드 3으로 끝냈고(학습 중이던 CatBooste 시드 2024는 저장 전이라 다시 학습), 10:10 다시 연결 뒤 `--resume`으로 저장본 8개를 쓰고 2개만 학습했다(사전 확인 다시 통과). DG 후처리는 selftest를 함께 돌린다(첫 실행은 하위 프로세스 출력 인코딩으로 selftest가 멈춰 `PYTHONIOENCODING=utf-8`로 다시 돌려 283/283, submission_log에 정정 줄).
- **예측 합계 (MWh):** DG 전 60,571.0(G1 30,154.6 / G2 30,416.5), 모델 몫(황혼 채우기 전) 60,521.8. DG 뒤 60,099.1(G1 29,919.6 / G2 30,179.5), 12회차 `e4csfxgrdcmw5_mirror_dg`(60,091.7) 대비 +0.012%.
- **파일 해시 (원본, Windows):**
  - `e4csfxgrdcmew5_mirror/forecast.csv` `18EE36326CFA337E68CF9BEDDF0102D884C0B1C251171F7D22E838D68072BFE8`
  - `e4csfxgrdcmew5_mirror_dg/forecast.csv` `9202EE0210DB1AFE039AA6A8220945A9442E475A028215B3CAE9C1F7ED86C725`
  - 두 `composition.csv` `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE`(다른 제출 파일과 같음)
  - 발전소별 예측 `data/processed/test_pred_sites_e4csfxgrdcmew5_mirror.parquet`(kwh_st·kwh_cb·kwh_p22·changed) `F4F477E1B62D3B420342EC63C27BAF2F2D558CDA9DEB611B4FEE6BD0386FBCFB`
  - P21 전 발전소별 예측 `data/processed/test_pred_sites_e4csfxgrdcme5_mirror.parquet`(kwh_st·kwh_cb) `BA9965A8DBBAA1097279FD986BEDEE8D16C675ADFAA0AF5590C06DBCA6FD469A`
  - 메타 `outputs/p22_final_meta.json` `195DFA000AF05DF7CD54A1FDA1A9C13DDCD6E54BD234B08BF0B36EA1412C8FD0`
- **재현 한계:** 이 파일은 한 번 만들었고 다시 만들어 해시를 대조하지 않았다. `run_all.py`에 없다. CAMS 원본은 ADS에서 다시 받아야 하며(계정 필요), 같은 요청이 같은 바이트를 주는지는 확인하지 않았다(manifest의 달별 파일 해시로 대조). (→ 2026-11-23 새 폴더에서 다시 만들어 두 forecast.csv의 SHA256이 일치했다. 아래 "재현 실행 기록". CAMS는 원본을 복사해 manifest 해시만 확인했고, ADS에서 다시 받아 해시를 대조하는 일은 아직 하지 않았다)
- **재현 실행 기록 (2026-11-23, 손 실행 절차를 실행기로 묶음, `run_all` 없음):**
  - **폴더·실행:** P13·P21 재현에 쓴 새 폴더 `OBIC_repro_20261116c`(커밋 `2a7a1e7` clone)를 그대로 썼다. 사용자가 PowerShell에서 실행기 `run_repro_p22.py`(새 폴더에 둠, 저장소에 넣지 않음)를 실행했다. 실행기는 위 "손으로 실행할 때"의 생성 명령 3개(`make_p22_submission --no-other-training` → `make_dg_submission` → `--check`)와 검증기 2종을 순서대로 부르고, 하위 프로세스를 `-X utf8`·`PYTHONIOENCODING=utf-8`로 돌리며(1장), 단계별 시작·끝·종료 코드·메모리를 기록하고 실패하면 멈춘다. `cv3_p22.py`(판정)는 실행하지 않았다.
  - **시간·종료 코드:** 2026-11-23 02:46:10~06:25:59(3시간 39분 49초), `P22_EXIT=0`. 전원 AC, 다른 python 프로세스 없음.
  - **CAMS (ADS 접속 없음):** 원래 저장소 `data/external/cams/`의 파일 72개(67,884,314 B)를 새 폴더로 복사하고, `manifest.csv` SHA256 `1A0C95C0…314F`가 기록과 같음, 달 65개의 달별 파일 해시가 manifest와 모두 같음(다른 달 0개)을 확인했다. **ADS에서 다시 받아 해시를 대조하는 일은 하지 않았다.**
  - **생성 단계:** `make_p22_submission` 사전 확인 통과(selftest 281/281, E4 시드 42 fold1 재현 차이 0원, CAMS manifest·받기 점검, 가용성 검사 OK 165·실패 0·경고 0), 3:37:23. 학습+예측 학생e 5회 96분 55초(시드당 18분 11초~19분 56초), CatBooste 5회 116분 21초(22분 11초~23분 51초)로 2026-11-13 원래 실행(89분 46초·108분 19초)보다 약 7% 길었다. 시드 10개의 `cams_kt`·`cams_tcc` 중요도 값·순위가 원래 실행 로그(`outputs/p22_final_console_try1.log`)와 같았다. `make_dg_submission` 2:13(selftest 281/281), 검증기 2종 × 파일 2개 모두 종료 코드 0.
  - **`--check`:** 13개 중 12개 통과. 12번(차이 크기 점검, `diag_fx_gap --preset P22`)은 새 폴더에 실험의 검증 예측 저장본이 없어 계산할 수 없는 항목이라, 실행 전에 이 항목만 실패를 허용하기로 정했다(원래 종료 코드 1, 실행기 판정 0).
  - **원본 대조:** `e4csfxgrdcmew5_mirror/forecast.csv`·`e4csfxgrdcmew5_mirror_dg/forecast.csv` 모두 행 수 17,520(원본과 같음), 열·키 같음, SHA256 같음(`18EE3632…BFE8`, `9202EE02…C725`), 최대 |차이| 0 kWh, 차이 행 0, `composition.csv` 같음.
  - **메모리·디스크:** 트리 Private 최대 10.95 GB, 사용 가능 메모리 최소 12.04 GB, 남은 커밋 최소 10.12 GB. 디스크 여유 797.81 → 797.58 GB.
  - **기록:** `outputs/repro_20261116c_p22_progress.log`(단계표)·`_run.log`(전체 출력)·`_mem.csv`(5초 간격 메모리).
  - **한계:** Windows 한 대, 같은 CPU에서 한 번 실행한 결과다. CAMS는 복사본이다. Windows 밖 실행, 다른 CPU, 배포 zip에서 새로 푼 `data/raw`로의 재현은 하지 않았다. 새 폴더의 `outputs/submission_log.csv`·`selftest_log.csv`·`p22_final_times.csv`에는 실행이 줄을 더했지만 원래 저장소의 파일은 건드리지 않았다(원래 저장소에는 위 기록 3개만 생겼다). 새 폴더는 발표 전까지 그대로 둔다.

## 4. 단계별 소요 시간 (2026-10-22 실측, 위 하드웨어, 전원 연결)

| 단계 | 시간 | 비고 |
|---|---|---|
| 1) preprocess | 14초 | 출력 5개가 기존 `data/processed`와 바이트 단위로 같음 |
| 2) train_final (시드 5개) | 25분 39초 | 시드 하나당 약 5분. 가용성 검사·누출 검사 포함 |
| 3) make_dg_submission | 1분 41초 | s·t̄ 계산 + check_submission + selftest(61/61) 포함 |
| 4) check_submission | 폴더당 약 1초 | |
| 4) official_validator | 폴더당 약 1초 | |
| 합계 | 약 28분 | |
| 5) cs train_final (시드 5개, `--with-cs`) | 27분 16초 | 2026-10-23 원래 저장소에서 `e4cs5_mirror` 생성 시 실측 |
| 6) cs make_dg_submission (`--with-cs`) | 1분 45초 | 2026-10-23 `e4cs5_mirror_dg` 생성 시 실측 |
| 7) cs 검증기 2종 × 2폴더 (`--with-cs`) | 폴더당 약 2초 | |
| `--with-cs` 합계 (예상) | 약 1시간 | 기본 약 28분 + cs 약 29분 |
| 8) F1 train_final (시드 5개, `--with-fx`) | 약 30분 | 2026-11-02 `e4csfx5_mirror` 생성 때의 파일 시각 기준 (가용성 검사 보고서 저장 → 제출 파일 저장 30분 15초). 그 앞의 프레임 준비 시간은 빠져 있다 |
| 9) F1 make_dg_submission (`--with-fx`) | 미측정 | cs는 1분 45초 |
| 10) F1 검증기 2종 × 2폴더 (`--with-fx`) | 미측정 | cs는 폴더당 약 2초 |
| `--with-cs --with-fx` 합계 (예상) | 약 1시간 30분 | `--with-cs` 약 1시간 + F1 약 30분대. `run_all`로 잰 값이 아니다 |
| 0a) GFS 다운로드 (`fetch_gfs.py`, `--with-gfs`) | 약 33분 | 2026-11-03 실측, 25.82 GB. 이미 받았으면 저장본 확인만 한다 (미측정) |
| 0b) GFS 저장본 점검 (`--verify`, `--with-gfs`) | 미측정 | |
| G1 train_final·make_dg_submission (시드 5개, `--with-gfs`) | 약 30분 | 2026-11-03 17:27 시작, 17:57 두 폴더 생성 (PLAN 9-9). selftest 등 파일 저장 뒤 단계는 빠져 있다 |
| G1 검증기 2종 × 2폴더 (`--with-gfs`) | 미측정 | cs는 폴더당 약 2초 |
| `--with-cs --with-gfs` 합계 (예상) | 약 2시간 | `--with-cs` 약 1시간 + GFS 약 33분 + G1 약 30분. 받을 것이 없으면 약 1시간 30분. `run_all`로 잰 값이 아니다 |
| `--with-cs --with-fx --with-gfs` 합계 (예상) | 약 2시간 30분 | 위 + F1 약 30분대. `run_all`로 잰 값이 아니다 |
| G2 train_final·make_dg_submission (시드 5개, `--with-g2`) | 약 37분 | 2026-11-03 20:29 시작, 21:04 두 폴더 생성, 21:06 끝 (PLAN 10-9, 파일 시각). 앞 단계 시간은 빠져 있다 |
| G2 검증기 2종 × 2폴더 (`--with-g2`) | 미측정 | cs는 폴더당 약 2초 |
| `--with-cs --with-g2` 합계 (예상) | 약 2시간 10분 | `--with-cs` 약 1시간 + GFS 약 33분 + G2 약 37분. 받을 것이 없으면 약 1시간 40분. `run_all`로 잰 값이 아니다 (→ 정정: 2026-11-04 실측은 아래 `--with-cs --with-g2` 실측 행들) |
| **`--with-cs --with-g2` 실측 합계 (2026-11-04, 새 폴더, GFS 새로 받기)** | 약 2시간 1분 (121분 12초) | 1차 8분 34초(배터리 감지로 0a)에서 종료 코드 3) + 이어받기 112분 38초(종료 코드 0). 같은 하드웨어, 전원 연결 |
| 〃 0a) GFS 다운로드 (`fetch_gfs.py`) | 37분 56초 (8분 34초 + 29분 22초) | 25.8 GB 전체. 1차 227회 + 이어받기 1,664회. 속도 3~6 MB/s |
| 〃 0b) GFS 저장본 점검 (`--verify`) | 11초 | 종료 코드 0. 0c) manifest SHA256 일치 |
| 〃 1) 전처리 | 13초 | 종료 코드 0 |
| 〃 2) E4 train_final / 3) E4 DG | 23분 38초 / 1분 36초 | 종료 코드 0 / 0 |
| 〃 5) cs train_final / 6) cs DG | 24분 54초 / 1분 38초 | 종료 코드 0 / 0 |
| 〃 8) G2 train_final / 9) G2 DG | 29분 18초 / 1분 36초 | 종료 코드 0 / 0. 손 실행 때 약 37분(위 행)보다 짧다 |
| 〃 4)·7)·10) 검사·공식 검증기 | 호출마다 1초 미만 | 12회 모두 종료 코드 0 |
| `--with-cs --with-fx --with-gfs --with-g2` 합계 (예상) | 약 3시간 10분 | 위 `--with-cs --with-fx --with-gfs` 약 2시간 30분 + G2 약 37분 (GFS 받기는 한 번). `run_all`로 잰 값이 아니다 |
| P3 `make_p3_submission`·DG (`--with-p3`) | 약 60분 (예상) | 학습 합 53분 20초는 2026-11-05 손 실행 실측이다. 사전 확인·결합·DG는 재지 않았다 (→ 정정: 2026-11-06 실측 59분 13초, 아래 행) |
| `--with-cs --with-g2 --with-p3` 합계 (예상) | 약 2시간 30분(GFS 복사) 또는 약 3시간 5분(새로 받기) | 2026-11-04 `--with-cs --with-g2` 실측 121분 12초(받기 37분 56초 포함) + P3 약 60분. `run_all`로 잰 값이 아니다 (→ 정정: 2026-11-06 GFS 복사 실측 149분 50초, 아래 행) |
| **`--with-cs --with-g2 --with-p3` 실측 합계 (2026-11-06, 새 폴더, GFS 복사)** | 약 2시간 30분 (149분 50초) | 종료 코드 0. 같은 하드웨어, 전원 연결. 새로 받으면 0a)에 약 33~38분이 더 든다(2026-11-03 약 33분, 11-04 37분 56초 받기 실측) |
| `--with-cs --with-g2 --with-p3 --with-p8` 합계 (예상) | 약 3시간 20분(GFS 복사) | 위 P3 실측 149분 50초 + P8 약 50분(2026-11-06 실측: 교사 15분 41초, 학생 시드 5개 27분 22초, 프레임·검사 약 3분, DG·검증기 약 2분). `run_all`로 잰 값이 아니다 |
| **`--with-cs --with-g2 --with-p3 --with-p8` 실측 합계 (2026-11-07, 새 폴더, GFS 복사)** | 약 3시간 25분 (205분 01초) | 종료 코드 0. E4 27분 00초, cs 28분 42초, G2 33분 05초, P3 57분 55초, P8 48분 08초(교사 17분 44초, 학생 5시드 28분 52초), DG 4회 각 약 2분. 같은 하드웨어, 전원 연결 |
| 〃 0a) GFS 받기 / 0b) `--verify` | 13초 / 2초 | 받을 실행 없음(1,891/1,891), 둘 다 종료 코드 0. 0c) manifest SHA256 일치 |
| 〃 1) 전처리 | 14초 | 종료 코드 0 |
| 〃 2) E4 train_final / 3) E4 DG | 26분 38초 / 1분 45초 | 종료 코드 0 / 0 |
| 〃 5) cs train_final / 6) cs DG | 26분 20초 / 1분 43초 | 종료 코드 0 / 0 |
| 〃 8) G2 train_final / 9) G2 DG | 31분 44초 / 1분 43초 | 종료 코드 0 / 0 |
| 〃 11) make_p3_submission / 12) P3 DG | 57분 31초 / 1분 42초 | 종료 코드 0 / 0. 11)은 프레임 준비 38초, G2 열 31초, 시드당 학습+예측 10분 32초~11분 50초(합 55분 58초) |
| 〃 4)·7)·10)·13) 검사·공식 검증기 | 호출마다 1초 미만 | 16회 모두 종료 코드 0 |

## 5. 기대 SHA256

기대 해시는 Windows에서 만든 파일 기준이다. pandas는 운영체제 줄바꿈으로 CSV를 쓰므로(Windows는 CRLF) 다른 OS에서는 원본 해시가 다르다. `run_all.py`의 비교 규칙은 아래와 같다.
- 실행 OS가 Windows면 **원본 해시가 같아야 통과**한다. LF 해시만 같으면 실패(종료 코드 3)다.
- OS가 다를 때만 CRLF를 LF로 바꾼 뒤 계산한 "LF" 해시로 비교하고, `[주의] OS가 달라 줄바꿈 맞춘 해시로 비교`를 출력한다.
- `config/` 사본과 `data/processed/`의 설정 사본은 OS와 관계없이 원본 해시로 비교한다 (`.gitattributes`로 바이트 보존).

| 파일 | 원본 SHA256 (Windows) | LF로 맞춘 SHA256 |
|---|---|---|
| `e4ens5_mirror/forecast.csv` | `E962C6AD12658E4BE6B27DC58481D42EC02A68B982AE3D83573851421788ED1D` | `031DEA44DC7AD02C5197A243BD32E3ECF15C13FEF05436778C69134543B47160` |
| `e4ens5_mirror/composition.csv` | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4ens5_mirror_dg/forecast.csv` | `0DE387AB975ECBF49B366F9C2D838F5D28A76E3AB19D27ED96486345AAF977DA` | `0148CDD3B5229A90E83146690CE52AB99CCADF7C92B15CB54D7EE0063EE4AEA0` |
| `e4ens5_mirror_dg/composition.csv` | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4cs5_mirror/forecast.csv` (`--with-cs`) | `87CECF396855A091871B780F13CC8A46165FB90E3A1F6BF592E396EDF388A67B` | `D3FD74D9DC3A0F9C1359AF7740072855F9F36EE1B030170545A3B0A82D46A1A5` |
| `e4cs5_mirror/composition.csv` (`--with-cs`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4cs5_mirror_dg/forecast.csv` (`--with-cs`) | `905991F521ACFE5316FB766A6E51F6FC976C7ED3F32B275591A1156AEA0CAF59` | `A91C497A336412ACE229BAFF5F10FF6C4B6C8EA9E49160577BB292F903A608C4` |
| `e4cs5_mirror_dg/composition.csv` (`--with-cs`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfx5_mirror/forecast.csv` (`--with-fx`) | `A97E8FB1B991341EDD17DB1C13D34214C0248CB8C774F493735ACE88CEAAF5E3` | `46E9B404C7F7C70D6F63752CB44C8E6499FF6733F669BEB88650E8F5AABAE862` |
| `e4csfx5_mirror/composition.csv` (`--with-fx`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfx5_mirror_dg/forecast.csv` (`--with-fx`) | `58A23BEA9ED8D01D6F75D5F6A1C5D6F34835D67465F2C9DE6AB385A079141F00` | `E5B6CCB7650F126A9D6E3B12CE072DAA2BADEBFB6B648F9CC7EFF87918C0FF66` |
| `e4csfx5_mirror_dg/composition.csv` (`--with-fx`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxg5_mirror/forecast.csv` (`--with-gfs`) | `10D96F93B1D8A7065EE7886D8E9973C9E259E57388386D08BF6BB4EDBAF004C4` | `FB9D931341BF22F36D7F311E05BD1F0B78B6A6762D2AA0E1FA70B0C3F230A261` |
| `e4csfxg5_mirror/composition.csv` (`--with-gfs`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxg5_mirror_dg/forecast.csv` (`--with-gfs`) | `BAC0FFF0EC5FA962D0AB51776E19FFCDD5209C68EA4AE25B67BD25620660C856` | `ECBBC40EFB52D08ADB319CE6B3C20D39CB8393528DEFF1884A98118640CA0D1F` |
| `e4csfxg5_mirror_dg/composition.csv` (`--with-gfs`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxgr5_mirror/forecast.csv` (`--with-g2`) | `6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D` | `6CE0DF4DB8174B3E1C9FD39F07877B56739A4F35B246F5667AFFB1D2986ECCED` |
| `e4csfxgr5_mirror/composition.csv` (`--with-g2`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxgr5_mirror_dg/forecast.csv` (`--with-g2`) | `36810B43013421C485106A3ED6804E1B98A01985ADB9F6D238DE89C3CD118D1C` | `B204C1F497BF62BEA88CBCEB7E0AAA0B9F9C027191E710DD7E8B14287ABFBC18` |
| `e4csfxgr5_mirror_dg/composition.csv` (`--with-g2`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxgrc5_mirror/forecast.csv` (`--with-p3`) | `1C29DD94E19D5A382E26B4241854152EFA9F92B72A7E91586875D27CA0BEB554` | `7B818CFF7683E6558BA8AA5FB74BA7F11E8C8F05CBD6C815B245D20D3E356B5A` |
| `e4csfxgrc5_mirror/composition.csv` (`--with-p3`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxgrc5_mirror_dg/forecast.csv` (`--with-p3`) | `7D26B6B13153EAC7E97E7E7CF77E775E7B3764995AB3C45D94EB5F688770FB5F` | `B2FC8A9454C68A0CA540FEB275585FECDACCA7F240BD90029FB0EC199FC0FC42` |
| `e4csfxgrc5_mirror_dg/composition.csv` (`--with-p3`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxgrdc5_mirror/forecast.csv` (`--with-p8`) | `760ED735F61E8E1FB8F0DD0EAF0B74667961A9D000196558AD879A272CFAF032` | `B88BD1367A1250188A31385F3F893C3027F127D956722517DFB22B4D30BD6D20` |
| `e4csfxgrdc5_mirror/composition.csv` (`--with-p8`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxgrdc5_mirror_dg/forecast.csv` (`--with-p8`) | `B41A651FB824833540E27D4D09E9E2ACCBE78DD9547E1C325BC0B71937FC6B72` | `B50FEF1C23D270BAD963E99B45FED0A33144A623AE7CB7EB870BF23A523CAA28` |
| `e4csfxgrdc5_mirror_dg/composition.csv` (`--with-p8`) | `CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE` | `89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA` |
| `e4csfxgrdcm5_mirror/forecast.csv` (P13, 손 실행) | `277A03E716A3CC663C9E5736FE9FA23F991D3689256B73B6A97003AFC843801B` | `9D698411B368C996A79FD13EF5E7C929D04E73515F3F1094856824BB2EC5322E` |
| `e4csfxgrdcm5_mirror_dg/forecast.csv` (P13, 손 실행) | `24B90D986432B3538CFCB04598458E48ACA73C15E9D849FFBC710CB0D2AB1FA2` | `069F33503C8B2631B575E120B4C3946594E5128A42BE156D36A63C9ED56F61B9` |

cs 2종의 원본 해시는 2026-10-23 원래 저장소 `outputs/submissions`의 실제 파일과 같음을 확인했다.
F1 2종의 원본 해시는 2026-11-03 `outputs/submissions`의 실제 파일과 같음을 확인했고, LF 해시는 그 파일에서 계산했다.
G1 2종의 원본·LF 해시도 2026-11-03 `outputs/submissions`의 실제 파일에서 계산했다. **G1은 `run_all.py`가 비교하지 않으므로 손으로 대조한다.** (→ 2026-11-03 `--with-gfs`를 주면 `run_all.py`가 비교한다)
G2 2종의 원본·LF 해시는 2026-11-04 `outputs/submissions`의 실제 파일에서 계산했다. 2026-11-03에 한 번 만든 파일의 값이고, 다시 만들어 대조하지는 않았다. **G2는 `run_all.py`가 비교하지 않으므로 손으로 대조한다.** (→ 2026-11-04 `--with-g2`를 주면 `run_all.py`가 비교한다)
P8 2종은 2026-11-06에 `make_p8_submission.py`·`make_dg_submission.py`로 한 번 만든 파일의 값이다. **`run_all.py`가 비교하지 않으므로 손으로 대조한다**(3절 "P8 경로"). 이 기록을 쓴 시점에 미제출이다. (→ 2026-11-06 23:15 리더보드 9회차 제출. 2026-11-07 `--with-p8`를 주면 `run_all.py`가 비교한다) (→ 2026-11-07 새 폴더에서 `--with-p8`로 다시 만들어 원본·LF 해시가 모두 같았다)
P13 2종은 2026-11-07에 `make_p13_submission.py`·`make_dg_submission.py`로 한 번 만든 파일의 값이다. **`run_all.py`가 비교하지 않으므로 손으로 대조한다**(3절 "P13 경로"). 구성 파일은 위 표의 다른 `composition.csv`와 같다. 이 기록을 쓴 시점에 미제출이다. (→ 2026-11-08 00:09 리더보드 10회차 제출. `--with-p13`를 주면 `run_all.py`가 비교한다. 새 폴더 재현은 이 줄을 쓴 시점에 실행 전이다)
P3 2종은 2026-11-05에 만든 파일(리더보드 8회차 제출)의 값이다. 2026-11-06 새 폴더에서 `run_all.py --with-cs --with-g2 --with-p3`로 다시 만들어 원본·LF 해시가 모두 같았다(`--with-p3`를 주면 `run_all.py`가 비교한다).

전처리 결과 (`data/processed/`, parquet):

| 파일 | SHA256 |
|---|---|
| `generation.parquet` | `9FE50483840A14C00F3B10DB11A42D2D7AE7301AC50F143395310ED4C8C797FB` |
| `forecast_wa_train.parquet` | `00C2BC9B59D84851B5B6E6419ADA99AF7166FE686D616BA006909ADEC34DF6E7` |
| `forecast_wa_test.parquet` | `5017E5EC36CA664658317311817487EA75417FDF1DAAA6600A9DA4A0525FFCFE` |
| `forecast_wb_train.parquet` | `A6CF2749E121F6108574DC154C99BFC7BF087A6129029600EE3DCD6E4B3AB566` |
| `forecast_wb_test.parquet` | `6A0FE1FA439FA253A234C24CA66AF91935CBFE05E82FB7EED741B30A00D3F0AF` |

예측 합계 (확인용): `e4ens5_mirror` G1 30,391.4 / G2 30,691.1 MWh, `e4ens5_mirror_dg` G1 30,154.7 / G2 30,452.2 MWh,
`e4cs5_mirror` G1 30,373.7 / G2 30,680.1 MWh, `e4cs5_mirror_dg` G1 30,137.2 / G2 30,441.4 MWh,
`e4csfx5_mirror` G1 30,350.1 / G2 30,665.3 MWh, `e4csfx5_mirror_dg` G1 30,113.8 / G2 30,426.6 MWh,
`e4csfxg5_mirror` G1 30,210.9 / G2 30,507.6 MWh (합 60,718.5), `e4csfxg5_mirror_dg` G1 29,975.7 / G2 30,270.2 MWh (합 60,245.9),
`e4csfxgr5_mirror` G1 30,154.1 / G2 30,451.5 MWh (합 60,605.6), `e4csfxgr5_mirror_dg` G1 29,919.2 / G2 30,214.4 MWh (합 60,133.6),
`e4csfxgrc5_mirror` G1 30,149.1 / G2 30,416.8 MWh (합 60,565.9), `e4csfxgrc5_mirror_dg` G1 29,914.3 / G2 30,179.9 MWh (합 60,094.2) (P3 두 줄은 2026-11-06 재현 실행 출력).
이 줄의 G1·G2는 묶음 이름이다. 피처 후보 G1·G2와 다른 뜻이다.

## 6. 난수 시드

| 위치 | 시드 | 설명 |
|---|---|---|
| `train_final.py --seeds` | **7, 42, 123, 2024, 31337** | LightGBM을 시드마다 학습하고 발전소별 예측의 중앙값을 쓴다 |
| `src/pipeline.py` `LGB_PARAMS` | 기본 `seed=42` (위 시드로 덮어씀) | `deterministic=True`, `force_row_wise=True`, `bagging_fraction=0.8`, `feature_fraction=0.8`, `num_threads=0`(모든 코어), 600라운드, 목적함수 l1 |
| 구성 mirror | `np.random.default_rng(42)` | `mirror_split`의 용량 제약 보정용. 결과는 `config/composition_mirror.csv`로 고정 |
| preprocess, make_dg_submission, 검증기 | 없음 | 난수를 쓰지 않는다 |

스레드 수: `num_threads=0`은 `OMP_NUM_THREADS`를 따른다. 2026-10-24 같은 PC에서 `OMP_NUM_THREADS=4`·`1`로 `run_all`을 다시 돌려도 E4·DG 제출 파일 SHA256이 기대값과 같았다(31분 49초 / 44분 33초, `outputs/report_overnight_20261024.md`). 다른 CPU·OS는 확인하지 않았다. (→ CatBoost(P3)는 설정에서 `thread_count` 8로 고정한다. `OMP_NUM_THREADS`를 바꾼 실행은 하지 않았다. 2026-11-06 같은 PC에서 fold2·S1·시드 2024를 `thread_count` 4로 학습해도 예측이 8과 바이트까지 같았다(RUNBOOK [P3-THREAD]))

## 7. 해시가 다를 때

1. 줄바꿈부터 확인한다. `run_all.py`는 원본·LF 해시를 둘 다 출력한다. Windows에서 LF 해시만 같으면 파일이 LF로 저장된 것이므로 실패로 본다 (5절).
2. `data/raw` 배포 파일 해시(2절)와 패키지 버전(`requirements.txt`)을 확인한다.
3. 그래도 다르면 예측값 차이를 본다. CPU·스레드 수·LightGBM 빌드가 다르면 부동소수점 차이가 날 수 있다.

```powershell
& $py -c "import pandas as pd, numpy as np; a=pd.read_csv('<기대 파일>/forecast.csv'); b=pd.read_csv('<새 파일>/forecast.csv'); d=np.abs(a.forecast_kwh-b.forecast_kwh); print(d.max(), (d>0).sum())"
```

## 8. 규칙 관련 메모

- 예측 시점은 대상일 전일 17:00 KST다. 모든 피처의 원천 시각과 원천 종류를 `train_predict`가 학습 전에 검사한다 (`src/leakcheck.py`).
- 평가 구간 `data/raw/smp.csv`는 SMP 값을 쓰지 않는다. 검증기가 채점 시각 목록(`ts`)을 만들 때만 읽는다. 학습 가중치에는 `train/smp.csv`만 쓴다.
- [DG]의 s·t̄는 학습 구간(ts ≤ 2025-06-01 00:00)의 실적과 A 실측 운량만으로 계산한 고정값이다. 평가 구간 실측·실적은 쓰지 않는다.

## 부록: 제출하지 않은 실험 (재현 대상 아님)

**G3 (`e4csfxgv5_*`): 미제출, 판정 차이 없음 (2026-11-04).** 근거(세션 1 보고): 2026-11-04 판정 v2 **차이 없음(유지)**, A +0.542M(백만 원), 4칸 모두 W 증가, fold 가드 위반 없음. [G3] 규칙(`CLAUDE.md`)에 따라 판정이 차이 없음(유지)이면 제출하지 않으므로 **제출 파일은 만들지 않았다.** 그래서 아래 "(제출 파일 생성 뒤 기록)" 칸은 제출 파일이 없어 **채우지 않은 채 비어 있다**(채울 값이 생기지 않는다). **이 부록은 재현 대상이 아니다.** `run_all.py`에도 G3 경로가 없고, 위 1~8절의 제출 폴더·해시 표에도 G3는 없다. 전운량 받기(`fetch_gfs_vars.py`)와 그 manifest 해시는 다운로드를 실제로 했으므로 기록으로 남긴다. 아래 글은 G3를 제출하려고 쓴 초안을 그대로 옮긴 것이고, "초안"·"이 기록을 쓴 시점" 같은 표현은 2026-11-04 학습 전 상태를 가리킨다. 아래 명령은 제출하지 않은 실험의 손 실행 예시일 뿐 재현 절차가 아니다.

### G3 개요 (옮긴 머리 문단)

G3 (`e4csfxgv5_*`, **초안**, 2026-11-04 20:47 규칙 고정, 이 기록을 쓴 시점 기준 다운로드·학습·제출 파일 없음 (→ 2026-11-04 전운량 다운로드·`--verify` 완료, 이 부록의 "G3 전운량 피처"의 파일 해시. 학습·제출 파일은 아직 없음)): G2 피처 163개 뒤에 GFS 전운량(TCDC) 7개를 더한 모델이다(피처 170개). G1·G2와 달리 **새 다운로드가 필요하다.** 같은 GFS 실행·같은 파일에서 다른 변수(전운량)의 메시지를 받는다(`src/fetch_gfs_vars.py`, 이 부록의 "G3 전운량 피처"). **`run_all.py`에 G3 경로는 없다.** 이 부록의 "G3 경로 (손 실행)"의 명령을 손으로 실행한다. 새 manifest·config·제출 파일 해시 칸은 비어 있고, 다운로드와 제출 파일 생성 뒤에 채운다. G3 제출 파일은 아직 만들지 않았으므로 다시 만들어 해시를 대조한 적도 없다.

| 제출 폴더 (만들지 않음) | 내용 |
|---|---|
| `e4csfxgv5_mirror` (G3, 초안) | `e4csfxgr5_mirror` 설정에 GFS 전운량 7개를 더한 모델(피처 170개, `config/csfxg3_cfg.json`, `"gfs": "G3"`). 시드 5개 중앙값, 구성 mirror. 이 기록을 쓴 시점 기준 생성 전 |
| `e4csfxgv5_mirror_dg` (G3, 초안) | `e4csfxgv5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음. 이 기록을 쓴 시점 기준 생성·제출 전 |

### G3 전운량 피처 (같은 GFS 실행, 새 다운로드)

**상태: 초안이다.** 규칙은 `CLAUDE.md` [G3]이고(2026-11-04 20:47 고정), 이 절은 그 규칙과 `docs/PLAN_gfs_g3_idx_20261104.md`(`.idx` 6,672개·메시지 5개 확인)를 재현 절차 형식으로 옮겼다. 다운로드·학습을 하기 전에 쓴 글이라 **실측 값은 없고, 해시 칸은 비워 두었다.**

G3는 G2 피처 163개 뒤에 전운량 7개를 더한 모델이다(피처 170개). G1·G2는 DSWRF 한 변수만 받았고, G3는 **같은 실행(D−1 00 UTC)의 같은 grib 파일에서 `TCDC:entire atmosphere` 평균 메시지를 따로 받는다.** 새 외부 소스는 아니고(같은 AWS 버킷·같은 NODD 이용 조건, 위 "외부 데이터: NOAA GFS DSWRF"의 출처·라이선스 표 그대로), 새 변수와 새 저장본이 늘어난다.

피처 7개: `gfs_tcdc`, `gfs_tcdc_sudo`, `gfs_tcdc_gangwon`, `gfs_tcdc_chungcheong`, `gfs_tcdc_honam`, `gfs_tcdc_yeongnam`, `gfs_tcdc_jeju`.

**값의 정의** (코드는 `gfs_features.tcdc_hour_grid`·`hourly_tcdc`)

- **재료:** 대상일 전날 00 UTC 실행 f020~f035 16개의 `TCDC:entire atmosphere:a-b hour ave fcst` 한 줄. GRIB 번호 0.6.1, 제품 템플릿 4.8, 층 코드 10, 통계 평균, 구간 a = 6·⌊(f−1)/6⌋, b = f. 단위 %이고 변환하지 않는다.
- **시간 평균:** 격자점마다 H(f) = n·A(f) − (n−1)·A(f−1), n = f − a를 계산하고(n = 1이면 H = A), 0~100으로 자른다. 대상일 ts의 시 h는 f = 15 + h다(G1의 DSWRF와 같은 규칙).
- **영역 평균:** `gfs_tcdc`는 사각형 33~39°N·125~130°E 525점 단순 평균이고, 권역 열은 아래 G2 권역 표의 격자점 단순 평균이다(면적 가중 없음). 청천 일사로 나누지 않는다.
- **쓰는 방식:** 한 시각에 모든 발전소가 같은 값이고 권역마다 별도 열이다. 발전소 좌표를 쓰지 않고, 발전소별로 권역을 고르는 코드·피처는 없다.
- **원천 시각·종류:** −665분(G1과 같은 실행·같은 파일), `external_gfs`(청천 일사 계산이 없어 `solar_calc` 없음). NaN 위치는 `gfs_kt`와 같다(늦은 4일의 대상일, 실행 2021-03-23 이전 대상일, ts 6~20 밖의 시각).
- **만들지 않는 것:** LCDC·MCDC·HCDC·TMP·SNOD, 순간값 경로, ts+1, 일 요약.
- **코드·설정:** `src/gfs_features.py`의 `G3_FEATS`·`G3_REGION`, `config/csfxg3_cfg.json`(`cfg`가 `csfxg2_cfg.json`에서 `"gfs"` 값만 `"G3"`으로 다름). `gfs_features.G3_MANIFEST_SHA256`이 아래 새 manifest 해시와 같을 때만 저장본을 읽고, 다르면 G3 피처를 만들지 않는다.

**권역 표.** G2와 같고 바꾸지 않는다(`gfs_features.G2_REGIONS`, 규칙 커밋 `da79ea3`의 `docs/PLAN_gfs_20261103.md` 10-2). 범위는 양 끝을 포함하고, 여섯 권역은 525점 중 257점을 쓰며 서로 겹치지 않는다.

| 권역 | 행정구역 | 위도 (°N) | 경도 (°E) | 격자점 | 열 |
|---|---|---|---|---|---|
| 수도권 | 서울·인천·경기 | 37.0~38.25 | 126.25~127.5 | 36 | `gfs_tcdc_sudo` |
| 강원 | 강원 | 37.25~38.5 | 127.75~129.25 | 42 | `gfs_tcdc_gangwon` |
| 충청 | 대전·세종·충남·충북 | 36.25~36.75 / 37.0 | 126.0~128.0 / 127.75~128.0 | 27 + 2 = 29 | `gfs_tcdc_chungcheong` |
| 호남 | 광주·전북·전남 | 34.25~36.0 | 126.0~127.75 | 64 | `gfs_tcdc_honam` |
| 영남 | 부산·대구·울산·경북·경남 | 34.75~36.0 / 36.25~37.0 | 128.0~129.5 / 128.25~129.5 | 42 + 24 = 66 | `gfs_tcdc_yeongnam` |
| 제주 | 제주 | 33.0~33.75 | 126.0~127.0 | 20 | `gfs_tcdc_jeju` |

- **허용 근거:** G2와 같다. [공식, 게시판 공개 질문 답변 11/03]과 [공식, 1:1 문의 답변 10/28] (`docs/INQUIRY_20261011.md`).
- **점검:** `gfs_features.check_regions`(겹침 없음, 점 수 합 257, 시·도청 소재지 17곳 일치)는 G2와 같다.

**받는 방법**

```powershell
python src/fetch_gfs_vars.py --plan      # 접속 없이 계획만 출력
python src/fetch_gfs_vars.py --limit 2   # 남은 실행 중 앞에서 2회만 (형식·속도 확인, 인터넷 필요)
python src/fetch_gfs_vars.py             # 전체 받기. 끊기면 같은 명령으로 이어받는다 (인터넷 필요)
python src/fetch_gfs_vars.py --verify    # 접속 없이 저장본 점검, manifest.csv 작성, SHA256 출력
```

| 항목 | 값 |
|---|---|
| 대상 실행 | G1과 같다: 매일 00 UTC, 2021-03-23 ~ 2026-05-30, 늦은 4일(2021-06-14, 2022-11-30, 2023-01-20, 2023-05-01) 제외 = 1,891회. 그 4일의 대상일은 NaN |
| 예보 시간 | f020~f035 16개 |
| 받는 방식 | `.idx`에서 `:TCDC:entire atmosphere:a-b hour ave fcst:` 줄(정확히 1줄)의 바이트 범위를 찾아 그 메시지만 HTTP Range로 받는다. 원본 GRIB는 저장하지 않는다. 주소와 접속 방식은 `fetch_gfs.py`와 같다(`http_get`·`order_runs`를 그대로 씀, `fetch_gfs.py`는 고치지 않음) |
| 영역 | 33~39°N·125~130°E, 25×21 = 525점 (G1과 같다) |
| 저장 | `data/external/gfs_vars/runs/YYYYMMDD.npz`(값 float32 + 메시지별 주소·바이트 범위·SHA256·Last-Modified·ETag·머리·저장 정밀도), `data/external/gfs_vars/manifest.csv`, `fetch.log`, `failures.jsonl`. `data/external/gfs/`는 건드리지 않는다. `data/`는 git에 없어 새 PC에서는 받아야 한다 |
| 규모 | 메시지 30,256개, 요청 60,512회(메시지마다 `.idx` 1회 + 범위 1회). **실측 (2026-11-04, 세션 1 보고):** `--limit 2`로 2회(0.027 GB, 0.5분) 뒤 나머지 1,889회(25.592 GB, 52.0분, 8.20 MB/s, 동시 16개). 합계 25.619 GB, 약 52.5분, 실패 0회. 크기는 메시지 본문만이고 `.idx`는 포함하지 않았다. (사전 추정 25.8 GB·33분 안팎 중 용량은 맞았고 시간은 더 걸렸다.) |
| 순서 | 먼저 `fetch_gfs.py`로 G1 저장본(`data/external/gfs/manifest.csv`)을 받아 둔다. `fetch_gfs_vars.py --verify`가 새 manifest의 URL·Last-Modified·ETag를 그 파일과 대조한다. 대조는 전체 실행이 다 받아진 뒤에만 하고, 그 파일이 없으면 종료 코드 4가 아니라 예외로 끝난다 |
| 종료 코드 | 0 완료, 1 일부 실패(다시 실행하면 이어받음), 2 연속 실패로 중단, 3 전원 끊김, 4 저장본 점검 실패 |
| 전원 | `fetch_gfs.py`와 같은 규칙: 배터리로 확인되면 멈추고, 상태를 알 수 없으면 경고 후 계속한다 |
| 패키지 | 새 패키지 없음 |

**받기 점검** (`CLAUDE.md` [G3]의 "받기 점검", 하나라도 어긋나면 학습하지 않는다. 순간값이나 다른 변수로 자동으로 바꾸지 않는다)

- 메시지마다: `.idx` 줄이 정확히 1개이고 구간이 일치, 머리가 0.6.1·제품 템플릿 4.8·층 코드 10·통계 평균·격자 템플릿 3.0, 비트맵 없음, 차분 잡음 상한 11·e ≤ 1%p, 525점 결측 0, 값 0~100. 어긋나면 그 실행을 저장하지 않는다.
- `--verify`: 접속 없이 저장본에서 다시 볼 수 있는 항목만 본다: 구간(`a-b`), GRIB 번호 0.6.1, 층 코드, 통계, 구간 길이, 11·e ≤ 1%p, NaN, 값 범위 0~100, 메시지 수(30,256), 그리고 새 manifest의 URL·`last_modified`·`etag`가 기존 `data/external/gfs/manifest.csv`의 같은 (run, f) 행과 모두 같은지. `.idx` 줄 개수, 제품 템플릿, 격자 템플릿, 비트맵은 저장본에 남지 않아 **받을 때만** 확인한다.
- 참고(메시지 하나, 2026-11-04): 2026-05-30 f024 TCDC 평균 메시지는 저장 단위 0.1%p(E 0, D 1, 비트 폭 12), 비트맵 없음, 11·e = 0.55%p였다. **전수 결과 (2026-11-04 다운로드, 세션 1 보고):** 받는 중 실패 0회. 받을 때만 보는 항목(`.idx` 줄 개수, 제품·격자 템플릿, 비트맵)도 30,256개 메시지 모두 통과했다. 저장 정밀도는 전수 (E 0, D 1)이고 11·e = 0.55%p다.

**공개 시각 근거 (−665분):** G1과 같은 실행·같은 grib 파일이다(위 "공개 시각 근거 (−665분)"). 새 manifest의 URL·Last-Modified·ETag가 기존 manifest와 같은지가 이 근거의 확인 항목이다.

**파일 해시**

- `data/external/gfs_vars/manifest.csv` SHA256 `AC2E009C783E83EBA51877383BE0D5ACFB686E646D1A73D6C95C7D1803854E48`, 저장 실행 **1,891회**, 30,256행(메시지별 주소·바이트 범위·SHA256·Last-Modified·ETag·E·D·비트 폭). LF로 저장돼 원본·LF 해시가 같다(csv 줄 끝 `
`).
- `data/external/gfs/manifest.csv`(G1 저장본) SHA256은 위 `55449808E53C1A51…` 그대로여야 한다.
- 저장본 점검 (`--verify`, 종료 코드 0, 2026-11-04, 세션 1 보고): 완료 1,891회·없음 0회·NaN 있는 실행 0회, 평가 구간 365회 없음 0·NaN 0, 값 범위 0.000~100.000 %, 게시까지 8시간 초과 메시지 0개, 저장 정밀도 전수 (E 0, D 1) 30,256개(11·e 0.55%p), 기존 `data/external/gfs/manifest.csv`와 다른 행(URL·Last-Modified·ETag) 0개.
- G3 입력 점검(학습 전, 세션 1 보고): 피처 163 → 170, 기준 열의 값·순서·dtype 모두 같음, 평가 구간 가용성 검사 OK 170·실패 0·경고 0.

**한계**

- 다운로드 전에 쓴 초안이다(→ 2026-11-04 다운로드 결과를 위 표와 파일 해시에 반영했다). 다시 받기 대조(날짜를 두고 받아 SHA256 비교)는 하지 않았다.
- AWS 안내에서 보관 기간을 약속하는 문구를 찾지 못했다(G1과 같다). GFS v16.4.0 시행 여부를 확인하지 못한 점도 같다.
- 저장 정밀도·단위·GRIB 번호는 메시지 하나(2026-05-30 f024)로만 확인했고, 단위 문자열은 메시지에 없다(WMO 코드표 번호 기준 %).

**출처 표기 문구 (G3를 쓸 때 위 문구에 덧붙인다)**

> G3 전운량 피처는 GFS TCDC(entire atmosphere) 6시간 평균을 시간 평균·사각형 평균·권역 평균으로 가공한 값이며, 원본 그대로의 NOAA 자료가 아니다. NOAA GFS was accessed on 2026-11-04 from https://registry.opendata.aws/noaa-gfs-bdp-pds.

### G3 설정 파일 (옮긴 2절 줄)

- `config/csfxg3_cfg.json` (G3 손 실행만, `run_all.py` 경로 없음): cfg가 `csfxg2_cfg.json`의 cfg에서 `"gfs"` 값만 `"G3"`으로 다른 파일. `data/processed/`로 복사하지 않고 `train_final.py --cfg config/csfxg3_cfg.json`으로 바로 읽는다. 원본 SHA256 (제출 파일 생성 뒤 기록).

### G3 경로 (옮긴 3절)

G3 경로 (손 실행, **초안, 재현 대상 아님**. `run_all.py`에 `--with-g3`는 없다):

```powershell
# 재현 대상 아님: 제출하지 않은 실험(G3, 판정 차이 없음)의 손 실행 예시
& $py src\fetch_gfs.py                                                   # 0a) G1 GFS 저장본, 이미 받은 실행은 건너뜀 (1절)
& $py src\fetch_gfs.py --verify                                          # 0b) 저장본 점검, manifest.csv 작성
(Get-FileHash data\external\gfs\manifest.csv -Algorithm SHA256).Hash     # 0c) 55449808E53C1A519128B6B0F99D3A8BF1580E6A40A60E10F426EEF14B779673 이어야 한다
& $py src\fetch_gfs_vars.py                                              # 0d) 전운량 받기 (인터넷 필요, 이 부록의 "G3 전운량 피처")
& $py src\fetch_gfs_vars.py --verify                                     # 0e) 전운량 저장본 점검, manifest.csv 작성
(Get-FileHash data\external\gfs_vars\manifest.csv -Algorithm SHA256).Hash   # 0f) AC2E009C783E83EBA51877383BE0D5ACFB686E646D1A73D6C95C7D1803854E48 이어야 한다
# 1)~7) 위 기본·cs 경로
& $py src\train_final.py --name e4csfxgv5_mirror --cfg config\csfxg3_cfg.json `
    --composition data\processed\composition_mirror.csv `
    --seeds 7,42,123,2024,31337                                          # 8) cs+F1+G2+G3 전체 기간 재학습 → 평가 구간 예측
& $py src\make_dg_submission.py --src e4csfxgv5_mirror --name e4csfxgv5_mirror_dg   # 9) [DG] 후처리
# 10) e4csfxgv5_mirror, e4csfxgv5_mirror_dg 폴더에 4)와 같은 검증기 2종 (check_submission.py, tools/official_validator.py)
```

- **필요한 폴더:** G1·G2 경로와 같다. `e4ens5_mirror`(`make_dg_submission.py` 끝의 `selftest.py`가 읽음)와 `e4cs5_mirror`·`e4cs5_mirror_dg`(새로 계산한 s·t̄가 [DG-final]과 같은지 확인)이고 이름이 고정이다. G1·G2·F1 폴더는 읽지 않는다.
- **새 manifest 해시 반영:** `gfs_features.G3_MANIFEST_SHA256`이 0f)의 값과 같아야 한다. 다르거나 `None`이면 `gfs_features.load_tcdc_tables`가 `ValueError`를 내고, 처리되지 않은 예외로 `train_final.py`가 멈춘다(G3 피처를 만들지 않는다).
- **비교:** 이 부록의 해시 표(원본 해시)과 손으로 대조한다. Windows에서는 원본 해시가 같아야 통과한다. `run_all.py`는 비교하지 않는다.
- **전원:** `train_final.py`와 `fetch_gfs_vars.py` 모두 배터리로 확인되면 멈춘다(위 G2 경로와 같은 규칙).
- **기대 해시의 기준:** G3 기대 해시(이 부록의 해시 표)는 손 실행으로 만든 제출 파일 기준이 될 것이다. **`run_all`로 다시 만들어 해시를 확인하지 않았다.** 소요 시간도 미측정이다: (제출 파일 생성 뒤 기록).
- **제출 전 점검은 재현과 별개다:** [G3-SUB] 조건은 제출 전 점검 스크립트가 본다. 제출 파일만 다시 만들 때는 필요 없다.

### G3 소요 시간 (옮긴 4절 행)

| 단계 | 시간 | 비고 |
|---|---|---|
| G3 0d) 전운량 다운로드 (`fetch_gfs_vars.py`) | 약 52.5분 | 2026-11-04 실측(세션 1 보고): 메시지 30,256개, 요청 60,512회, 25.619 GB(`--limit 2` 2회 0.5분 + 1,889회 52.0분, 8.20 MB/s). G1 실측 33분(13 MB/s)보다 느렸다 |
| G3 0e) 전운량 저장본 점검 (`--verify`) | 미측정 | |
| G3 train_final·make_dg_submission (시드 5개) | 미측정 | G2는 `run_all` 실측 29분 18초 + 1분 36초 |
| G3 검증기 2종 × 2폴더 | 미측정 | |

### G3 기대 SHA256 (옮긴 5절 행, 제출 파일을 만들지 않아 빈 칸)

| 파일 | 원본 SHA256 (Windows) | LF로 맞춘 SHA256 |
|---|---|---|
| `e4csfxgv5_mirror/forecast.csv` (G3, 손 실행) | (제출 파일 생성 뒤 기록) | (제출 파일 생성 뒤 기록) |
| `e4csfxgv5_mirror/composition.csv` (G3, 손 실행) | (제출 파일 생성 뒤 기록) (다른 폴더와 같은 `CE8A2F44…C90EE`가 될 것으로 예상, 아직 확인 전) | (제출 파일 생성 뒤 기록) |
| `e4csfxgv5_mirror_dg/forecast.csv` (G3, 손 실행) | (제출 파일 생성 뒤 기록) | (제출 파일 생성 뒤 기록) |
| `e4csfxgv5_mirror_dg/composition.csv` (G3, 손 실행) | (제출 파일 생성 뒤 기록) (위와 같음) | (제출 파일 생성 뒤 기록) |

G3 2종의 원본·LF 해시는 (제출 파일 생성 뒤 기록). G3는 `run_all.py`가 비교하지 않고, 파일을 아직 만들지 않았으므로 다시 만들어 대조한 적도 없다. G3 새 manifest(`data/external/gfs_vars/manifest.csv`) SHA256: `AC2E009C783E83EBA51877383BE0D5ACFB686E646D1A73D6C95C7D1803854E48` (2026-11-04 다운로드).
`e4csfxgv5_mirror` / `e4csfxgv5_mirror_dg` (G3): (제출 파일 생성 뒤 기록).

### G4 (`e4csfxgs5_*`): 미제출, 판정 차이 없음 (2026-11-05)

**G4는 제출하지 않았다. 제출 파일이 없으므로 해시 칸·소요 시간 칸·제출 폴더 표는 만들지 않았다. 이 절은 재현 대상이 아니다.** `run_all.py`에 G4 경로는 없고, G4를 `run_all`이나 손 실행으로 다시 만들어 본 재현 실행도 하지 않았다. 아래는 다운로드와 검증 기록이다(제출하려고 쓴 초안이 아니라 실행한 일의 기록).

- **판정(세션 1 보고):** 2026-11-05 판정 v2 **차이 없음(유지)**, A −0.198M(백만 원), R −0.075%, R_S1 −0.222%, R_S2 +0.073%로 S1·S2 방향이 갈렸고, fold 가드 위반은 없다. [G4] 규칙(`CLAUDE.md`)에 따라 차이 없음(유지)이면 제출하지 않으므로 제출 파일(이름 `e4csfxgs5_mirror_dg`가 될 것이었다)은 만들지 않았다. 설계는 `docs/PLAN_g4_20261105.md`, 규칙은 `CLAUDE.md`의 [G4]이고 규칙 고정 커밋은 78870c4다.
- **피처:** G2 163개 + `gefs_tcdc_spr` 1개 = 164개. GEFS 앙상블 퍼짐(`gespr`, `pgrb2sp25`, 0.25°)의 f024·f030·f036에서 `TCDC:entire atmosphere` 6시간 평균 줄(표준편차)을 받아 사각형 525점을 단순 평균한 값이고, 차분하지 않는다. 대상일 ts 6~9는 f024, 10~15는 f030, 16~20은 f036, 그 밖은 NaN이다. 원천 시각 −481분, 원천 종류 `external_gefs`. 모든 발전소에 같은 값이다.
- **코드·설정:** `src/fetch_gefs_spr.py`(받기·`--verify`), `src/gefs_features.py`, `src/cv3_g4.py`, `config/csfxg4_cfg.json`. `gefs_features.G4_MANIFEST_SHA256`이 새 manifest의 해시와 같을 때만 저장본을 읽는다.
- **출처:** `https://noaa-gefs-pds.s3.amazonaws.com`, 안내 `https://registry.opendata.aws/noaa-gefs/`, 접근 날짜 2026-11-05. 조건 문구: "NOAA data disseminated through NODD are open to the public and can be used as desired."
- **늦은 실행 10일(받지 않고 NaN):** 2022-01-06, 2022-09-21, 2022-10-19, 2023-01-20, 2024-04-16, 2024-04-17, 2025-06-28, 2025-12-18, 2025-12-19, 2026-01-25. 평가 구간 대상일 4일(2025-06-29, 2025-12-19, 2025-12-20, 2026-01-26)도 다른 예보로 채우지 않았다.
- **받기(2026-11-05, 세션 1 보고):** 실행 1,882회 × 3개 = 메시지 5,646개, 요청 11,292회. `--limit 2`로 2회(0.003 GB, 0.1분)를 먼저 받고 나머지 1,880회(2.651 GB, 6.9분, 6.43 MB/s, 동시 16개)를 받았다. 합계 2.654 GB, 약 7.0분, 실패 0회. 메시지 본문만의 크기이고 `.idx`는 포함하지 않았다.
- **새 manifest:** `data/external/gefs_spr/manifest.csv` SHA256 `CBE253615494B62941FF32D874B98EEB631A95800E44DE8D6E8016B65E1C336A`, 5,646행, LF.
- **`--verify` 종료 코드 0:** 완료 1,882회, 없음 0회, NaN 있는 실행 0회, 평가 구간 361회 없음 0·NaN 0, 값 범위 0.000~48.000%, 저장 단위 전수 (E 0, D 0) 5,646개, 게시 시각 최댓값 −481.6분.
- **입력 해시·가용성:** prefix 통과, 피처 163 → 164, 기준 열 값·순서·dtype 같음. 가용성 검사 OK 164, 실패 0, 경고 0.
- **한계:** 값의 버전 영향은 연도별 평균만 봤다. GEFS v12.2, v12.3.2~.17, v12.3.19의 공지는 찾지 못했다. 제출 파일이 없어 파일 해시는 없고, 이 받기를 새 폴더에서 다시 해 본 적도 없다.

### P2 (`e4csfxgrb5_*`): 미제출, 판정 차이 없음 (2026-11-05)

**P2는 제출하지 않았다. 제출 파일이 없으므로 해시 칸·소요 시간 칸·제출 폴더 표는 만들지 않았다. 이 절은 재현 대상이 아니다.** `run_all.py`에 P2 경로는 없고, P2를 `run_all`이나 손 실행으로 다시 만들어 본 재현 실행도 하지 않았다. 아래는 실행 기록이다.

- **판정:** 2026-11-05 판정 v2 **차이 없음(유지)**이지만 실제 방향은 악화다. A +1.786M(백만 원), R +0.797%, R_S1 +0.849%, R_S2 +0.746%, fold3 가드 위반(하한 +0.943M). ΔW(fold2/fold3)는 S1 −0.841/+4.438, S2 −1.254/+4.800이다. [P2] 규칙(`CLAUDE.md`)에 따라 차이 없음(유지)이면 제출하지 않으므로 제출 파일(이름 `e4csfxgrb5_mirror_dg`가 될 것이었다)은 만들지 않았다. 설계는 `docs/PLAN_p2_20261105.md`, 규칙 고정 커밋은 2f24860, 코드 커밋은 51c1a79다.
- **계산:** 예측 = max(0, (0.5 × S + 0.5 × M) × (1 + s(t − t̄))). S = G2 저장 예측의 mirror 묶음 합, M = G2 피처 163개에서 cap·lat·lon·hour·doy_sin·doy_cos를 뺀 157개의 설비용량 가중 평균에 hour·doy_sin·doy_cos·cap_active를 더한 161개로 학습한 묶음 모델(모델이 없는 시각은 M = S). 비율은 고정값이고 어떤 자료로도 맞추지 않았다.
- **코드:** `src/cv3_p2.py`(사전 확인·학습·판정), `src/make_p2_submission.py`(제출 파일 생성, 실행하지 않음), `src/cv3_site_group.py`의 `group_model`(변경 없음). 새 외부 자료와 다운로드는 없다.
- **입력·검사:** G2 입력 해시 수정 전후 같음(열 해시 744개, 다른 항목 없음), E4 묶음 모델 재현 최대 차이 0 kWh, 가용성 검사 OK 163, 실패 0, 경고 0, 평가 구간 묶음 프레임 열 161개.
- **참고:** 묶음 모델 단독+DG는 G2+DG보다 평균 +14.2M 나쁘고, ts 11~15 S·M 오차 상관은 평균 0.90이다. E4 때 `cv3blend`(fold2 +0.94, fold3 −4.52)와 fold별 부호가 반대다.
- **한계:** 평가 구간 예측을 만들지 않아 평가 구간 프레임은 점검만 했고, `make_p2_submission.py`는 실행해 본 적이 없다.

### P1 (`e4csfxgra5_*`): 미제출, 판정 리더보드 후보·생성 기준 미달 (2026-11-05)

**P1은 제출하지 않았다. 제출 파일이 없으므로 해시 칸·소요 시간 칸·제출 폴더 표는 만들지 않았다. 이 절은 재현 대상이 아니다.** `run_all.py`에 P1 경로는 없고, P1을 `run_all`이나 손 실행으로 다시 만들어 본 재현 실행도 하지 않았다. 아래는 실행 기록이다.

- **판정:** 2026-11-05 판정 v2 **리더보드 후보**. A −0.446M(백만 원), R −0.279%, R_S1 −0.229%, R_S2 −0.328%, R 80번째 −0.141%, R 95번째 +0.004%, fold 가드 위반 없음. ΔW(fold2/fold3)는 S1 +0.182/−1.117, S2 −0.327/−0.523이다. [P1-SUB](`CLAUDE.md`)의 생성 기준 A ≤ −1.2M을 넘지 못해 제출 파일(이름 `e4csfxgra5_mirror_dg`가 될 것이었다)은 만들지 않았다. 설계는 `docs/PLAN_p1_20261105.md`, 규칙 고정 커밋은 2473415, 코드 커밋은 cd87ff5다.
- **계산:** 예측 = max(0, B × (1 + s(t − t̄))), B = (X_G2 + X_G3 + X_G4 + X_H) ÷ 4. X_m = 모델 m의 저장 예측(세트 안 시드 3개의 발전소별 중앙값)의 mirror 묶음 합이다. 가중치 1/4은 고정값이고 어떤 자료로도 맞추지 않았다.
- **코드:** `src/cv3_p1.py`(사전 확인·판정), `src/make_p1_submission.py`(제출 파일 생성, 실행하지 않음). 새 학습·새 피처·새 외부 자료·다운로드는 없다.
- **입력·검사:** 네 모델 16칸 W = 로그 1원 이내, 묶음 행·실적 같음, 평균 뒤 DG = DG 뒤 평균, 모든 칸 P1 W ≤ 네 모델 W 평균. G2 입력 해시는 P2 코드 수정 뒤에 잰 값과 같다(열 해시 744개, 다른 항목 없음). 판정 때는 배터리 상태라 재지 못했고 전원을 연결한 뒤 판정 후에 대조했다. [P1] 사전 확인 항목은 아니다.
- **참고:** 한낮 오차 상관은 6쌍 평균 0.991(P2 0.90), 분산 효과는 평균 +0.569M, 한낮 ΔW는 평균 −0.300M이다. 2025-01~05 ΔW는 S1 −0.440, S2 +0.137로 세트 방향이 갈린다.
- **한계:** `make_p1_submission.py`와 `check_fx_sub`·`diag_fx_gap`의 P1 경로는 합성 시험과 연결 확인만 거쳤고 실제로 실행한 적이 없다.

### G5 (`e4csfxgm5_*`): 미제출, 판정 리더보드 후보·생성 기준 미달 (2026-11-05)

**G5는 제출하지 않았다. 제출 파일이 없으므로 해시 칸·소요 시간 칸·제출 폴더 표는 만들지 않았다. 이 절은 재현 대상이 아니다.** `run_all.py`에 G5 경로는 없고, G5를 `run_all`이나 손 실행으로 다시 만들어 본 재현 실행도 하지 않았다. 아래는 다운로드와 검증 기록이다(제출하려고 쓴 초안이 아니라 실행한 일의 기록).

- **판정:** 2026-11-05 판정 v2 **리더보드 후보**. A −0.981M(백만 원), R −0.673%, R_S1 −0.332%, R_S2 −1.012%, R 80번째 −0.295%, R 95번째 +0.052%, fold 가드 위반 없음. ΔW(fold2/fold3)는 S1 +0.175/−1.454, S2 −0.978/−1.665다. [G5-SUB](`CLAUDE.md`)의 생성 기준 A ≤ −1.2M을 넘지 못해 제출 파일(이름 `e4csfxgm5_mirror_dg`가 될 것이었다)은 만들지 않았다. 규칙에 따라 외부 기상 자료(이미 받은 GFS·GEFS 포함)로 새 피처 열을 만드는 실험 전체를 닫았다(운영 모델의 G1·G2 열은 그대로). 설계는 `docs/PLAN_g5_20261105.md`, 규칙 고정 커밋은 6b9e123, 구현 커밋은 6f5b429, 새 manifest 해시 반영 커밋은 af41652다.
- **피처:** G2 163개 + `gefs_kt` 1개 = 164개. GEFS 평균(`geavg`, `pgrb2sp25`, 0.25°)의 f024·f030·f036에서 `DSWRF:surface` 6시간 평균 줄(`ens mean`)을 받아 사각형(33~39°N, 125~130°E) 525점을 단순 평균한 값 Ā를, 같은 구간의 고정 중심(36.0°N, 127.5°E) 청천 일사 평균 Ḡ(하한 50 W/m²)로 나눈 비율이다(상한 3.0, 차분하지 않음). 대상일 ts 6~9는 f024, 10~15는 f030, 16~20은 f036, 그 밖은 NaN이다. 원천 시각 −478분, 원천 종류 `external_gefs`·`solar_calc`. 모든 발전소에 같은 값이다.
- **코드·설정:** `src/fetch_gefs_avg.py`(받기·`--verify`), `src/gfs_grib.py`(geavg 줄 해석), `src/gefs_features.py`, `src/cv3_g5.py`, `config/csfxg5_cfg.json`. `gefs_features.G5_MANIFEST_SHA256`이 새 manifest의 해시와 같을 때만 저장본을 읽는다. `make_dg_submission.py`·`check_fx_sub.py`·`diag_fx_gap.py`의 G5 경로는 합성 시험과 연결 확인만 거쳤고 실제로 실행한 적이 없다.
- **출처:** `https://noaa-gefs-pds.s3.amazonaws.com`, 안내 `https://registry.opendata.aws/noaa-gefs/`, 접근 날짜 2026-11-05. 조건 문구: "NOAA data disseminated through NODD are open to the public and can be used as desired."
- **늦은 실행 10일(받지 않고 NaN):** [G4]와 같다. 2022-01-06, 2022-09-21, 2022-10-19, 2023-01-20, 2024-04-16, 2024-04-17, 2025-06-28, 2025-12-18, 2025-12-19, 2026-01-25. 평가 구간 대상일 4일(2025-06-29, 2025-12-19, 2025-12-20, 2026-01-26)도 다른 예보로 채우지 않았다. geavg 게시 시각 조사: `outputs/probe_geavg_times.py`, `outputs/geavg_times.csv`.
- **받기(2026-11-05):** 실행 1,882회 × 3개 = 메시지 5,646개. `--limit 2`로 먼저 시험한 뒤 전체를 받았다. 합계 1.821 GB, 7.3분, 실패 0회. 메시지 본문만의 크기이고 `.idx`는 포함하지 않았다.
- **새 manifest:** `data/external/gefs_avg/manifest.csv` SHA256 `8E718E66F09E29B1DBD1814A7E27F9075ACD9F2767E12885AFFB4A55EEF503DE`, 5,646행.
- **`--verify` 종료 코드 0:** 저장 단위 (E 0, D 0) 4,546개·(E 0, D −1) 1,100개(10 W/m² 비율 f024 9.3%·f030 22.4%·f036 26.7%), 값 0~965 W/m², NaN 0, 게시 시각 최댓값 −478.5분.
- **입력 해시·검사:** 수정 전후 기존 설정 8개(E4·cs·F1·G1·G2·H·G3·G4)의 입력 해시 같음, G2 → G5 prefix 비교 통과(163개 열 값·순서·dtype 같음), 피처 163 → 164. selftest 137/137, 가용성 검사 OK 164, 실패 0, 경고 0, E4 시드 42 fold1 재현 차이 0원. 학습 시간 30분 27초(전원 연결).
- **참고(판정에 안 씀):** `gefs_kt`와 `gfs_kt` 상관 0.850(ts 11~15 0.974), gain 5.72%(3위). G5+DG와 G2+DG의 한낮 오차 상관 0.985, 예측 차이 크기 1.715%. 개선은 한낮(−0.922M)에 몰리고 2025-01~05는 +0.295M이다. f030 저장 단위별 ΔW는 1 W/m² 날 −1.044M, 10 W/m² 날 +0.070M이나 10 W/m² 날은 대부분 겨울이라 정밀도와 계절을 구분하지 못했다. 산출물: `outputs/g5_*.csv`, `outputs/g5_run.log`, `outputs/g5_status.txt`.
- **한계:** 제출 파일이 없어 파일 해시는 없고, 이 받기를 새 폴더에서 다시 해 본 적도 없다. GEFS v12.2, v12.3.2~.17, v12.3.19의 공지는 찾지 못했다.

### P4 (`e4csfxgrcx5_*`): 미제출, 1단계 선별 불통과 (2026-11-06)

**P4는 1단계에서 닫았다. 2단계 판정과 제출 파일이 없으므로 해시 칸·소요 시간 칸·제출 폴더 표는 만들지 않았다. 이 절은 재현 대상이 아니다.** `run_all.py`에 P4 경로는 없다. 아래는 실행 기록이다.

- **선별:** 2026-11-06 [P4-SCREEN] **불통과**. fold3·S1 시드 3개에서 XGBoost 단독+DG W 175,959,061원, P3+DG W 166,840,580원(로그와 1원 이내), x 1.0547, 한낮 오차 상관 ρ 0.9707, 예상 감소율 −1.145%, 예상 ΔW +1.488M(문턱 −1.2M). 규칙대로 2단계는 실행하지 않았다. 설계는 `docs/PLAN_p4_20261106.md`(12장 결과), 규칙 고정 커밋은 df3c9ab, 코드 커밋은 d3eb46b다.
- **학습기:** XGBoost 3.4.1(외부 소스 표는 1장 셋째 표). 설정 reg:absoluteerror, hist, max_depth 8, eta 0.06, 600회, subsample 0.8, colsample_bytree 0.8, nthread 8, 나머지 기본값. 입력 163열·목표 cs·가중치·학습 행·구성 mirror·시드는 G2와 같다.
- **재현성:** 시드 2024를 2회 학습한 예측 파일의 SHA256과 값 배열이 같았다. 합성 데이터에서 `nthread` 4와 8의 값은 달랐다(설계 2장).
- **코드:** `src/cv3_p4.py`(사전 확인·1단계·2단계·보고). 새 피처·새 외부 자료·다운로드는 없다. 2단계·보고 경로는 CatBoost 저장 예측을 시험 후보로 넣어 실행만 확인했다(파일·로그 기록 없음).
- **참고:** XGBoost 단독은 같은 칸 G2+DG보다 5.229M 나빴고, 한낮 오차 상관은 G2와 0.971, CatBoost와 0.953이다. 학습 NaN 없고 예측 NaN 있는 열은 0개였다. 산출물: `outputs/p4_screen.json`, `outputs/p4_run.log`, `outputs/p4_fold_times.csv`, `outputs/p4_gain.csv`, `outputs/p4_status.txt`, `outputs/p4_progress.log`, `outputs/p4_availability_report.csv`.
