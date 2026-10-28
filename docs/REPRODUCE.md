# 재현 절차 (코드 제출 패키지)

작성 2026-10-22. 제출 파일 2종을 배포 데이터만으로 처음부터 다시 만드는 절차다.
2026-10-22에 고친 코드로 다시 만든 결과가 기존 제출 파일과 **바이트 단위로 같았다** (SHA256 4개 일치, `outputs/repro_run_20261022.log`).
새 폴더 시험 (2026-10-22): 로컬 `git clone`(a169bf7) + 배포 zip의 `handover 2/01_participant_dataset/` 내용을 `data/raw/`에 풂 + 새 `.venv`(`py -3.13`, requirements.txt 그대로) → `python src/run_all.py` 종료 코드 0, 27분 51초(preprocess 17초, train_final 25분 50초, make_dg_submission 1분 40초, 검증기 4회 각 1초 미만), 제출 파일 4개 SHA256(원본·LF) 모두 기존과 같음, forecast_kwh 최대 절대 차이 0.
새 폴더 시험 cs 포함 (2026-10-23, 무인 실행): 로컬 `git clone`(a53dd74) + 같은 data/raw(해시 10/10) + 새 `.venv`(버전 9/9 일치) → `python src/run_all.py --with-cs` 종료 코드 0, 57분 58초(preprocess 18초, E4 train_final 25분 53초, DG 1분 51초, cs train_final 27분 56초, cs DG 1분 51초, 검증기 8회 각 1초 미만), 제출 파일 4개 폴더 8개 SHA256(원본 기준) 모두 원래 저장소와 같음, forecast_kwh 최대 절대 차이 0 (`outputs/report_repro_cs_20261023.md`).

| 제출 폴더 | 내용 |
|---|---|
| `e4ens5_mirror` | E4 모델(LightGBM, 피처 84개), 전체 학습 구간 재학습, 시드 5개 발전소별 예측 중앙값, 구성 mirror |
| `e4ens5_mirror_dg` | 위 예측 × (1 + s(t − t̄)) 후처리 ([DG], 학습 없음). s = −0.510 %/년, t̄ = 2024-05-23 |
| `e4cs5_mirror` (`--with-cs`) | E4와 같은 피처·설정에서 학습 목표만 청천 기준 비율 (`config/cs_cfg.json`, `"target": "cs"`). 시드 5개 중앙값, 구성 mirror (2026-10-23 생성) |
| `e4cs5_mirror_dg` (`--with-cs`) | `e4cs5_mirror` 예측 × (1 + s(t − t̄)) ([DG], 학습 없음). s·t̄는 `e4ens5_mirror_dg`와 같음 |

## 1. 환경

- Python **3.13.7** (64-bit). 패키지는 `requirements.txt`에 실제 설치 버전으로 고정했다 (pandas 3.0.6, numpy 2.5.3, pyarrow 25.0.1, lightgbm 4.7.0 등).
- 설치 (프로젝트 폴더에서, PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"          # 한글 출력 인코딩 오류 방지
```

- 확인한 하드웨어 (2026-10-22 실측 환경)

| 항목 | 값 |
|---|---|
| 기종 | Samsung 960XGK 노트북 (전원 연결 상태) |
| CPU | Intel Core Ultra 7 155H, 코어 16개 / 논리 프로세서 22개, 최대 3.8 GHz |
| 메모리 | 31.6 GB (학습 중 여유 14 GB 이상 권장) |
| OS | Windows 11 Pro 10.0.26200 |

- 노트북은 **반드시 전원을 연결**한다. 배터리로 돌면 학습이 6~20배 느려진다 (`docs/RUNBOOK.md` 1-0).

### 외부 소스 (10/28 공지 기준)

운영 공지 10/28(외부 소스 이용 안내)은 코드 패키지도 외부 소스로 본다. 우리 코드의 외부 소스는 아래 PyPI 패키지 9개뿐이다 (`requirements.txt`).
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

- 외부 데이터·외부 API·사전학습 모델은 쓰지 않는다. 인터넷 연결이 필요 없다. (→ 10/28 공지 기준 외부 소스는 위 표의 PyPI 공개 패키지뿐)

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

## 3. 실행

### 한 번에 (권장)

```powershell
.venv\Scripts\python.exe src\run_all.py                 # 새 PC: e4ens5_mirror, e4ens5_mirror_dg 생성
.venv\Scripts\python.exe src\run_all.py --dry-run       # 실행할 명령만 보기
.venv\Scripts\python.exe src\run_all.py --with-cs       # 위 2종 + 청천 기준 목표 2종(e4cs5_mirror, e4cs5_mirror_dg), 약 1시간
```

`--with-cs`는 기본 단계(1~4) 뒤에 5) cs `train_final`, 6) cs `make_dg_submission`, 7) cs 두 폴더 검증기 2종을 더 실행하고, SHA256은 4개 폴더를 비교한다. 기본 실행(인자 없음)은 바뀌지 않는다 (`--dry-run` 출력 동일, 2026-10-23 확인).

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

(새 PC에서 단계별로 할 때는 1) 다음에 `config\best_stage1_cfg.json`, `config\composition_mirror.csv`를 `data\processed\`로 복사한다. `run_all.py`는 이 복사를 자동으로 한다.)

- `train_final.py`는 학습 전에 묶음 구성 검사, 평가 구간 가용성 검사(R5), 누출 검사(원천 시각·원천 종류)를 하고, 저장 전에 제출 검사를 한다. 하나라도 실패하면 제출 파일을 만들지 않는다.
- `train_final.py`와 `make_dg_submission.py`는 같은 이름의 출력이 있으면 덮어쓰지 않고 멈춘다.
- `make_dg_submission.py`는 끝에 `check_submission.py`와 `selftest.py`를 실행한다. selftest는 `outputs/submissions/e4ens5_mirror`를 읽으므로 2)를 먼저 해야 한다.
- `make_dg_submission.py`는 `--src` 폴더의 생성 기록(`outputs/submission_log.csv`에 `train_final.py`가 쓴 줄)의 cfg로 원본(E4 또는 cs)을 정하고, 기록이 없으면 만들지 않고 멈춘다. 그래서 `--src` 폴더는 `train_final.py`로 만들어야 한다.
- 이 경로에서는 기상 지점 간 거리를 계산하지 않는다 (`load_forecasts(..., nbr=False)` 기본값). 위경도는 태양 위치 계산과 피처(`lat`, `lon`)에만 쓴다.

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

cs 2종의 원본 해시는 2026-10-23 원래 저장소 `outputs/submissions`의 실제 파일과 같음을 확인했다.

전처리 결과 (`data/processed/`, parquet):

| 파일 | SHA256 |
|---|---|
| `generation.parquet` | `9FE50483840A14C00F3B10DB11A42D2D7AE7301AC50F143395310ED4C8C797FB` |
| `forecast_wa_train.parquet` | `00C2BC9B59D84851B5B6E6419ADA99AF7166FE686D616BA006909ADEC34DF6E7` |
| `forecast_wa_test.parquet` | `5017E5EC36CA664658317311817487EA75417FDF1DAAA6600A9DA4A0525FFCFE` |
| `forecast_wb_train.parquet` | `A6CF2749E121F6108574DC154C99BFC7BF087A6129029600EE3DCD6E4B3AB566` |
| `forecast_wb_test.parquet` | `6A0FE1FA439FA253A234C24CA66AF91935CBFE05E82FB7EED741B30A00D3F0AF` |

예측 합계 (확인용): `e4ens5_mirror` G1 30,391.4 / G2 30,691.1 MWh, `e4ens5_mirror_dg` G1 30,154.7 / G2 30,452.2 MWh,
`e4cs5_mirror` G1 30,373.7 / G2 30,680.1 MWh, `e4cs5_mirror_dg` G1 30,137.2 / G2 30,441.4 MWh.

## 6. 난수 시드

| 위치 | 시드 | 설명 |
|---|---|---|
| `train_final.py --seeds` | **7, 42, 123, 2024, 31337** | LightGBM을 시드마다 학습하고 발전소별 예측의 중앙값을 쓴다 |
| `src/pipeline.py` `LGB_PARAMS` | 기본 `seed=42` (위 시드로 덮어씀) | `deterministic=True`, `force_row_wise=True`, `bagging_fraction=0.8`, `feature_fraction=0.8`, `num_threads=0`(모든 코어), 600라운드, 목적함수 l1 |
| 구성 mirror | `np.random.default_rng(42)` | `mirror_split`의 용량 제약 보정용. 결과는 `config/composition_mirror.csv`로 고정 |
| preprocess, make_dg_submission, 검증기 | 없음 | 난수를 쓰지 않는다 |

스레드 수: `num_threads=0`은 `OMP_NUM_THREADS`를 따른다. 2026-10-24 같은 PC에서 `OMP_NUM_THREADS=4`·`1`로 `run_all`을 다시 돌려도 E4·DG 제출 파일 SHA256이 기대값과 같았다(31분 49초 / 44분 33초, `outputs/report_overnight_20261024.md`). 다른 CPU·OS는 확인하지 않았다.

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
