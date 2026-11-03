# RUNBOOK — 제출·반납 절차

작성 2026-10-07. 명령은 PowerShell 기준, 프로젝트 폴더에서 실행한다.
시간 표시: **(실측)** = 로그에 남은 값, **(추정)** = 실측 기록이 없어 비슷한 실행에서 추정한 값. 처음 실제로 돌릴 때 걸린 시간을 이 문서에 적어 넣는다.

---

## 1. 제출 절차

순서: 학습 → 검사 → 저장 → 기록 → 리더보드 제출 → 리더보드 점수 기록

### 1-0. 시작 전 확인 (1분)

- [ ] 2장 예산표에서 이번 회차 번호와 오늘 남은 횟수(하루 3회) 확인
- [ ] 제출할 설정이 판정 v2의 1) 채택 또는 2) 리더보드 후보인지 확인 (`outputs/rejudge_tiers_v2.csv`, `src/rejudge_tiers.py`의 `tier_v2()`). 기준선(1회차)은 예외
- [ ] **전원 어댑터 연결** (배터리로 돌면 학습이 6~20배 느려짐), 노트북 통풍 확보
- [ ] 새 제출 이름이 겹치지 않는지 확인 (`train_final.py`는 같은 이름 폴더나 `test_pred_sites_<이름>.parquet`이 있으면 학습 전에 멈춤, 종료 코드 2)

```powershell
cd "C:\Users\Administrator\Desktop\OBIC 경진대회"
$env:PYTHONIOENCODING = "utf-8"          # 2026-10-04 콘솔 인코딩 오류 재발 방지
$py = ".venv\Scripts\python.exe"
(Get-CimInstance Win32_Battery).BatteryStatus   # 2 = 전원 연결, 1 = 배터리 사용 중 → 1이면 시작하지 않음
Test-Path outputs\submissions\<이름>              # False 여야 함
git status -sb                                    # 커밋 안 된 코드 변경이 없어야 재현 가능
```

리허설 2026-10-24: R0~R3 통과 (해시 8/8, 검증기 8/8 종료 코드 0, selftest 61/61, 예측 합계·설비용량 일치, log_leaderboard 1~4회차 기록·중복 거부·정정 메모 확인). selftest 제외 약 10초, selftest 약 2분. R4 포털 확인은 남음. (→ 2026-10-24 확인: 리더보드·제출하기 탭 비공개, 일정에 따라 순차 공개. 11/02 10:00 첫 업로드 전 제출 화면 안내 확인·캡처)

### 1-1. 학습 (전처리 + 전체 기간 재학습 + 평가 구간 예측)

전처리는 `data/processed/`가 비었거나 `preprocess.py`를 고쳤을 때만 다시 돌린다.

```powershell
& $py src\preprocess.py                   # 약 1~2분 (추정)

$t0 = Get-Date
& $py src\train_final.py --name <이름> `
    --composition data\processed\composition_mirror.csv `
    --seeds 7,42,123,2024,31337 `
    --local-s <검증 S 또는 NA>
"종료 코드 $LASTEXITCODE, 소요 {0:hh\:mm\:ss}" -f ((Get-Date) - $t0)
```

- 예상 시간: 시드 5개 **약 25분 (실측)**. 근거: 2026-10-06 `e4ens5_mirror_check` 5시드 전체 재학습이 14:54~15:19에 끝났다 (전원 연결).
  발열이 심하거나 다른 프로그램이 돌면 더 걸린다. 배터리로 돌면 수 시간까지 늘어난다.
- `train_final.py`가 자동으로 하는 일: 묶음 구성 검사(실패하면 학습 안 함), 학습 전 평가 구간 가용성 검사(실패하면 학습 안 함, 보고서 `outputs/availability_report.csv`), 누출 검사, 저장 전 제출 검사, `submission_log.csv`에 "생성만(미제출)" 한 줄 기록.

| 제출 대상 | 생성 방법 |
|---|---|
| `e4ens5_mirror` | **이미 생성됨 (2026-10-05). 다시 학습하지 않는다.** 재현 확인용 `e4ens5_mirror_check`와 SHA256이 같음 (forecast `E962C6AD12658E4B…`, composition `CE8A2F446EFE936A…`, 2026-10-07 확인). 1-2 검사부터 시작 |
| `e4ab_comb_mirror` | **이미 생성됨 (2026-10-07, `src/train_final_ab.py`, 커밋 625a24a).** A′·B′ 전용 모델(빈 행 제외 규칙, 시드 5개 중앙값)을 학습해 `0.5·E4 + 0.25·A′ + 0.25·B′`로 결합한다. E4 부분은 `e4ens5_mirror` 예측을 재사용한다. 전체 45분 45초 (실측, `outputs/e4ab_comb_mirror_run.log`). SHA256 forecast `C0927438DCA27E2C…`, composition `CE8A2F446EFE936A…`. 같은 이름의 출력이 있으면 시작하지 않는다. 판정 v2 차이 없음(유지) → 2장 계획에서 제외(예비 보관). ⚠ 평가 구간 가용성 동적 검사는 연결되지 않음 (원천 종류 정적 검사만 적용, 파일 생성은 그 검사 도입 전) |
| `e4ens5_mirror_dg` | **이미 생성됨 (2026-10-11, `src/make_dg_submission.py`, 커밋 ac05abe). 학습 없음.** `e4ens5_mirror` 예측에 [DG] 후처리 `× (1 + s(t − t̄))`만 곱한다. s = −0.510 %/년 (학습 구간 ts ≤ TRAIN_END 전체, 기울기 대상 208곳, 기준 b), t̄ = 2024-05-23, 평가 구간 보정률 평균 −0.777% (시작 −0.522%, 끝 −1.031%). 예측 합계 61,082.4 → 60,607.0 MWh (−0.778%). SHA256 forecast `0DE387AB975ECBF4…`, composition `CE8A2F446EFE936A…` (`e4ens5_mirror`와 같음). check_submission 통과, selftest 56/56. 같은 이름의 출력이 있으면 s·t̄를 계산하지 않고 멈춘다. [DG] 판정 v2 리더보드 후보 (CAP) |
| `e4cs5_mirror` | **이미 생성됨 (2026-10-23, `src/train_final.py --cfg config/cs_cfg.json`).** 청천 기준 비율 목표: `config/cs_cfg.json` = `best_stage1_cfg.json`의 cfg에 `"target": "cs"`만 추가 (코드 `pipeline.train_predict`, 커밋 d27f4c3). 시드 5개(7, 42, 123, 2024, 31337) 중앙값, 구성 mirror. 사전 점검 전원 연결·selftest 61/61·E4 fold1 57.140587M(차이 +0.000원). 학습 27분 16초 (실측, `outputs/e4cs5_mirror_run.log`), 가용성 검사 84개 OK. SHA256 forecast `87CECF396855A091…`, composition `CE8A2F446EFE936A…`. 예측 합계 61,053.8 MWh (`e4ens5_mirror` 61,082.4 대비 −0.047%). check_submission·official_validator 종료 코드 0 (`outputs/e4cs5_mirror_check.log`). 판정: 청천 기준 목표 판정 v2 리더보드 후보 (CAP, A −1.85M, `outputs/report_cstarget_20261023.md`). 검증 S (cv3cstgt fold3): S1 7,298,635,543, S2 7,298,987,119 |
| `e4cs5_mirror_dg` | **이미 생성됨 (2026-10-23, `src/make_dg_submission.py --src e4cs5_mirror --name e4cs5_mirror_dg`). 학습 없음.** `e4cs5_mirror` 예측 × (1 + s(t − t̄)). s = −0.510 %/년 (기울기 대상 208곳, 기준 b), t̄ = 4.392년 (2024-05-23) → `e4ens5_mirror_dg`와 같음 (학습 구간만으로 계산). 평가 구간 보정률 평균 −0.777% (시작 −0.522%, 끝 −1.031%). 예측 합계 61,053.8 → 60,578.6 MWh (−0.778%, `e4ens5_mirror_dg` 60,607.0 대비 −0.047%). SHA256 forecast `905991F521ACFE53…`, composition `CE8A2F446EFE936A…`. check_submission·official_validator 종료 코드 0, selftest 61/61 (`outputs/e4cs5_mirror_dg_run.log`, `_check.log`). 판정: cs+DG − cs 단독 판정 v2 리더보드 후보 (fold2·3, CAP, A −1.20M, `outputs/report_csdg_20261023.md`). 검증 S (cv3csdg fold3): S1 7,300,731,368, S2 7,301,168,842. ⚠ submission_log의 이 행 local_S·"E4 =" 문구는 `make_dg_submission.py` 고정 문구라 E4+DG(cv3dg) 값이 적혀 있음 → 이 칸의 값을 쓴다. 2026-10-23 submission_log에 정정 메모 행 추가, `log_leaderboard.py`가 정정 메모 값을 자동으로 사용(`[정정 메모 값 사용]` 표시) |
| 이후 실험 | 판정을 통과한 설정을 시드 5개로 생성 |

### 1-2. 검사 (1분 이내)

```powershell
& $py src\check_submission.py outputs\submissions\<이름>   # "[OK] 검사 통과" 여야 함
& $py tools\official_validator.py --composition outputs\submissions\<이름>\composition.csv `
    --forecast outputs\submissions\<이름>\forecast.csv --data data\raw   # "[통과]" 여야 함
"종료 코드 $LASTEXITCODE"                                   # 0 이어야 함
& $py src\selftest.py                                       # 검사기가 일부러 넣은 오류를 잡는지 확인. 몇 분 이내 (추정)
```

- **제출 전 `validate_submission()`(`check_submission.py`)과 `tools/official_validator.py`(`--data data/raw`) 둘 다 통과(종료 코드 0)해야 제출한다.** 공식 검증기는 운영측 10/22 공지 배포본이며 고치지 않는다 (`tools/README_official_validator.md`).
- `check_submission` 확인 항목: composition 254행, forecast 17,521행(헤더 포함), 타임존 표기, 묶음 설비용량 20,000 kW 이상, 예측값 0 이상.
- 출력된 "묶음 설비용량"과 "예측 합계(MWh)"를 이전 제출과 비교한다. 크게 다르면 제출하지 않고 원인부터 찾는다.
- 10/28 공지 7번 확인 목록 8개 — 운영 후보 4개는 외부 소스가 패키지뿐이라 REPRODUCE 1장 표로 확인 (목록: `docs/INQUIRY_20261011.md` 끝 절).

### 1-3. 저장 (1분)

`outputs/submissions/`는 git에 올라가지 않으므로, 실제로 제출한 파일이 무엇인지 해시로 남긴다. 제출 후에는 이 폴더를 수정하지 않는다.

```powershell
Get-FileHash outputs\submissions\<이름>\*.csv -Algorithm SHA256 |
  ForEach-Object { "{0}  {1}" -f $_.Hash.Substring(0,16), (Split-Path $_.Path -Leaf) }
```

### 1-4. 기록 — submission_log.csv (1분)

- `train_final.py`가 쓴 줄이 있는지 확인한다 (`check` 열이 `통과`, `local_S` 값이 맞는지).
- 이미 만든 파일을 다시 제출할 때(예: `e4ens5_mirror`)는 생성 기록이 이미 있으므로 새 줄을 넣지 않는다.
- 실패한 줄도 지우지 않는다 (기록 보존).

### 1-5. 리더보드 제출 (5분)

1. 대회 페이지에서 오늘 제출 횟수를 확인한다.
2. `composition.csv`와 `forecast.csv`를 업로드한다 (업로드 형식은 대회 페이지 안내를 따름).
3. 결과 화면을 캡처한다 (점수, 제출 시각, 회차).

zip 제출이면 제출 폴더 밖에 만든다: `Compress-Archive -Path <폴더>\composition.csv, <폴더>\forecast.csv -DestinationPath $env:TEMP\<이름>.zip` (제출 폴더는 수정하지 않음)

### 1-6. 리더보드 점수 기록 (2분)

`src/log_leaderboard.py`로 `outputs/submission_log.csv` 맨 아래에 한 줄을 추가한다 (기존 행은 고치지 않음). 손으로 편집하지 않는다. **엑셀로 열어 저장하지 않는다** (인코딩과 따옴표가 깨짐).

```powershell
# 리더보드에 S만 표시될 때 (2026-11-02 화면 확인 기준)
& $py src\log_leaderboard.py --round <n> --name <이름> --lb-s <리더보드 S> --submitted-at "2026-11-02 14:28"

# W, 절대오차 합, 정규화 점수가 표시되면 선택 인자로 함께 적는다
& $py src\log_leaderboard.py --round <n> --name <이름> --lb-s <리더보드 S> --submitted-at "2026-11-02 14:28" `
    --lb-w <리더보드 W> --lb-ae <절대오차 합 kWh> --lb-norm <정규화 점수>
```

- 제출 폴더의 forecast·composition SHA256을 자동으로 계산해 적는다. `local_S`는 같은 폴더의 생성 기록에서 가져온다.
- `--lb-s`는 필수다. `--lb-w`, `--lb-ae`, `--lb-norm`은 선택이고, 생략하면 "미표시"로 적는다. `--lb-w`를 주면 리더보드 W ÷ 10(로컬 단위 W)도 함께 적는다.
- 같은 폴더에 check 열이 "정정 메모"인 행이 있으면 가장 마지막 정정 메모의 `local_S`를 쓰고 출력에 `[정정 메모 값 사용]`을 표시한다 (예: `e4cs5_mirror_dg`, 2026-10-23 정정 → cv3csdg 값).
- 같은 회차가 이미 있거나, 회차가 1~20 밖이거나, 제출 폴더가 없거나, 시각 형식이 틀리거나, `--lb-s`가 없으면 쓰지 않고 멈춘다.
- 시험할 때는 `--log <임시 파일>`로만 실행한다.

기록 예 (실제 형식, SHA256은 앞부분만 적음):

S만 있을 때 (1회차 실제 기록):

```csv
2026-11-02,outputs/submissions/e4ens5_mirror/,"리더보드 제출 #1/20 | 제출 2026-11-02 14:28 KST | 리더보드 S 6,440,859,048 | 리더보드 W 미표시 | 절대오차 합 미표시 | 정규화 점수 미표시 | forecast SHA256 E962C6AD12658E4B… | composition SHA256 CE8A2F446EFE936A…",NA(시드3 앙상블 fold3 S=7295631623),제출 완료
```

선택 항목까지 있을 때:

```csv
2026-11-02,outputs/submissions/e4ens5_mirror/,"리더보드 제출 #1/20 | 제출 2026-11-02 11:05 KST | 리더보드 S … | 리더보드 W … (로컬 단위 W÷10 = …) | 절대오차 합 … kWh | 정규화 점수 … | forecast SHA256 E962C6AD12658E4B… | composition SHA256 CE8A2F446EFE936A…",NA(시드3 앙상블 fold3 S=7295631623),제출 완료
```

이어서 2장 예산표의 "상태" 열을 갱신하고 커밋한다.

```powershell
git add outputs\submission_log.csv outputs\selftest_log.csv docs\RUNBOOK.md   # selftest_log: 1-2의 selftest가 결과를 덧붙임
git commit -m "리더보드 제출 #<n>: <이름>, 점수 <점수>"
git push   # Claude Code에서는 GitHub 인증 창을 못 띄워 실패(2026-10-24 확인) → 사용자가 터미널에서 직접.
           # 로그인 창이 뜨면 거기서 로그인. 끝나면 git status -sb에 [ahead] 없는지 확인
```

### 1-7. 실패했을 때

| 증상 | 할 일 |
|---|---|
| `[중단] 같은 이름의 출력이 이미 있음` (종료 코드 2) | 기존 폴더·파일은 그대로 둔다 (지우지 않는다). 새 이름으로 다시 실행한다. |
| `묶음 구성 검사 실패 → 학습하지 않음` | `--composition` 파일 경로를 확인한다. 열은 `site_id,group`, 253곳 전부, 각 묶음 20,000 kW 이상이어야 한다. |
| 누출 검사 오류 (`assert_no_leak`) | **즉시 중단한다. 우회하거나 끄지 않는다 (실격 사유).** 새로 넣은 피처의 원천 시각이 `leakcheck.py`에 등록돼 있는지, 17:00 이후 값이 없는지 확인한다. |
| `평가 구간 가용성 검사 실패 → 학습하지 않음` | 우회하거나 임계값을 바꾸지 않는다. F2면 새 피처의 원천 종류 등록(`pipeline.site_kind` 또는 `cfg["extra_kind"]`)을 확인한다. F3면 평가 구간에서 만들 수 없는 피처이므로 뺀다. F1이면 학습·추론 피처 생성 경로가 다른 것이므로 코드를 확인한다. |
| 폴더에 `submission_FAILED.csv`만 생김 | 저장 전 검사에 실패한 것이다. 이 파일의 오류 표시 행을 보고 원인을 고친 뒤 **새 이름**으로 다시 생성한다. 로그의 "실패" 줄은 그대로 둔다. |
| `check_submission` 실패 (행 수·타임존) | 손으로 고치지 않는다. 코드를 고쳐 다시 생성한다. |
| `UnicodeEncodeError` 같은 콘솔 오류 | `$env:PYTHONIOENCODING = "utf-8"` 설정 후 다시 실행한다. |
| 학습이 예상보다 2배 넘게 느림 | `BatteryStatus`를 확인한다(1이면 배터리). 어댑터를 연결하고 다른 프로그램을 끈다. 노트북이 뜨거우면 받침대나 통풍을 확보한다. |
| 메모리 부족 | 다른 프로그램(브라우저 등)을 끄고 다시 실행한다. 이미 끝난 시드를 이어서 돌리는 기능은 없다. |
| 업로드 거부 (형식 오류) | 횟수가 차감됐는지 확인하고 기록한다. `check_submission`을 다시 돌리고, 원인을 찾기 전에는 다시 올리지 않는다. |
| 잘못된 파일을 제출함 | 로그에 "실수"로 기록한다. 바로 다시 올리지 않는다. 다시 낼 때는 5~17회 예비에서 먼저 쓰고, 18~20회는 마지막 날용으로 남긴다 (2장). |
| 리더보드 점수가 예상과 크게 다름 | 해시로 제출한 파일이 맞는지, 구성 파일이 맞는지 확인한다. 리더보드 점수에 맞춰 설정을 고치지 않는다 (공개 점수 과적합 방지). 모델 비교는 로컬 S 기준이다. |

---

## 2. 리더보드 제출 예산표 — 1~4회차 순서 확정 (2026-10-23) (→ 1~5회차 제출 완료, 2026-11-03)

총 20회, 하루 3회. 대회 기간은 11/02 10:00 ~ 11/13(금) 23:59:59. 기간 중 하루 3회씩 쓰면 최대 36회이므로 실제 한도는 총 20회다.

- 단위 메모: **리더보드 W = 로컬 W × 10.** 설명회의 W 정의에는 0.10이 없고(S = 상수 − 0.10 × W), 로컬 W(`src/scoring.py`)는 0.10을 포함한다 [공식, 설명회 10/12 "목적함수"]. 로컬 W와 비교할 때는 리더보드 W를 10으로 나눈다.

| 회차 | 대상 | 조건·목적 | 예정일(안) | 상태 |
|---|---|---|---|---|
| 1 | `e4ens5_mirror` | 기준선 (cs 없음 · DG 없음). 리더보드 점수는 평가 구간 기준이라 로컬 W(과거 3구간)와 같은 값이 아님. 이후 제출과 비교하는 기준으로 씀 | 11/02 | 제출 완료 (S 6,440,859,048) |
| 2 | `e4cs5_mirror` | 청천 기준 목표 효과 (cs 있음 · DG 없음). 1회차 기준선과 비교. 판정 v2 리더보드 후보 (A −1.85M) | 11/02 | 제출 완료 (S 6,441,410,209) |
| 3 | `e4cs5_mirror_dg` | 로컬 최고 후보 (cs 있음 · DG 있음). 2회차 cs 단독과 비교. cs 단독 대비 판정 v2 리더보드 후보 (fold2·3, A −1.20M) | 11/02 | 제출 완료 (S 6,444,432,399) |
| 4 | `e4ens5_mirror_dg` | DG 단독 효과 (cs 없음 · DG 있음). 1회차 기준선과 비교 → 2×2 비교 완성. [DG] 판정 v2 리더보드 후보 (fold2·3, A −1.77M) | 11/03 | 대기 (→ 제출 완료 2026-11-03 12:41, S 6,443,923,735) |
| 5 | `e4csfx5_mirror_dg` | cs+F1+DG. [FX] 판정 v2 채택 조건 충족 → [CAP]으로 리더보드 후보 (fold2·3, A −7.121M). 3회차와 비교 ([FX-LB]). 제출 전 점검 통과 (`src/diag_fx_gap.py`, 0.814배) | 11/03 | 제출 완료 2026-11-03 12:44 (S 6,448,423,368) |
| 6 (예정) (→ 제출 완료) | `e4csfxg5_mirror_dg` | cs+F1+G1+DG. [GFS] 판정 v2 채택 조건 충족 → [CAP]으로 리더보드 후보 (fold2·3, A −7.138M). [GFS-SUB] 모두 통과 (차이 크기 0.866배). 5회차와 비교 ([GFS-LB]). SHA256 forecast `BAC0FFF0EC5FA962…`, composition `CE8A2F446EFE936A…`. **제출 전 REPRODUCE에 GFS 출처·절차·해시 기록 필요 (10/28 공지 ⑧)** (→ 2026-11-03 기록 시각: 작업 트리 저장 18:08:36, 제출 19:03, 커밋 `2c625d5` 19:19:11. 커밋이 제출보다 16분 늦었다) | 사용자 결정 (→ 11/03) | 생성만(미제출, 2026-11-03 17:57) (→ 제출 완료 2026-11-03 19:03, S 6,454,669,672) |
| 7 (예정) | `e4csfxgr5_mirror_dg` | cs+F1+G1+G2+DG. [G2] 판정 v2 채택 조건 충족 → [CAP]으로 리더보드 후보 (fold2·3, A −5.582M). [G2-SUB] 1~6 통과 (차이 크기 0.917배). **7번(REPRODUCE 커밋)은 아직 미충족, 제출 전 필요.** 6회차와 비교 ([G2-LB]). SHA256 forecast `36810B43013421C4…`, composition `CE8A2F446EFE936A…` | 11/04 사용자 제출 | 생성만(미제출, 2026-11-03 21:06) |
| 5~17 (→ 5회차 사용, 남은 예비 6~17) (→ 6회차 사용, 남은 예비 7~17) | 예비 | 새 후보가 판정 v2의 1) 채택 또는 2) 리더보드 후보를 통과할 때만 쓴다. 시드 5개로 생성 | 11/03~11/12 | — |
| 18~20 | 예비 | 마지막 날 예비 (최종 결정, 실수 대비) | 11/13 | — |
| — | `e4ab_comb_mirror` | A·B 결합: v2에서 차이 없음 → 계획에서 제외, 파일은 예비 보관 | — | 제외 (예비 보관) |

- 메모: 4개는 cs 유무 × DG 유무의 2×2. 리더보드 점수를 보고 s·t̄·설정을 다시 고치지 않는다. 순위는 팀별 최고점이라 후보 제출로 인한 손해는 없음.
- 4회차까지 점수가 모이면 CLAUDE.md 전략 절 [LB] 리더보드 2×2 해석(2026-10-24 실행 전 고정)으로 판정한다 (차이 없음 = 1회차 W의 0.5% 미만).
- [LB0] 1회차 이상 기준 (2026-11-02 04:30 실행 전 고정, 점수 확인 전): 1회차 e4ens5_mirror의 정규화 점수가 0 이하이면 2·3회차를 멈추고 해시·파일·구성·형식부터 진단한다. 0 초과면 계획대로 진행. 점수를 보고 설정을 고치지 않는다.
  - 메모: 정규화 점수가 표시되지 않아 [LB0]은 해시 일치와 S가 상위권과 0.4% 이내인 것으로 대신 판단해 2·3회차를 진행함 (2026-11-02).
- [LB-sub] (4회차 제출 전 고정) 1회차 W가 리더보드에 표시되지 않아, 차이 판정 기준을 E4 fold3 로컬 W(S1·S2 평균 202,545,288원)의 0.5% = 1,012,726원으로 대체한다. 리더보드 S 차이 = 로컬 단위 W 차이이므로 S 차이에 직접 적용한다. 1~3회차 점수를 본 뒤(2026-11-02) 정한 규칙이다. 참고: 기준 W가 1.10억~6.04억 원 사이면 (cs−E4)와 (cs+DG−cs) 두 차이의 분류는 바뀌지 않는다. (→ 정확히는 110,232,200원 초과 ~ 604,438,000원 이하) 부호: S 증가 = W 감소 = 개선, S 감소 = 악화.
- [FX-SUB] (2026-11-02 19:53 F1 제출 파일 생성·제출 전 고정) F1 제출 파일(이름 e4csfx5_mirror_dg: cs 타깃 + F1 피처 151개 + [DG-final]의 s·t̄, 시드 5개 중앙값, mirror)은 check_submission·official_validator 종료 코드 0, 연간 예측 합계가 e4cs5_mirror_dg(60,578.6 MWh) 대비 ±3% 이내, 묶음별 시간대 합계의 최댓값 시각이 ts 11~14시, ts 21~5시 예측 합계 0을 모두 만족해야 제출한다. 하나라도 어긋나면 제출하지 않고 원인을 찾는다.
- [FX-LB] (2026-11-02 19:53 F1 제출 파일 생성·제출 전 고정) F1 제출은 3회차 e4cs5_mirror_dg(S 6,444,432,399)와 비교한다. S 차이 ≥ +1,012,726원이면 개선, ≤ −1,012,726원이면 악화, 그 사이면 차이 없음([LB-sub] 기준). 개선이면 운영 모델 교체를 사용자와 검토하고, 그 외에는 유지한다. 리더보드 점수를 보고 피처·설정을 고치지 않는다.
- [결과 2026-11-03] [LB] 2×2 (기준 ±1,012,726원): cs 차이 없음(+551,161 / +508,664), DG 개선(+3,064,687 / +3,022,190) → E4 유지. [FX-LB]: 5회차 − 3회차 = +3,990,969 → 개선 → 사용자 결정으로 운영 모델 교체.
- **운영 모델 (2026-11-03부터): `e4csfx5_mirror_dg` (cs+F1+DG).** 6회차 이후 새 후보의 기준선이다. 리더보드 최고점 제출과도 같은 파일이다. F1 경로는 `run_all`·REPRODUCE에 아직 없어 11/23 전에 추가해야 한다. (→ **2026-11-03 6회차 뒤 운영 모델: `e4csfxg5_mirror_dg` (cs+F1+G1+DG).** 7회차 이후 새 후보의 기준선이고 리더보드 최고점 제출과도 같은 파일이다. F1 경로는 `run_all --with-fx`와 REPRODUCE에 들어갔으나(커밋 `2c625d5`) 재현 실행 전이다. G1은 REPRODUCE에 손 실행 절차만 있고 `run_all` 경로·GFS 다운로드 단계가 없으며, 다시 만들어 해시를 대조한 적이 없어 11/23 전에 추가·재현해야 한다) (→ 2026-11-03 `run_all --with-gfs` 추가, 커밋 `268a537`. `--dry-run`까지만 확인했고 F1·G1 재현 실행은 아직 안 함)
- 남은 횟수 (2026-11-03 기록 기준): 5/20 사용, 15회 남음. 11/03은 2회 사용해 그날 1회 남음. (→ 6회차 뒤: 6/20 사용, 14회 남음. 11/03은 3회를 모두 써서 7회차는 11/04부터 가능)
- [GFS] GFS 피처 판정 (2026-11-03 13:55 실행 전 고정, 결과 확인 전): 후보는 G1 하나뿐이다. 피처 목록과 계산 순서는 이 규칙을 추가한 커밋의 docs/PLAN_gfs_20261103.md 9-2·9-3 그대로이며 결과를 본 뒤 바꾸지 않는다. G1 = F1 + GFS 6개(gfs_sw, gfs_sw_lead1, gfs_sw_day, gfs_sw_dmax, gfs_sw_dmin, gfs_kt), 피처 157개. 모든 값은 한 시각에 모든 발전소가 같고, 발전소 좌표나 발전소별 청천값을 쓰지 않는다. 원천 시각 −665분(전날 12:55 KST, NCEP 생산 시각표의 최근 30일 평균이 근거), 원천 종류 external_gfs(gfs_kt는 solar_calc 추가). 실행 2021-03-23 전 대상일과 늦은 실행 4일의 대상일은 NaN, ts 20의 ts+1은 NaN(f036 받지 않음), 청천 비율은 ts별 gfs_kt 하나. 실행은 사용자 승인을 받았다.
  - 후보 = F1과 같은 설정(하이퍼파라미터·가중치·학습 행·구성 mirror·시드 세트 S1·S2 동일)에 피처만 추가해 fold2·3을 학습하고, 세트 안 시드 3개의 발전소별 중앙값 → mirror 묶음 합 × (1 + s(t − t̄)), 0 미만은 0. s·t̄는 cv3_dg.slope_s·t_bar (cv3fx와 같은 값).
  - 기준 = F1+DG (cv3fx 저장 예측 재사용, 로그 cv3fx:F1:<세트>:<fold>와 1원 이내, 다르면 중단). ΔW = 후보 − 기준, 같은 세트·fold끼리.
  - 판정 = 판정 v2 (rejudge_tiers.v2_stats(folds=[fold2, fold3])·tier_v2), 시드 세트 S1·S2. [CAP]에 따라 최고 판정은 리더보드 후보이고, 운영 모델은 바꾸지 않는다 ([GFS-LB]를 따른다). (→ 2026-11-03 [GFS-LB] 결과로 교체함)
  - 사전 확인 (하나라도 실패하면 학습하지 않는다): 다른 세션의 학습이 없음(세션 목록과 사용자 확인), 전원 연결, selftest 전체 일치, E4 시드 42 fold1 재현 (로그 cv3:E4:mirror:fold1), manifest.csv SHA256 일치 (55449808E53C1A519128B6B0F99D3A8BF1580E6A40A60E10F426EEF14B779673), 결측 위치가 설계와 정확히 같음, 누출 검사(새 열 원천 시각 −665 ≤ −420, 원천 종류 허용), 평가 구간 동적 검사(실패 코드 F1~F4 없음, F4 = 외부 자료가 같은 시각에 발전소마다 다름). 경고 W1~W4는 벌금 W를 계산하기 전에 보고한다.
  - 참고 출력 (판정에 안 씀): fold3 대상일 2025-01-01~2025-05-31의 두 세트 평균 ΔW, 시간대별 ΔW, 학습 시간, GFS 6개의 gain 비중.
  - 메모: 실행 전 예상은 차이 없음(유지). 근거는 F1이 이미 예보 A·B의 운량·습도 등 표현을 넣었고, 사각형 평균 하나는 발전소별 차이를 담지 못한다는 점이다. 단 F1에도 같은 예상을 적었는데 A −7.121백만 원으로 빗나갔다. 평가 구간에 GFS v16.4.0이 시행됐는지 확인하지 못했고, 시행됐다면 fold2·3에 없는 변화라 로컬 판정이 보지 못한다. 이 설계는 F1 판정 결과와 리더보드 1~5회차 점수를 본 뒤 세웠다.
- [GFS-SUB] (2026-11-03 13:55 G1 제출 파일 생성·제출 전 고정) G1 제출 파일(이름 e4csfxg5_mirror_dg: cs 타깃 + 피처 157개 + [DG-final]의 s·t̄, 시드 5개 중앙값, mirror)은 check_submission·official_validator 종료 코드 0, 연간 예측 합계가 e4csfx5_mirror_dg(60,540.4 MWh) 대비 ±3% 이내, 묶음별 시간대 합계의 최댓값 시각이 ts 11~14시, ts 21~5시 예측 합계 0, 차이 크기 점검 통과를 모두 만족해야 제출한다. 차이 크기 점검은 src/diag_fx_gap.py와 같은 계산이다: (묶음, ts) 행 |G1+DG − F1+DG| 평균 ÷ F1+DG 평균을 (1) fold3 검증 예측의 S1 값과 S2 값의 평균, (2) 평가 구간 e4csfxg5_mirror_dg vs e4csfx5_mirror_dg에서 계산해 (2)÷(1)이 0.5~2배이면 통과. 하나라도 어긋나면 제출하지 않고 원인을 찾는다.
- [GFS-LB] (2026-11-03 13:55 G1 제출 파일 생성·제출 전 고정) G1 제출은 5회차 e4csfx5_mirror_dg(S 6,448,423,368)와 비교한다. S 차이 ≥ +1,012,726원이면 개선, ≤ −1,012,726원이면 악화, 그 사이면 차이 없음([LB-sub] 기준). 개선이면 운영 모델 교체를 사용자와 검토하고, 그 외에는 유지한다. 리더보드 점수를 보고 피처·설정을 고치지 않는다.
- [결과 2026-11-03] [GFS-LB]: 6회차 − 5회차 = +6,246,304 (기준 1,012,726) → 개선 → 사용자 결정으로 운영 모델을 `e4csfxg5_mirror_dg`(cs+F1+G1+DG)로 교체. 로컬 A −7.138M 대비 실전 비율 약 0.87.
- [G2] GFS 권역 피처 판정 (2026-11-03 19:34 실행 전 고정, 결과 확인 전): 후보는 G2 하나뿐이다. 권역 표·피처 목록·계산 순서는 이 규칙을 추가한 커밋의 docs/PLAN_gfs_20261103.md 10-2·10-3 그대로이며 결과를 본 뒤 바꾸지 않는다. G2 = G1 + 권역 청천 비율 6개(gfs_kt_sudo, gfs_kt_gangwon, gfs_kt_chungcheong, gfs_kt_honam, gfs_kt_yeongnam, gfs_kt_jeju), 피처 163개. 권역 경계는 행정구역 지리로만 정했고 발전소 분포를 보고 바꾸지 않는다. 모든 값은 한 시각에 모든 발전소가 같고(권역마다 별도 열), 발전소 좌표나 발전소별 청천값을 쓰지 않으며, 발전소별로 권역을 고르는 코드·피처를 만들지 않는다. 원천 시각 −665분, 원천 종류 external_gfs·solar_calc. NaN 위치는 gfs_kt와 같다. 실행은 사용자 승인을 받았다.
  - 허용 근거: [공식, 게시판 공개 질문 답변 11/03] 질문 "권역(수도권·충청·호남·영남·강원) 평균을 각각 별도 열로, 모든 발전소에 같은 값, 모델은 제공된 위경도 feature와 함께 학습" → 답변 "미리 정한 몇 개 권역의 평균을 별도 열로 만들어 모든 발전소에 똑같이 넣는 것도 허용, 발전소마다 권역을 골라 붙이지 않으면 됨. 제공된 위경도를 모델 입력으로 함께 쓰는 것은 됨" (사용자 전달 문구, docs/INQUIRY_20261011.md). 질문 예시는 5권역이고 G2는 제주를 더한 6권역이다(발전소 유무를 보지 않기 위해 넣음).
  - 후보 = G1과 같은 설정(하이퍼파라미터·가중치·학습 행·구성 mirror·시드 세트 S1·S2 동일)에 피처만 추가해 fold2·3을 학습하고, 세트 안 시드 3개의 발전소별 중앙값 → mirror 묶음 합 × (1 + s(t − t̄)), 0 미만은 0. s·t̄는 cv3_dg.slope_s·t_bar (cv3gfs와 같은 값).
  - 기준 = G1+DG (cv3gfs 저장 예측 재사용, 로그 cv3gfs:G1:<세트>:<fold>와 1원 이내, 다르면 중단). ΔW = 후보 − 기준, 같은 세트·fold끼리.
  - 판정 = 판정 v2 (rejudge_tiers.v2_stats(folds=[fold2, fold3])·tier_v2), 시드 세트 S1·S2. [CAP]에 따라 최고 판정은 리더보드 후보이고, 운영 모델은 바꾸지 않는다 ([G2-LB]를 따른다).
  - 사전 확인 (하나라도 실패하면 학습하지 않는다): 다른 세션의 학습이 없음(세션 목록과 사용자 확인), 전원 연결, selftest 전체 일치, E4 시드 42 fold1 재현 (로그 cv3:E4:mirror:fold1), manifest.csv SHA256 일치, 권역 표 점검(겹침 없음, 점 수 합 257, 시·도청 소재지 17곳 일치), 결측 위치가 gfs_kt와 정확히 같음, 누출 검사(새 열 원천 시각 −665 ≤ −420, 원천 종류 허용), 평가 구간 동적 검사(실패 코드 F1~F4 없음). 경고 W1~W4는 벌금 W를 계산하기 전에 보고한다.
  - 참고 출력 (판정에 안 씀): fold3 대상일 2025-01-01~2025-05-31의 두 세트 평균 ΔW, 시간대별 ΔW, 학습 시간, 권역 6개의 gain 비중과 G1 6개 gain 변화, 권역 열끼리와 gfs_kt와의 상관(학습 구간).
  - 메모: 실행 전 예상은 차이 없음(유지). 근거는 W가 묶음 단위이고 묶음은 여러 권역의 발전소를 합친 값이라, 권역 차이의 일부가 묶음 합에서 상쇄된다는 점이다. 단 F1·G1에도 같은 예상을 적었는데 A −7.121·−7.138백만 원으로 빗나갔다. 평가 구간의 GFS v16.4.0 시행 여부는 여전히 확인하지 못했다. 이 설계는 G1 판정 결과와 리더보드 1~6회차 점수를 본 뒤 세웠다.
- [G2-SUB] (2026-11-03 19:34 G2 제출 파일 생성·제출 전 고정) G2 제출 파일(이름 e4csfxgr5_mirror_dg: cs 타깃 + 피처 163개 + [DG-final]의 s·t̄, 시드 5개 중앙값, mirror)은 check_submission·official_validator 종료 코드 0, 연간 예측 합계가 e4csfxg5_mirror_dg(60,245.9 MWh) 대비 ±3% 이내, 묶음별 시간대 합계의 최댓값 시각이 ts 11~14시, ts 21~5시 예측 합계 0, 차이 크기 점검 통과, G2 권역 표·절차·파일 해시를 적은 REPRODUCE가 제출 전에 커밋돼 있음을 모두 만족해야 제출한다. 차이 크기 점검은 src/diag_fx_gap.py와 같은 계산이다: (묶음, ts) 행 |G2+DG − G1+DG| 평균 ÷ G1+DG 평균을 (1) fold3 검증 예측의 S1 값과 S2 값의 평균, (2) 평가 구간 e4csfxgr5_mirror_dg vs e4csfxg5_mirror_dg에서 계산해 (2)÷(1)이 0.5~2배이면 통과. 하나라도 어긋나면 제출하지 않고 원인을 찾는다.
- [G2-LB] (2026-11-03 19:34 G2 제출 파일 생성·제출 전 고정) G2 제출은 6회차 e4csfxg5_mirror_dg(S 6,454,669,672)와 비교한다. S 차이 ≥ +1,012,726원이면 개선, ≤ −1,012,726원이면 악화, 그 사이면 차이 없음([LB-sub] 기준). 개선이면 운영 모델 교체를 사용자와 검토하고, 그 외에는 유지한다. 리더보드 점수를 보고 피처·설정을 고치지 않는다.
- 4회차를 11/03으로 두는 이유: 제출은 하루 3회 제한이고 KST 00:00에 초기화된다 [공식, 설명회 10/12 "무효 조건과 제출 횟수"]. 11/02(10:00 시작)에 1~3회차로 3회를 다 쓰므로, 4회차는 다음 날 11/03에 낸다.
- 5~17회는 다 쓰지 않아도 된다. 새 후보가 없으면 남겨 둔다.
- 확정 전에 대회 문제정의서·안내에서 확인할 것:
  - 설명회(10/12) 슬라이드로 일부 확인, 상세 `docs/BRIEFING_20261012.md`. 남은 항목은 대회 게시판으로 문의 (`docs/INQUIRY_20261011.md` 4번) (→ 10/26 1:1 문의 답변으로 해결)
  - [x] 순위 지표: 정산금 S 내림차순 [공식, 대회 웹사이트 개요]. 리더보드에는 S·W·절대오차 합계·정규화 점수가 함께 표시됨 (→ 정정: 리더보드·제출 내역에는 S, 성공 제출 횟수, 제출일만 표시된다. W, 절대오차 합, 정규화 점수는 표시되지 않는다 (2026-11-02 화면 확인).)
  - [x] 리더보드 점수 구간: 평가 구간 8,760시간 전체 [공식, 10/26] (INQUIRY 4번)
  - [x] 공개/비공개 리더보드 여부: 비공개 리더보드 없음 [공식, 10/26] (INQUIRY 4번)
  - [x] 하루 3회의 기준 시각: KST 00:00 초기화 [공식, 설명회 10/12 "무효 조건과 제출 횟수"]
  - [x] 최종 순위에 쓰이는 제출: 팀별 최고점 [공식, 설명회 10/12 "채점"]. 상위 7팀 선정도 팀별 최고 점수 [공식, 10/26]
  - [x] 형식 오류로 무효가 된 제출도 횟수에서 차감됨 [공식, 설명회 10/12 "무효 조건과 제출 횟수"]
  - [x] 11/13 마감 시각: 11/13(금) 23:59:59 [공식, 설명회 10/12 "무효 조건과 제출 횟수"]
- 일정 (설명회 10/12 슬라이드)
  - 11/13(금) 23:59:59 제출 마감 [공식, 설명회 10/12 "무효 조건과 제출 횟수"]
  - 11/23(월) 코드(전처리~추론 전체)·발표자료(.pdf/.pptx)를 공식 홈페이지에 제출 — 상위 7팀 필수. 재실행으로 검증함 [공식, 설명회 10/12 "규정"]
    → 재현 절차·환경·기대 SHA256: `docs/REPRODUCE.md`, 한 번에 실행: `src/run_all.py`, 패키지: `requirements.txt`
  - 11/23~27 온라인 발표, 12/4 시상 (부산 BPEX) [공식, 설명회 10/12 "순위와 설명"]
  - 대회 종료 후 30일 내 데이터 폐기 (종료 시점 정의 [미확인]) [공식, 설명회 10/12 "자주 묻는 질문"]

---

## 3. 노트북 반납 전 체크리스트

위에서부터 순서대로 진행한다. 백업을 먼저 하고, 비밀 정보 폐기와 삭제는 그다음에 한다.

### 3-1. 백업 (먼저)

- [ ] `git status -sb`에 `[ahead]`가 없는지 확인한다 (모든 커밋 push 완료).
- [ ] 제출 파일(`outputs/submissions/`, git 미포함) 중 필요한 것을 백업한다. 대회 데이터 원본을 반출해도 되는지는 규정을 먼저 확인한다.
- [ ] 반납이 발표(11/23~27) 전이면, 다른 PC에서 전처리 → 학습 → 추론이 재현되는지 먼저 확인한다 (`python src/run_all.py`, 종료 코드 0, `docs/REPRODUCE.md`). (장려상 팀도 코드 제출 요구 가능 [공식, 10/27 공지])
- [ ] Claude Code 메모(`~\.claude\projects\...\memory\`) 중 필요한 내용을 저장소나 개인 노트로 옮긴다.

### 3-2. GitHub 토큰 폐기

- [ ] github.com → Settings → Developer settings → Personal access tokens (Fine-grained, Classic 둘 다)에서 이 노트북에 쓴 토큰을 **Delete** 한다.
- [ ] Settings → Applications → Authorized OAuth Apps에서 Git Credential Manager 등 이 PC에서 승인한 앱을 Revoke 한다.
- [ ] Settings → SSH and GPG keys에서 이 PC에서 추가한 키가 있으면 삭제한다 (2026-10-07 기준 이 PC에는 `~\.ssh` 없음).

### 3-3. 토큰 파일·자격 증명 삭제

- [ ] 토큰 파일을 지우기 전에, 토큰을 휴대폰 비밀번호 관리자로 옮겼는지 또는 GitHub에서 이미 폐기했는지 확인한다. (→ 토큰 파일 삭제 완료)

```powershell
Remove-Item -LiteralPath "C:\Users\Administrator\Desktop\OBIC 경진대회\OIBC 토큰.txt"   # 휴지통을 거치지 않고 삭제
```

```powershell
cmdkey /list | Select-String github        # 나오면 → cmdkey /delete:<표시된 대상 이름>
Test-Path "$HOME\.git-credentials"         # True면 삭제
git config --global --unset user.name; git config --global --unset user.email   # 전역 설정이 있으면 지움
```

- [ ] 2026-10-07 기준 Windows 자격 증명 관리자에 GitHub 항목은 없다. 반납 직전에 다시 확인한다. (→ 2026-10-24 확인: 'LegacyGeneric:target=git:https://github.com' 저장됨 (비밀번호 없이 push됨). git config --global credential.helper는 비어 있음 (Git for Windows 시스템 설정의 GCM으로 추정). 반납 직전에 cmdkey /delete:git:https://github.com 실행 후 cmdkey /list로 삭제 확인)
- [ ] **노트북 원래 소유자 계정 항목(Microsoft 계정 등)은 건드리지 않는다.** 내가 추가한 항목만 삭제한다.
- [ ] 명령 기록을 삭제한다. 토큰을 명령에 직접 넣은 적이 있으면 기록에 남아 있다.
  - PowerShell: `Remove-Item (Get-PSReadlineOption).HistorySavePath`
  - Git Bash: `Remove-Item "$HOME\.bash_history"` (있으면)
- [ ] Claude Code: `/logout` 후 종료하고, `~\.claude` 폴더와 `~\.claude.json`을 삭제한다. 대화 기록, 메모리, 로그인 정보가 들어 있다.

### 3-4. 브라우저

- [ ] 로그아웃: GitHub, claude.ai, 대회 플랫폼, Google 계정
- [ ] 인터넷 사용 기록을 삭제한다 (기간: 전체). 쿠키, 저장된 비밀번호, 자동완성 데이터를 포함한다.
- [ ] 브라우저 프로필 동기화를 해제하고 내 프로필을 삭제한다. Claude in Chrome 확장 프로그램도 제거한다.

### 3-5. 데이터·프로젝트 폴더 삭제

VS Code, Claude Code, 터미널을 모두 닫고 진행한다 (폴더가 열려 있으면 삭제가 안 됨).

```powershell
Remove-Item -LiteralPath "C:\Users\Administrator\Desktop\OBIC 경진대회" -Recurse -Force   # data, .venv, zip, 출력 전부
```

- [ ] **휴지통은 비우지 않는다.** 원래 주인의 파일이 들어 있을 수 있다. `Remove-Item`은 휴지통을 거치지 않으므로 비울 필요도 없다.
- [ ] 다운로드 폴더에 남은 대회 자료(데이터 zip, 문제정의서 등)를 `Remove-Item -LiteralPath <경로>`로 삭제한다. 탐색기로 지워서 휴지통에 들어갔다면, 휴지통에서 내 파일만 골라 영구 삭제한다.
- [ ] 직접 설치한 프로그램(Python, Git 등)을 제거할지 노트북 관리자에게 확인한다.

### 3-6. 전원 설정 복구

되돌릴 항목은 우리가 바꾼 두 가지다. 절전 진입 "안 함"과 전원 연결 시 화면 끄기 "안 함". 다른 구성표와 다른 설정은 건드리지 않는다.

2026-10-07 확인 내용:
- **고성능** 구성표가 활성이다. 절전 진입은 전원 연결·배터리 모두 "안 함"이고, 균형 조정 구성표도 같다.
- 화면 끄기는 같은 날 두 번 확인했는데 값이 달랐다. 처음에는 전원 연결 "안 함"/배터리 5분, 다시 봤을 때는 둘 다 1분이었다. 반납 직전에 아래 0) 단계로 다시 확인한다.
- 원래 활성 구성표와 원래 시간 값은 기록이 없다. 노트북 주인에게 확인한다.

**0) 현재 값 확인** — 바뀌는 것 없음. 색인 값은 초 단위다 (`0x00000000` = 안 함, `0x00000708` = 30분).

```powershell
powercfg /getactivescheme
powercfg /query SCHEME_MIN SUB_SLEEP STANDBYIDLE        # SCHEME_MIN = 고성능
powercfg /query SCHEME_MIN SUB_VIDEO VIDEOIDLE
```

**1) 우리가 바꾼 항목만 원래 값으로** — 바뀌는 것: **고성능** 구성표의 절전 진입(전원 연결·배터리)과 전원 연결 시 화면 끄기, 이 3개 값만 바뀐다. 활성 구성표는 그대로다.

```powershell
$sleepAC = <원래 값(초)>; $sleepDC = <원래 값(초)>; $videoAC = <원래 값(초)>   # 예시: 1800(30분), 900(15분), 600(10분)
powercfg /setacvalueindex SCHEME_MIN SUB_SLEEP STANDBYIDLE $sleepAC
powercfg /setdcvalueindex SCHEME_MIN SUB_SLEEP STANDBYIDLE $sleepDC
powercfg /setacvalueindex SCHEME_MIN SUB_VIDEO VIDEOIDLE $videoAC
```

- 균형 조정의 절전 "안 함"도 우리가 바꾼 것이면, 같은 명령의 `SCHEME_MIN`을 `SCHEME_BALANCED`로 바꿔 실행한다. 주인이 원래 그렇게 설정했을 수도 있으니 확인한 뒤에만 실행한다.

**2) 원래 활성 구성표로 전환** — 바뀌는 것: 활성 구성표 하나뿐이다. 각 구성표 안의 값은 그대로다. 1)에서 활성 구성표의 값을 바꿨다면, 이 명령을 실행해야 실제로 적용된다.

```powershell
powercfg /setactive <원래 구성표>      # 균형 조정 = SCHEME_BALANCED, 고성능 = SCHEME_MIN
powercfg /getactivescheme              # 결과 확인
```

### 3-7. 마지막 확인

- [ ] GitHub 토큰 목록이 비어 있음 (또는 이 PC용 토큰 없음)
- [ ] 바탕화면에 프로젝트 폴더 없음 (휴지통은 비우지 않음)
- [ ] 브라우저에서 GitHub·claude.ai에 접속하면 로그인 화면이 나옴
- [ ] `powercfg /getactivescheme` 결과가 원래 활성 구성표이고, 절전 진입·화면 끄기 값이 원래 값

---

## 나중에 개선할 것

- [처리 2026-10-22] 리더보드 점수 기록을 손으로 편집하지 않고 스크립트로 추가한다 (회차·해시·점수를 인자로 받아 `submission_log.csv`에 한 줄 기록).
  → `src/log_leaderboard.py` (1-6 참고). 임시 파일로 정상 1건·거부 4건 시험.
- [처리 2026-10-22] `train_final.py`가 같은 이름의 제출 폴더가 이미 있으면 학습 전에 멈추게 한다 (지금은 덮어씀).
  → 같은 이름의 제출 폴더 또는 `data/processed/test_pred_sites_<이름>.parquet`이 있으면 데이터를 읽기 전에 멈춤 (종료 코드 2).
- [처리 2026-10-22] 코드 제출 패키지: E4 경로에서 `station_neighbors`(기상 지점 간 거리 계산) 호출 제거 또는 비활성화.
  설명회 안내(위경도는 태양 기하용, 거리·근접 추정용 아님) 대응. 변경 후 selftest·E4 fold1 재현 57.140587 확인 필수.
  → `load_forecasts(..., nbr=False)`가 기본값이라 E4·`train_final` 경로는 지점 간 거리를 계산하지 않음 (지역 문맥 열은 NaN).
  `cv3_nbr`만 cfg `"nbr"`로 켬. nbr 피처를 nbr 없이 만든 프레임으로 학습하려 하면 `require_nbr_frames`가 오류로 멈춤.
- [처리 2026-10-22] 코드 제출 패키지 재현 문서·환경 (원래 목록에 없던 항목, 같은 날 추가 후 처리).
  → `requirements.txt`(.venv 실제 버전, Python 3.13.7), `docs/REPRODUCE.md`(데이터 배치·실행 순서·소요 시간·기대 SHA256·시드·하드웨어),
  `src/run_all.py`(설정 배치 → preprocess → train_final → make_dg_submission → 검증기 2종 → SHA256 비교), `config/` 설정 사본 2개.
