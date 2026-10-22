**결과: 새 폴더에서 `python src/run_all.py --with-cs` 종료 코드 0, 57분 58초. 제출 파일 4개 폴더 8개 파일의 원본 SHA256이 원래 저장소와 모두 같고, forecast_kwh 최대 절대 차이는 4개 폴더 모두 0.0입니다.**

# 청천 기준(cs) 제출 파일 새 폴더 재현 시험 (2026-10-23, 무인 실행)

- 중간에 멈춘 단계는 없습니다. 무인 실행 규칙상 멈춤 조건(실패, 판단 필요, 배터리)에 해당한 적도 없습니다.
- 원래 저장소의 `data/`와 `outputs/submissions/`는 읽기만 했습니다.
- 파일과 폴더는 지우지 않았습니다(스크래치패드 제외).
- push는 하지 않았습니다.
- 테스트 폴더 `C:\Users\Administrator\Desktop\OIBC_repro_test_cs`는 그대로 남겨 두었습니다.

## 1. run_all.py 확장 (원래 저장소, 커밋 a53dd74)

- **`--with-cs` 추가.** 기본 단계(1~4) 뒤에 다음을 실행합니다.
  - 5) `train_final --cfg config/cs_cfg.json --name e4cs5_mirror` (시드 7, 42, 123, 2024, 31337, 구성 mirror)
  - 6) `make_dg_submission --src e4cs5_mirror --name e4cs5_mirror_dg`
  - 7) 두 cs 폴더에 검증기 2종
  - 마지막에 4개 폴더 SHA256을 비교합니다.
- **config 확인.** `config/cs_cfg.json` 원본 SHA256은 `--with-cs`일 때만 확인합니다. `data/processed/`로 복사하지 않고 `config/`에서 바로 읽습니다. 기본 실행 출력을 바꾸지 않기 위해서입니다.
- **문서.** docs/REPRODUCE.md에 cs 경로를 추가했습니다: 명령, 기대 해시, 예상 시간, `config/cs_cfg.json` 설명.

### 1-1. 기본 실행 `--dry-run` 출력이 바꾸기 전과 같은지

바꾸기 전 출력과 바꾼 뒤 출력을 `diff`로 비교했습니다.
```
기본 --dry-run 출력: 바꾸기 전과 같음 (diff 없음)
```

### 1-2. cs 기대 해시 = 원래 저장소 실제 파일 (먼저 확인, LF 해시 계산)

```
outputs/submissions/e4cs5_mirror/forecast.csv
  원본 87CECF396855A091871B780F13CC8A46165FB90E3A1F6BF592E396EDF388A67B | 요청 기대값 87CECF396855A091871B780F13CC8A46165FB90E3A1F6BF592E396EDF388A67B → 같음
  LF   D3FD74D9DC3A0F9C1359AF7740072855F9F36EE1B030170545A3B0A82D46A1A5
outputs/submissions/e4cs5_mirror_dg/forecast.csv
  원본 905991F521ACFE5316FB766A6E51F6FC976C7ED3F32B275591A1156AEA0CAF59 | 요청 기대값 905991F521ACFE5316FB766A6E51F6FC976C7ED3F32B275591A1156AEA0CAF59 → 같음
  LF   A91C497A336412ACE229BAFF5F10FF6C4B6C8EA9E49160577BB292F903A608C4
outputs/submissions/e4cs5_mirror/composition.csv
  원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE | 요청 기대값 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE → 같음
  LF   89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA
outputs/submissions/e4cs5_mirror_dg/composition.csv
  원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE | 요청 기대값 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE → 같음
  LF   89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA
config/cs_cfg.json
  원본 C9D2C088539E884D4CCC362339F3D303B7A45C544BEFFCD3DD3C71BF6306A44E
  LF   7989E52DCEB494B14BC774AB17209877662CA7F39C19D0DD0CA11693CAE90A39
결과: 모두 같음
```

또 원래 저장소의 4개 폴더로 `run_all.compare()`만 실행해 봤습니다(읽기만). 8개 파일 모두 "일치 (원본 해시 기준)"이었습니다.

## 2. 새 폴더 재현

### 2-1. 준비

| 항목 | 결과 |
| --- | --- |
| 전원 (시작 전 / 끝난 뒤) | 전원 연결 / 전원 연결 |
| 복제 | `git clone` 원래 저장소 → `C:\Users\Administrator\Desktop\OIBC_repro_test_cs` (전에 없던 폴더). HEAD `a53dd745553ca5b50886b043f81afd12e31d481c` (1번 커밋) |
| data/raw | `OIBC_2026_DATA.zip`의 `handover 2/01_participant_dataset/` 아래 파일 12개를 풂 (`__MACOSX`·`.DS_Store` 제외, baseline.py·README.md 포함) |
| 가상환경 | `py -3.13 -m venv .venv` → `pip install -r requirements.txt` (종료 코드 0, 45초) |

data/raw 해시 (REPRODUCE.md 2절 기대값과 비교):
```
  sites.csv                  93D166FFFD009C3643DB748FC6D5A1D48851E5F70B314171130E6AB6B7997EA2 일치
  smp.csv                    396BFADB73332F5B8CE61821AD9425EE93052CED2B71F0666CF071D2B95FA79C 일치
  train/generation.parquet   A2C334A5D2DD0983BE78C7AC138E25A013CF70FD9D027515953129EA79964E95 일치
  train/smp.csv              6AE610FC3E527E603681DA3867ECD79D210ED24A17E676AC16149BA7D349645B 일치
  train/forecast_wa.parquet  A2BDA6853D5DCC2DC140E976C1CBC75D0D9A085B41BA17F5AC994704D364A784 일치
  train/forecast_wb.parquet  E8E5DE90652C1E949E695B3F8B7F3E1001D3C4A02E3961A42BCA1921D2439483 일치
  train/observed_wa.parquet  E002265B5A7B92D8272DB4F72043AFDDC472BDE9A4C1704B3A266002655BA2B9 일치
  train/observed_wb.parquet  D4CB3EE33F0555083285E65CD7D43C2D0A16E19FCC62B4CFFA95799131817AAC 일치
  test/forecast_wa.parquet   610029E17C00CEC1498FC2E48A980269496ECE977E81D3D57302361A064A5EAB 일치
  test/forecast_wb.parquet   FE03948B231C50E4688F1F4CDCEF1613CB36C72B0E1F93972824B707ABE04219 일치
해시 일치 10/10
```

설치 버전 (`pip freeze`와 requirements.txt 비교):
```
Python 3.13.7
  pandas             requirements 3.0.6          설치 3.0.6  일치
  numpy              requirements 2.5.3          설치 2.5.3  일치
  pyarrow            requirements 25.0.1         설치 25.0.1  일치
  lightgbm           requirements 4.7.0          설치 4.7.0  일치
  scipy              requirements 1.18.1         설치 1.18.1  일치
  narwhals           requirements 2.26.0         설치 2.26.0  일치
  python-dateutil    requirements 2.9.0.post0    설치 2.9.0.post0  일치
  six                requirements 1.17.0         설치 1.17.0  일치
  tzdata             requirements 2026.5         설치 2026.5  일치
일치 9/9, requirements에 없는 설치 패키지: 없음
```

### 2-2. `python src/run_all.py --with-cs` (02:38:09 시작 → 03:36:07 끝)

전체 로그: 테스트 폴더 `outputs/run_all_with_cs.log`.

```
=== 단계별 소요 시간 ===
  1) 전처리 preprocess                             0분 18초  종료 코드 0
  2) 전체 기간 재학습·평가 구간 예측 train_final            25분 53초  종료 코드 0
  3) [DG] 후처리 make_dg_submission                1분 51초  종료 코드 0
  4) 검사 check_submission (e4ens5_mirror)        0분 00초  종료 코드 0
  4) 공식 검증기 official_validator (e4ens5_mirror)    0분 00초  종료 코드 0
  4) 검사 check_submission (e4ens5_mirror_dg)     0분 00초  종료 코드 0
  4) 공식 검증기 official_validator (e4ens5_mirror_dg)    0분 00초  종료 코드 0
  5) 청천 기준 목표(cs) 전체 기간 재학습·평가 구간 예측 train_final   27분 56초  종료 코드 0
  6) cs [DG] 후처리 make_dg_submission             1분 51초  종료 코드 0
  7) 검사 check_submission (e4cs5_mirror)         0분 00초  종료 코드 0
  7) 공식 검증기 official_validator (e4cs5_mirror)    0분 00초  종료 코드 0
  7) 검사 check_submission (e4cs5_mirror_dg)      0분 00초  종료 코드 0
  7) 공식 검증기 official_validator (e4cs5_mirror_dg)    0분 00초  종료 코드 0
  합계                                           57분 58초

=== SHA256 비교 (기대값 = 2026-10-05·10-11·10-23 Windows에서 생성한 제출 파일) ===
  실행 OS Windows = 기대 해시 OS → 원본 해시가 같아야 통과 (LF 해시만 같으면 실패)
  e4ens5_mirror/forecast.csv  원본 E962C6AD12658E4B (기대 E962C6AD12658E4B) | LF 031DEA44DC7AD02C (기대 031DEA44DC7AD02C) → 일치 (원본 해시 기준)
  e4ens5_mirror/composition.csv  원본 CE8A2F446EFE936A (기대 CE8A2F446EFE936A) | LF 89F59DB99920A30D (기대 89F59DB99920A30D) → 일치 (원본 해시 기준)
  e4ens5_mirror_dg/forecast.csv  원본 0DE387AB975ECBF4 (기대 0DE387AB975ECBF4) | LF 0148CDD3B5229A90 (기대 0148CDD3B5229A90) → 일치 (원본 해시 기준)
  e4ens5_mirror_dg/composition.csv  원본 CE8A2F446EFE936A (기대 CE8A2F446EFE936A) | LF 89F59DB99920A30D (기대 89F59DB99920A30D) → 일치 (원본 해시 기준)
  e4cs5_mirror/forecast.csv  원본 87CECF396855A091 (기대 87CECF396855A091) | LF D3FD74D9DC3A0F9C (기대 D3FD74D9DC3A0F9C) → 일치 (원본 해시 기준)
  e4cs5_mirror/composition.csv  원본 CE8A2F446EFE936A (기대 CE8A2F446EFE936A) | LF 89F59DB99920A30D (기대 89F59DB99920A30D) → 일치 (원본 해시 기준)
  e4cs5_mirror_dg/forecast.csv  원본 905991F521ACFE53 (기대 905991F521ACFE53) | LF A91C497A336412AC (기대 A91C497A336412AC) → 일치 (원본 해시 기준)
  e4cs5_mirror_dg/composition.csv  원본 CE8A2F446EFE936A (기대 CE8A2F446EFE936A) | LF 89F59DB99920A30D (기대 89F59DB99920A30D) → 일치 (원본 해시 기준)
끝 2026-10-23 03:36:07 | run_all 종료 코드 0 | 전체 57분 58초
```

로그에서 뽑은 주요 줄:
- **학습 설정.** E4는 `{'mode': 'both', 'm2': True, 'cs': True, 'ctx': True, 'weight': 'smpkcap'}`, cs는 같은 설정에 `'target': 'cs'`를 더한 것입니다. 둘 다 평가 구간 가용성 검사가 "상태: OK 84, 실패 0, 경고만 0 / 84개"였습니다.
- **DG의 s·t̄.** E4 쪽과 cs 쪽이 똑같습니다(원래 저장소의 `e4ens5_mirror_dg`·`e4cs5_mirror_dg`와도 같음).
  - `s = -0.510 %/년 (기울기 대상 208곳, 기준 b, 학습 구간 ts ≤ 2025-06-01 00:00:00+09:00)`
  - `t̄ = 4.392년 (2024-05-23)`
  - `평가 구간 보정률: 평균 -0.777%, 시작 -0.522%, 끝 -1.031%`
- **검증기.** 4개 폴더 모두 check_submission이 `[OK] 검사 통과`, official_validator가 `[통과] 제출 형식이 올바릅니다   채점 시각 8,760h (2025-06-01 01:00:00+09:00 ~ 2026-06-01 00:00:00+09:00)`입니다. make_dg_submission 안의 selftest는 두 번 다 `일치 61/61`입니다.
- **예측 합계(MWh).** e4ens5_mirror G1 30391.4 / G2 30691.1, e4ens5_mirror_dg 30154.7 / 30452.2, e4cs5_mirror 30373.7 / 30680.1, e4cs5_mirror_dg 30137.2 / 30441.4.
- **새 폴더의 submission_log 기록.** `e4cs5_mirror_dg` 행은 고친 make_dg_submission(커밋 2628e70)대로 "cs(청천 기준 목표) = e4cs5_mirror 예측 재사용 | cs+DG 리더보드 후보(…)"와 local_S `NA(cv3csdg fold3 S: S1=7300731368, S2=7301168842)`로 기록됐습니다. `e4ens5_mirror_dg` 행은 기존과 같은 cv3dg 값입니다.

### 2-3. 원래 저장소 제출 파일과 직접 비교 (원본 SHA256, forecast_kwh 최대 절대 차이)

```
e4ens5_mirror/forecast.csv
  원래 저장소 원본 E962C6AD12658E4BE6B27DC58481D42EC02A68B982AE3D83573851421788ED1D
  새 폴더    원본 E962C6AD12658E4BE6B27DC58481D42EC02A68B982AE3D83573851421788ED1D → 같음 (LF 같음)
e4ens5_mirror/composition.csv
  원래 저장소 원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE
  새 폴더    원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE → 같음 (LF 같음)
  forecast_kwh: 행 17,520 / 17,520, (group, ts) 같음 True, 최대 절대 차이 0.0, 차이 있는 행 0
e4ens5_mirror_dg/forecast.csv
  원래 저장소 원본 0DE387AB975ECBF49B366F9C2D838F5D28A76E3AB19D27ED96486345AAF977DA
  새 폴더    원본 0DE387AB975ECBF49B366F9C2D838F5D28A76E3AB19D27ED96486345AAF977DA → 같음 (LF 같음)
e4ens5_mirror_dg/composition.csv
  원래 저장소 원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE
  새 폴더    원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE → 같음 (LF 같음)
  forecast_kwh: 행 17,520 / 17,520, (group, ts) 같음 True, 최대 절대 차이 0.0, 차이 있는 행 0
e4cs5_mirror/forecast.csv
  원래 저장소 원본 87CECF396855A091871B780F13CC8A46165FB90E3A1F6BF592E396EDF388A67B
  새 폴더    원본 87CECF396855A091871B780F13CC8A46165FB90E3A1F6BF592E396EDF388A67B → 같음 (LF 같음)
e4cs5_mirror/composition.csv
  원래 저장소 원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE
  새 폴더    원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE → 같음 (LF 같음)
  forecast_kwh: 행 17,520 / 17,520, (group, ts) 같음 True, 최대 절대 차이 0.0, 차이 있는 행 0
e4cs5_mirror_dg/forecast.csv
  원래 저장소 원본 905991F521ACFE5316FB766A6E51F6FC976C7ED3F32B275591A1156AEA0CAF59
  새 폴더    원본 905991F521ACFE5316FB766A6E51F6FC976C7ED3F32B275591A1156AEA0CAF59 → 같음 (LF 같음)
e4cs5_mirror_dg/composition.csv
  원래 저장소 원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE
  새 폴더    원본 CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE → 같음 (LF 같음)
  forecast_kwh: 행 17,520 / 17,520, (group, ts) 같음 True, 최대 절대 차이 0.0, 차이 있는 행 0

결과: 4개 폴더 8개 파일 원본 SHA256 모두 같음
```

(forecast_kwh 줄은 폴더마다 composition 줄 아래에 출력됩니다.)

## 3. 참고

- **소요 시간.** 원래 저장소에서 cs를 만들 때(10/23 01:40) train_final은 27분 16초였고, 이번 새 폴더에서는 27분 56초였습니다. E4 train_final은 25분 53초로 10/22 새 폴더 시험(25분 50초)과 비슷합니다.
- **테스트 폴더에 남은 변경.** 아래는 run_all이 정상적으로 기록한 것입니다. 테스트 폴더는 지우지 않았고 커밋하지 않았습니다.
  - `outputs/submission_log.csv`, `outputs/selftest_log.csv`: run_all 실행 중 추가된 행
  - `outputs/run_all_with_cs.log`: 이번 실행 로그
  - `data/`, `.venv/`, `outputs/submissions/`: git 제외 대상
- **스크래치패드에만 있는 확인 스크립트·출력**(저장소에는 넣지 않음): 바꾸기 전·후 dry-run 출력, 해시 확인, 압축 해제·해시, 버전 비교, 원래 저장소와의 비교 스크립트.
