"""처음부터 제출 파일 2종 재현: 설정 배치 → preprocess → train_final → make_dg_submission → 검증기 2종. Python만 사용.

    python src/run_all.py                                   # 기본 이름 e4ens5_mirror, e4ens5_mirror_dg (새 PC용)
    python src/run_all.py --name <E4 이름> --dg-name <DG 이름> [--skip-preprocess]   # 이미 있는 PC에서 다시 확인
    python src/run_all.py --dry-run                         # 실행할 명령만 출력
    python src/run_all.py --with-cs                         # 위 기본 단계 + 청천 기준 목표(cs) 2종 (e4cs5_mirror, e4cs5_mirror_dg)
    python src/run_all.py --with-cs --with-fx               # 위 + cs+F1 2종 (e4csfx5_mirror, e4csfx5_mirror_dg)
    python src/run_all.py --with-cs --with-gfs              # 기본·cs + GFS 받기 + cs+F1+G1 2종 (e4csfxg5_mirror, e4csfxg5_mirror_dg). --with-fx와 함께 줘도 된다
    python src/run_all.py --with-cs --with-g2               # 기본·cs + GFS 받기 + cs+F1+G2 2종 (e4csfxgr5_mirror, e4csfxgr5_mirror_dg). --with-gfs와 함께 줘도 된다
    python src/run_all.py --with-cs --with-g2 --with-p3     # 위 + G2와 CatBoost 50:50 결합 2종 (e4csfxgrc5_mirror, e4csfxgrc5_mirror_dg). 리더보드 8회차
    python src/run_all.py --with-cs --with-g2 --with-p3 --with-p8   # 위 + 증류 학생과 CatBoost 50:50 결합 2종 (e4csfxgrdc5_mirror, e4csfxgrdc5_mirror_dg). 리더보드 9회차
    python src/run_all.py --with-cs --with-g2 --with-p3 --with-p8 --with-p13   # 위 + 학습량 결합 2종 (e4csfxgrdcm5_mirror, e4csfxgrdcm5_mirror_dg). 리더보드 10회차(최고점)

절차·소요 시간·기대 SHA256: docs/REPRODUCE.md. 데이터는 data/raw/ 에 배포 파일 그대로 둔다 (읽기만).
0) 입력 확인: data/raw 배포 파일, config/ 설정 사본 원본 SHA256 (.gitattributes로 바이트 보존).
   data/processed/{best_stage1_cfg.json, composition_mirror.csv}가 없으면 config/ 사본을 복사, 있으면 원본 SHA256이 같은지 확인.
1) python src/preprocess.py                    (data/raw → data/processed, --skip-preprocess면 건너뜀)
2) python src/train_final.py --name <E4 이름> --cfg data/processed/best_stage1_cfg.json
       --composition data/processed/composition_mirror.csv --seeds 7,42,123,2024,31337
   (같은 이름의 출력이 이미 있으면 train_final이 학습 전에 멈춘다 → 이 스크립트도 멈춤)
3) python src/make_dg_submission.py --src <E4 이름> --name <DG 이름>   (끝에 check_submission·selftest 포함)
4) 두 제출 폴더마다 python src/check_submission.py <폴더>,
   python tools/official_validator.py --composition … --forecast … --data data/raw
5) SHA256 비교: 기대 해시는 Windows에서 만든 파일 기준 (pandas가 운영체제 줄바꿈으로 CSV를 씀).
   실행 OS가 Windows면 원본 바이트 해시가 같아야 통과 (LF 해시만 같으면 실패).
   OS가 다를 때만 줄바꿈을 LF로 맞춘 해시로 비교하고 "[주의] OS가 달라 줄바꿈 맞춘 해시로 비교"를 출력.
--with-cs: 0)에서 config/cs_cfg.json 원본 SHA256도 확인 (data/processed로 복사하지 않고 config/에서 바로 읽음), 4) 뒤에
5) python src/train_final.py --name <cs 이름> --cfg config/cs_cfg.json --composition data/processed/composition_mirror.csv
       --seeds 7,42,123,2024,31337
6) python src/make_dg_submission.py --src <cs 이름> --name <cs+DG 이름>
7) 두 cs 폴더마다 검증기 2종 → SHA256 비교는 4개 폴더 (기대 해시는 2026-10-23 생성 파일)
--with-fx: 0)에서 config/csfx_cfg.json 원본 SHA256과 e4cs5_mirror·e4cs5_mirror_dg를 확인한다. make_dg_submission의 F1 분기가
   [DG-final] 확인에 이 두 폴더를 고정 이름으로 읽으므로, 없고 이번 실행에서 그 이름으로 만들지도 않으면 학습 전에 멈춘다 (새 PC는 --with-cs를 함께 준다).
   기본 단계(--with-cs면 cs 단계까지) 뒤에 (번호는 --with-cs가 있으면 8~10, 없으면 5~7)
8) python src/train_final.py --name <F1 이름> --cfg config/csfx_cfg.json --composition data/processed/composition_mirror.csv
       --seeds 7,42,123,2024,31337   (F1 경로는 배터리로 확인되면 train_final이 멈춘다. 상태를 알 수 없으면 경고만 내고 계속한다)
9) python src/make_dg_submission.py --src <F1 이름> --name <F1+DG 이름>
10) 두 F1 폴더마다 검증기 2종 → SHA256 비교에 2개 폴더 추가 (기대 해시는 2026-11-02 생성 파일)
--with-gfs: 0)에서 config/csfxg_cfg.json 원본 SHA256과 e4ens5_mirror·e4cs5_mirror·e4cs5_mirror_dg를 확인한다. G1의 DG 단계가 [DG-final] 확인에 cs 두 폴더를,
   끝의 selftest가 e4ens5_mirror를 고정 이름으로 읽으므로, 없고 이번 실행에서 그 이름으로 만들지도 않으면 멈춘다 (새 PC는 --with-cs를 함께 준다).
   F1 폴더는 읽지 않아 --with-fx는 없어도 된다. 입력 확인 뒤, 전처리 전에 (받기 실패나 해시 불일치를 학습 전에 잡고, 출력 폴더가 생기기 전이라 같은 명령으로 다시 시작할 수 있다)
0a) python src/fetch_gfs.py            (이미 받은 실행은 건너뜀. 받을 것이 있을 때만 인터넷 필요)
0b) python src/fetch_gfs.py --verify   (저장본 점검, manifest.csv 작성)
0c) manifest.csv 원본 SHA256 대조 → 다르면 학습 전에 멈춘다
   기본 단계(앞의 --with-cs·--with-fx 단계까지) 뒤에 (번호는 앞 단계 수에 따라 5~7, 8~10 또는 11~13)
11) python src/train_final.py --name <G1 이름> --cfg config/csfxg_cfg.json --composition data/processed/composition_mirror.csv
       --seeds 7,42,123,2024,31337   (F1 경로와 같이 전원 연결을 확인한다)
12) python src/make_dg_submission.py --src <G1 이름> --name <G1+DG 이름>
13) 두 G1 폴더마다 검증기 2종 → SHA256 비교에 2개 폴더 추가 (기대 해시는 2026-11-03 생성 파일)
--with-g2: --with-gfs와 같은 방식이다. 0)에서 config/csfxg2_cfg.json 원본 SHA256과 e4ens5_mirror·e4cs5_mirror·e4cs5_mirror_dg를 확인한다 (G2의 DG 단계도 같은
   폴더를 고정 이름으로 읽는다. G1 폴더는 읽지 않아 --with-gfs는 없어도 된다). 입력 확인 뒤 전처리 전에 0a)~0c)(GFS 받기·점검·manifest 대조)를 실행한다.
   --with-gfs와 함께 주면 0a)~0c)는 한 번만 실행한다. 기본 단계(앞의 --with-cs·--with-fx·--with-gfs 단계까지) 뒤에 (번호는 앞 단계 수에 따라 5~7, 8~10, 11~13 또는 14~16)
14) python src/train_final.py --name <G2 이름> --cfg config/csfxg2_cfg.json --composition data/processed/composition_mirror.csv
       --seeds 7,42,123,2024,31337   (F1 경로와 같이 배터리로 확인되면 train_final이 멈춘다. 상태를 알 수 없으면 경고만 내고 계속한다)
15) python src/make_dg_submission.py --src <G2 이름> --name <G2+DG 이름>
16) 두 G2 폴더마다 검증기 2종 → SHA256 비교에 2개 폴더 추가 (기대 해시는 2026-11-03 생성 파일)
--with-p3: 0)에서 config/csfxg2_cfg.json 원본 SHA256과 e4csfxgr5_mirror·e4ens5_mirror·e4cs5_mirror·e4cs5_mirror_dg를 확인한다 (make_p3_submission이 e4csfxgr5_mirror를 입력으로 읽고, DG 단계는 G2와 같은 폴더를 읽는다).
   새 PC는 --with-cs --with-g2를 함께 주고 이름은 기본값으로 둔다. 입력 확인 뒤 전처리 전에 0a)~0c)를 실행한다 (--with-gfs·--with-g2와 함께 주면 한 번만). 기본 단계(앞 단계까지) 뒤에 (--with-cs --with-g2면 번호는 11~13)
17) python src/make_p3_submission.py --name <P3 이름> --repro   (CatBoost 시드 5개, requirements.txt의 catboost 필요. 배터리로 확인되면 멈춘다. 입력 해시가 다르면 학습 전에 멈춘다)
18) python src/make_dg_submission.py --src <P3 이름> --name <P3+DG 이름>
19) 두 P3 폴더마다 검증기 2종 → SHA256 비교에 2개 폴더 추가 (기대 해시는 2026-11-05 생성 파일)
--with-p8 (2026-11-07 추가, 리더보드 9회차·최고점): 0)에서 requirements.txt의 고정 버전 = 설치 버전(전부)을 확인하고, config/csfxg2_cfg.json 원본 SHA256과
   make_p8_submission이 입력으로 읽는 e4csfxgr5_mirror·e4csfxgrc5_mirror(와 CatBoost 시드 저장본 data/processed/test_pred_cb_e4csfxgrc5_mirror_seed*.parquet),
   DG 단계가 읽는 e4ens5_mirror·e4cs5_mirror·e4cs5_mirror_dg를 확인한다. 새 PC는 --with-cs --with-g2 --with-p3를 함께 주고 이름은 기본값으로 둔다
   (P3 이름이 기본값이 아니면 멈춘다). 0a)~0c)는 한 번만. P3 단계 뒤에 (--with-cs --with-g2 --with-p3면 번호는 14~16)
20) python src/make_p8_submission.py --name <P8 이름> --repro   (교사 OOF 블록 4개·시드 7 → 학생 시드 5개(G2 경로, 정답 = 교사 OOF) → 0.5 × 학생 + 0.5 × CatBoost(P3 몫).
       data/raw/train/observed_*.parquet를 교사 정답 만들기에만 쓴다. 배터리로 확인되면 멈춘다. 입력 해시나 CatBoost 몫 재현 해시가 다르면 학습 전에 멈춘다)
21) python src/make_dg_submission.py --src <P8 이름> --name <P8+DG 이름>
22) 두 P8 폴더마다 검증기 2종 → SHA256 비교에 2개 폴더 추가 (기대 해시는 2026-11-06 생성 파일)
--with-p13 (2026-11-08 추가, 리더보드 10회차·최고점): --with-p8의 확인에 더해, make_p13_submission이 읽는 P8 교사 OOF 저장본·P8 학생 시드 저장본·
   P3 CatBoost 시드 저장본·e4csfxgrdc5_mirror_dg(구성)가 있거나 이번 실행에서 만들어지는지 학습 전에 확인한다. 새 PC는 --with-cs --with-g2 --with-p3 --with-p8을
   함께 주고 이름은 기본값으로 둔다(P3·P8 이름이 기본값이 아니면 멈춘다). P13 폴더 이름은 고정이다. P8 단계 뒤에 (앞 단계를 모두 주면 번호는 17~19)
23) python src/make_p13_submission.py --repro   (학생m 시드 5개 1800라운드, 정답 = 같은 실행의 P8 교사 OOF → CatBoostm 시드 5개 2400회 → 50:50.
       시드마다 600라운드·1200회 절단 예측이 P8 학생·P3 CatBoost 시드 저장본과 1e-6 kWh 이내가 아니면 멈춘다. 배터리로 확인되면 멈춘다)
24) python src/make_dg_submission.py --src e4csfxgrdcm5_mirror --name e4csfxgrdcm5_mirror_dg
25) 두 P13 폴더마다 검증기 2종 → SHA256 비교에 2개 폴더 추가 (기대 해시는 2026-11-07 생성 파일)
단계가 실패하면(종료 코드 ≠ 0) 그 자리에서 멈춘다. 종료 코드: 0 = 모두 통과·해시 일치, 1 = 단계 실패, 3 = 해시 다름.
"""
from __future__ import annotations
import argparse, hashlib, os, platform, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, PROC, CONF = (os.path.join(ROOT, *p) for p in (("data", "raw"), ("data", "processed"), ("config",)))
SUB = os.path.join(ROOT, "outputs", "submissions")
SEEDS = "7,42,123,2024,31337"
RAW_FILES = ["sites.csv", "smp.csv", "train/generation.parquet", "train/smp.csv", "train/forecast_wa.parquet",
             "train/forecast_wb.parquet", "train/observed_wa.parquet", "train/observed_wb.parquet",
             "test/forecast_wa.parquet", "test/forecast_wb.parquet"]
# config/ 사본 (원본 바이트 SHA256, LF로 맞춘 SHA256)
CONFIG = {"best_stage1_cfg.json": ("7E35B68695EF7C15509531670E097465E7A8687D03E0BA10A3F1431E8F712F07",
                                   "20F269508667AE005B83EDFD85E359CDDF2E71150722E6AB72FD8BA9A132D11F"),
          "composition_mirror.csv": ("CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE",
                                     "89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA")}
# --with-cs에서만 확인하는 config/ 원본 (복사하지 않고 config/에서 바로 읽음)
CONFIG_CS = {"cs_cfg.json": ("C9D2C088539E884D4CCC362339F3D303B7A45C544BEFFCD3DD3C71BF6306A44E",
                             "7989E52DCEB494B14BC774AB17209877662CA7F39C19D0DD0CA11693CAE90A39")}
# --with-fx에서만 확인하는 config/ 원본 (복사하지 않고 config/에서 바로 읽음). 이 파일만 LF로 저장돼 있어 두 해시가 같다
CONFIG_FX = {"csfx_cfg.json": ("9C4ABE69AD56ABFF23F3FE8B1A9A30E0C4EE2E2FA29D76BE031E98D25B56E12E",
                               "9C4ABE69AD56ABFF23F3FE8B1A9A30E0C4EE2E2FA29D76BE031E98D25B56E12E")}
# make_dg_submission의 F1 분기가 [DG-final] 확인에 고정 이름으로 읽는 폴더
FX_NEEDS = ("e4cs5_mirror", "e4cs5_mirror_dg")
# --with-gfs에서만 확인하는 config/ 원본 (복사하지 않고 config/에서 바로 읽음). LF로 저장돼 있어 두 해시가 같다
CONFIG_GFS = {"csfxg_cfg.json": ("754CB910B627190E5341844F4A63D66EF50BA15ACB16055D0795BA9FE30CDBFF",
                                 "754CB910B627190E5341844F4A63D66EF50BA15ACB16055D0795BA9FE30CDBFF")}
# --with-g2에서만 확인하는 config/ 원본 (복사하지 않고 config/에서 바로 읽음). LF로 저장돼 있어 두 해시가 같다
CONFIG_G2 = {"csfxg2_cfg.json": ("29DD7E6489BB5BB8F2EEE6F09696477AC747D2ACB5AF7A06FA440D6223BA89E4",
                                 "29DD7E6489BB5BB8F2EEE6F09696477AC747D2ACB5AF7A06FA440D6223BA89E4")}
# G1·G2의 DG 단계가 고정 이름으로 읽는 폴더 → 읽는 곳 (G2도 같은 폴더를 읽는다)
GFS_NEEDS = {"e4ens5_mirror": "selftest", "e4cs5_mirror": "[DG-final] 확인", "e4cs5_mirror_dg": "[DG-final] 확인"}
# make_p3_submission이 입력으로 읽는 폴더 (이름이 고정돼 있다)
P3_NEEDS = ("e4csfxgr5_mirror",)
# make_p8_submission이 입력으로 읽는 폴더와 CatBoost 시드 저장본 (이름이 고정돼 있다. P3 폴더 이름은 기본값이어야 한다)
P8_NEEDS = ("e4csfxgr5_mirror", "e4csfxgrc5_mirror")
P8_CB_SEEDS = tuple(f"test_pred_cb_e4csfxgrc5_mirror_seed{s}.parquet" for s in SEEDS.split(","))
# make_p13_submission이 읽는 파일 (이름이 고정돼 있다. P3·P8 폴더 이름은 기본값이어야 한다). P13 폴더 이름도 고정이다
P13_NAME, P13_DG_NAME = "e4csfxgrdcm5_mirror", "e4csfxgrdcm5_mirror_dg"
P13_NEEDS = ("e4csfxgrdc5_mirror_dg",)
P13_FILES = (("p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet", "p8_teacher_oof_final_e4csfxgrdc5_mirror.json")
             + tuple(f"test_pred_ds_e4csfxgrdc5_mirror_seed{s}.parquet" for s in SEEDS.split(",")))
REQUIREMENTS = os.path.join(ROOT, "requirements.txt")
# fetch_gfs.py --verify가 쓰는 파일. 줄바꿈을 LF로 고정해 쓰므로 OS와 관계없이 원본 해시로 비교한다 (gfs_features.MANIFEST_SHA256과 같은 값)
GFS_MANIFEST = os.path.join(ROOT, "data", "external", "gfs", "manifest.csv")
GFS_MANIFEST_SHA256 = "55449808E53C1A519128B6B0F99D3A8BF1580E6A40A60E10F426EEF14B779673"
# 2026-10-05·10-11 생성한 제출 파일 (e4ens5_mirror, e4ens5_mirror_dg), 2026-10-23 cs 2종 (e4cs5_mirror, e4cs5_mirror_dg),
# 2026-11-02 F1 2종 (e4csfx5_mirror, e4csfx5_mirror_dg), 2026-11-03 G1 2종 (e4csfxg5_mirror, e4csfxg5_mirror_dg),
# 2026-11-03 G2 2종 (e4csfxgr5_mirror, e4csfxgr5_mirror_dg), 2026-11-05 P3 2종 (e4csfxgrc5_mirror, e4csfxgrc5_mirror_dg). Windows 11, docs/REPRODUCE.md
EXPECTED_OS = "Windows"                              # 기대 해시를 만든 OS (platform.system() 값)
EXPECTED = {("E4", "forecast"): ("E962C6AD12658E4BE6B27DC58481D42EC02A68B982AE3D83573851421788ED1D",
                                 "031DEA44DC7AD02C5197A243BD32E3ECF15C13FEF05436778C69134543B47160"),
            ("E4", "composition"): CONFIG["composition_mirror.csv"],
            ("DG", "forecast"): ("0DE387AB975ECBF49B366F9C2D838F5D28A76E3AB19D27ED96486345AAF977DA",
                                 "0148CDD3B5229A90E83146690CE52AB99CCADF7C92B15CB54D7EE0063EE4AEA0"),
            ("DG", "composition"): CONFIG["composition_mirror.csv"],
            ("CS", "forecast"): ("87CECF396855A091871B780F13CC8A46165FB90E3A1F6BF592E396EDF388A67B",
                                 "D3FD74D9DC3A0F9C1359AF7740072855F9F36EE1B030170545A3B0A82D46A1A5"),
            ("CS", "composition"): CONFIG["composition_mirror.csv"],
            ("CSDG", "forecast"): ("905991F521ACFE5316FB766A6E51F6FC976C7ED3F32B275591A1156AEA0CAF59",
                                   "A91C497A336412ACE229BAFF5F10FF6C4B6C8EA9E49160577BB292F903A608C4"),
            ("CSDG", "composition"): CONFIG["composition_mirror.csv"],
            ("FX", "forecast"): ("A97E8FB1B991341EDD17DB1C13D34214C0248CB8C774F493735ACE88CEAAF5E3",
                                 "46E9B404C7F7C70D6F63752CB44C8E6499FF6733F669BEB88650E8F5AABAE862"),
            ("FX", "composition"): CONFIG["composition_mirror.csv"],
            ("FXDG", "forecast"): ("58A23BEA9ED8D01D6F75D5F6A1C5D6F34835D67465F2C9DE6AB385A079141F00",
                                   "E5B6CCB7650F126A9D6E3B12CE072DAA2BADEBFB6B648F9CC7EFF87918C0FF66"),
            ("FXDG", "composition"): CONFIG["composition_mirror.csv"],
            ("FXG", "forecast"): ("10D96F93B1D8A7065EE7886D8E9973C9E259E57388386D08BF6BB4EDBAF004C4",
                                  "FB9D931341BF22F36D7F311E05BD1F0B78B6A6762D2AA0E1FA70B0C3F230A261"),
            ("FXG", "composition"): CONFIG["composition_mirror.csv"],
            ("FXGDG", "forecast"): ("BAC0FFF0EC5FA962D0AB51776E19FFCDD5209C68EA4AE25B67BD25620660C856",
                                    "ECBBC40EFB52D08ADB319CE6B3C20D39CB8393528DEFF1884A98118640CA0D1F"),
            ("FXGDG", "composition"): CONFIG["composition_mirror.csv"],
            ("FXGR", "forecast"): ("6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D",
                                   "6CE0DF4DB8174B3E1C9FD39F07877B56739A4F35B246F5667AFFB1D2986ECCED"),
            ("FXGR", "composition"): CONFIG["composition_mirror.csv"],
            ("FXGRDG", "forecast"): ("36810B43013421C485106A3ED6804E1B98A01985ADB9F6D238DE89C3CD118D1C",
                                     "B204C1F497BF62BEA88CBCEB7E0AAA0B9F9C027191E710DD7E8B14287ABFBC18"),
            ("FXGRDG", "composition"): CONFIG["composition_mirror.csv"],
            ("P3", "forecast"): ("1C29DD94E19D5A382E26B4241854152EFA9F92B72A7E91586875D27CA0BEB554",
                                 "7B818CFF7683E6558BA8AA5FB74BA7F11E8C8F05CBD6C815B245D20D3E356B5A"),
            ("P3", "composition"): CONFIG["composition_mirror.csv"],
            ("P3DG", "forecast"): ("7D26B6B13153EAC7E97E7E7CF77E775E7B3764995AB3C45D94EB5F688770FB5F",
                                   "B2FC8A9454C68A0CA540FEB275585FECDACCA7F240BD90029FB0EC199FC0FC42"),
            ("P3DG", "composition"): CONFIG["composition_mirror.csv"],
            ("P8", "forecast"): ("760ED735F61E8E1FB8F0DD0EAF0B74667961A9D000196558AD879A272CFAF032",
                                 "B88BD1367A1250188A31385F3F893C3027F127D956722517DFB22B4D30BD6D20"),
            ("P8", "composition"): CONFIG["composition_mirror.csv"],
            ("P8DG", "forecast"): ("B41A651FB824833540E27D4D09E9E2ACCBE78DD9547E1C325BC0B71937FC6B72",
                                   "B50FEF1C23D270BAD963E99B45FED0A33144A623AE7CB7EB870BF23A523CAA28"),
            ("P8DG", "composition"): CONFIG["composition_mirror.csv"],
            ("P13", "forecast"): ("277A03E716A3CC663C9E5736FE9FA23F991D3689256B73B6A97003AFC843801B",
                                  "9D698411B368C996A79FD13EF5E7C929D04E73515F3F1094856824BB2EC5322E"),
            ("P13", "composition"): CONFIG["composition_mirror.csv"],
            ("P13DG", "forecast"): ("24B90D986432B3538CFCB04598458E48ACA73C15E9D849FFBC710CB0D2AB1FA2",
                                    "069F33503C8B2631B575E120B4C3946594E5128A42BE156D36A63C9ED56F61B9"),
            ("P13DG", "composition"): CONFIG["composition_mirror.csv"]}


def hashes(path: str) -> tuple[str, str]:
    b = open(path, "rb").read()
    return hashlib.sha256(b).hexdigest().upper(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest().upper()


def same_os() -> bool:
    """실행 OS가 기대 해시를 만든 OS와 같은지 (같으면 원본 해시로만 비교)."""
    return platform.system() == EXPECTED_OS


def fmt(sec: float) -> str:
    return f"{int(sec // 60)}분 {int(sec % 60):02d}초"


def check_requirements() -> None:
    """--with-p8: requirements.txt의 고정 버전(이름==버전) 전부가 설치 버전과 같아야 한다. 다르거나 없으면 학습 전에 멈춘다."""
    import importlib.metadata as md
    with open(REQUIREMENTS, encoding="utf-8") as fh:
        req = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
    bad = {}
    for k, v in req.items():
        try:
            got = md.version(k)
        except md.PackageNotFoundError:
            got = "없음"
        if got != v:
            bad[k] = f"{got} (고정 {v})"
    if bad:
        sys.exit(f"[중단] requirements.txt 고정 버전과 설치 버전이 다름: {bad} → pip install -r requirements.txt")
    print(f"  requirements.txt {len(req)}개 = 설치 버전 (--with-p8)", flush=True)


def check_p8_needs(made: set, p3_name: str) -> None:
    """--with-p8: make_p8_submission이 입력으로 읽는 G2·P3 폴더와 CatBoost 시드 저장본이 있거나 이번 실행에서 만들어지는지 학습 전에 확인한다."""
    if p3_name != P8_NEEDS[1]:
        sys.exit(f"[중단] --with-p8은 P3 폴더 이름이 기본값 {P8_NEEDS[1]}이어야 한다 (make_p8_submission이 고정 이름으로 읽음): {p3_name}")
    miss = [n for n in P8_NEEDS if n not in made and not os.path.exists(os.path.join(SUB, n, "forecast.csv"))]
    if P8_NEEDS[1] not in made:
        miss += [f for f in P8_CB_SEEDS if not os.path.exists(os.path.join(PROC, f))]
    if miss:
        sys.exit(f"[중단] --with-p8이 입력으로 읽는 폴더·파일 없음: {miss} → --with-g2 --with-p3를 함께 주고 이름은 기본값으로 둔다")
    for n in P8_NEEDS:
        print(f"  {n}: {'이번 실행에서 생성' if n in made else '있음'} (--with-p8, 입력)", flush=True)


def check_p13_needs(made: set, p3_name: str, p8_name: str, p8_dg_name: str) -> None:
    """--with-p13: make_p13_submission이 읽는 P8 교사 OOF·P8 학생 시드·P3 CatBoost 시드 저장본과 e4csfxgrdc5_mirror_dg가 있거나
    이번 실행에서 만들어지는지 학습 전에 확인한다. P3·P8 폴더 이름은 기본값이어야 한다."""
    if p3_name != P8_NEEDS[1] or p8_name != "e4csfxgrdc5_mirror" or p8_dg_name != P13_NEEDS[0]:
        sys.exit(f"[중단] --with-p13은 P3·P8 폴더 이름이 기본값이어야 한다 (make_p13_submission이 고정 이름으로 읽음): {p3_name}, {p8_name}, {p8_dg_name}")
    miss = []
    if p8_dg_name not in made:
        miss += [n for n in P13_NEEDS if not os.path.exists(os.path.join(SUB, n, "composition.csv"))]
        miss += [f for f in P13_FILES if not os.path.exists(os.path.join(PROC, f))]
    if p3_name not in made:
        miss += [f for f in P8_CB_SEEDS if not os.path.exists(os.path.join(PROC, f))]
    if miss:
        sys.exit(f"[중단] --with-p13이 읽는 폴더·파일 없음: {miss} → --with-g2 --with-p3 --with-p8을 함께 주고 이름은 기본값으로 둔다")
    print(f"  P8 교사 OOF·학생 시드·{P13_NEEDS[0]}: {'이번 실행에서 생성' if p8_dg_name in made else '있음'}, "
          f"P3 CatBoost 시드: {'이번 실행에서 생성' if p3_name in made else '있음'} (--with-p13, 입력·절단 대조)", flush=True)


def check_inputs(dry: bool, with_cs: bool = False, with_fx: bool = False, with_gfs: bool = False, with_g2: bool = False, with_p3: bool = False) -> None:
    miss = [f for f in RAW_FILES if not os.path.exists(os.path.join(RAW, f))]
    if miss:
        sys.exit(f"[중단] data/raw 배포 파일 없음: {miss}")
    for name, want in CONFIG.items():
        src, dst = os.path.join(CONF, name), os.path.join(PROC, name)
        if hashes(src)[0] != want[0]:                # config/는 .gitattributes(-text)로 바이트 보존 → 원본 해시
            sys.exit(f"[중단] config/{name} 원본 SHA256이 기대와 다름 ({hashes(src)[0]})")
        if os.path.exists(dst):
            if hashes(dst)[0] != want[0]:            # config/에서 바이트 그대로 복사한 파일 → 원본 해시
                sys.exit(f"[중단] data/processed/{name}가 config/ 사본과 바이트가 다름 → 확인 필요 (덮어쓰지 않음)")
            print(f"  data/processed/{name}: config/ 사본과 같음")
        elif dry:
            print(f"  (dry-run) config/{name} → data/processed/{name} 복사 예정")
        else:
            os.makedirs(PROC, exist_ok=True)
            shutil.copyfile(src, dst)
            print(f"  config/{name} → data/processed/{name} 복사")
    print(f"  data/raw 배포 파일 {len(RAW_FILES)}개 있음, config/ 사본 2개 원본 SHA256 일치", flush=True)
    for flag, table, opt in ((with_cs, CONFIG_CS, "--with-cs"), (with_fx, CONFIG_FX, "--with-fx"), (with_gfs, CONFIG_GFS, "--with-gfs"),
                              (with_g2 or with_p3, CONFIG_G2, "--with-g2" if with_g2 else "--with-p3")):
        if not flag:
            continue
        for name, want in table.items():
            got = hashes(os.path.join(CONF, name))[0]
            if got != want[0]:
                sys.exit(f"[중단] config/{name} 원본 SHA256이 기대와 다름 ({got})")
            print(f"  config/{name} 원본 SHA256 일치 ({opt}, config/에서 바로 읽음)", flush=True)


def check_fx_needs(made: set) -> None:
    """--with-fx: F1 DG 단계가 읽는 cs 폴더가 있거나 이번 실행에서 그 이름으로 만들어지는지 학습 전에 확인한다."""
    miss = [n for n in FX_NEEDS if n not in made and not os.path.exists(os.path.join(SUB, n, "forecast.csv"))]
    if miss:
        sys.exit(f"[중단] --with-fx의 DG 단계가 읽는 폴더 없음: {miss} → --with-cs를 함께 준다 (cs 이름은 기본값)")
    print(f"  {'·'.join(FX_NEEDS)}: " + ("이번 실행에서 생성" if set(FX_NEEDS) <= made else "있음") + " (--with-fx, [DG-final] 확인용)", flush=True)


def check_gfs_needs(made: set, opt: str = "--with-gfs") -> None:
    """--with-gfs·--with-g2: G1·G2 DG 단계가 고정 이름으로 읽는 폴더가 있거나 이번 실행에서 그 이름으로 만들어지는지 학습 전에 확인한다."""
    miss = [n for n in GFS_NEEDS if n not in made and not os.path.exists(os.path.join(SUB, n, "forecast.csv"))]
    if miss:
        sys.exit(f"[중단] {opt}의 DG 단계가 읽는 폴더 없음: {miss} → --with-cs를 함께 주고 --name·--cs-name·--cs-dg-name은 기본값으로 둔다")
    for n, why in GFS_NEEDS.items():
        print(f"  {n}: {'이번 실행에서 생성' if n in made else '있음'} ({opt}, {why}용)", flush=True)


def check_p3_needs(made: set) -> None:
    """--with-p3: make_p3_submission이 입력으로 읽는 G2 폴더가 있거나 이번 실행에서 그 이름으로 만들어지는지 학습 전에 확인한다."""
    miss = [n for n in P3_NEEDS if n not in made and not os.path.exists(os.path.join(SUB, n, "forecast.csv"))]
    if miss:
        sys.exit(f"[중단] --with-p3이 입력으로 읽는 폴더 없음: {miss} → --with-g2를 함께 주고 --g2-name은 기본값으로 둔다")
    for n in P3_NEEDS:
        print(f"  {n}: {'이번 실행에서 생성' if n in made else '있음'} (--with-p3, 입력)", flush=True)


def check_manifest(dry: bool, times: list) -> None:
    """--with-gfs: --verify가 쓴 manifest.csv가 기대 해시와 같아야 학습으로 넘어간다."""
    print("\n== 0c) GFS manifest.csv SHA256 대조 ==", flush=True)
    if dry:
        print(f"  (dry-run) data/external/gfs/manifest.csv 원본 SHA256이 {GFS_MANIFEST_SHA256}와 같아야 학습으로 넘어감", flush=True)
        return
    got = hashes(GFS_MANIFEST)[0] if os.path.exists(GFS_MANIFEST) else "파일 없음"
    if got != GFS_MANIFEST_SHA256:
        summary(times)
        sys.exit(f"[중단] data/external/gfs/manifest.csv 원본 SHA256이 기대와 다름 ({got}) → 학습하지 않음. 기대 {GFS_MANIFEST_SHA256}")
    print(f"  data/external/gfs/manifest.csv 원본 SHA256 일치 ({got[:16]})", flush=True)


def run_step(label: str, args: list[str], dry: bool, times: list) -> None:
    cmd = [sys.executable] + args
    print(f"\n== {label} ==\n  $ python {' '.join(args)}", flush=True)
    if dry:
        return
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
    times.append((label, time.time() - t0, rc))
    print(f"  → 종료 코드 {rc}, {fmt(time.time() - t0)}", flush=True)
    if rc != 0:
        summary(times)
        sys.exit(f"[중단] {label} 실패 (종료 코드 {rc})")


def summary(times: list) -> None:
    print("\n=== 단계별 소요 시간 ===")
    for label, sec, rc in times:
        print(f"  {label:<42} {fmt(sec):>9}  종료 코드 {rc}")
    print(f"  {'합계':<42} {fmt(sum(t[1] for t in times)):>9}", flush=True)


def check_steps(step: str, folders: list[str], dry: bool, times: list) -> None:
    """제출 폴더마다 check_submission + 공식 검증기."""
    for n in folders:
        d = f"outputs/submissions/{n}"
        run_step(f"{step}) 검사 check_submission ({n})", ["src/check_submission.py", d], dry, times)
        run_step(f"{step}) 공식 검증기 official_validator ({n})",
                 ["tools/official_validator.py", "--composition", f"{d}/composition.csv",
                  "--forecast", f"{d}/forecast.csv", "--data", "data/raw"], dry, times)


def compare(names: dict) -> bool:
    made = "2026-10-05·10-11" + ("·10-23" if "CS" in names else "") + ("·11-02" if "FX" in names else "") + ("·11-03" if "FXG" in names or "FXGR" in names else "") + ("·11-05" if "P3" in names else "") + ("·11-06" if "P8" in names else "") + ("·11-07" if "P13" in names else "")
    print(f"\n=== SHA256 비교 (기대값 = {made} {EXPECTED_OS}에서 생성한 제출 파일) ===")
    raw_mode = same_os()
    if raw_mode:
        print(f"  실행 OS {platform.system()} = 기대 해시 OS → 원본 해시가 같아야 통과 (LF 해시만 같으면 실패)")
    else:
        print(f"  [주의] OS가 달라 줄바꿈 맞춘 해시로 비교 (기대 해시 OS {EXPECTED_OS}, 실행 OS {platform.system()})")
    ok = True
    for (role, kind), (w_raw, w_lf) in EXPECTED.items():
        if role not in names:                        # 기본 실행은 E4·DG만
            continue
        got_raw, got_lf = hashes(os.path.join(SUB, names[role], f"{kind}.csv"))
        same = got_raw == w_raw if raw_mode else got_lf == w_lf
        ok &= same
        print(f"  {names[role]}/{kind}.csv  원본 {got_raw[:16]} (기대 {w_raw[:16]}) | LF {got_lf[:16]} (기대 {w_lf[:16]})"
              f" → {'일치' if same else '다름'} ({'원본' if raw_mode else 'LF'} 해시 기준)")
    if not ok:
        print("  해시가 다르면 docs/REPRODUCE.md '해시가 다를 때'를 따른다 (forecast_kwh 최대 절대 차이 확인).")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e4ens5_mirror", help="E4 제출 폴더 이름")
    ap.add_argument("--dg-name", default="e4ens5_mirror_dg", help="DG 제출 폴더 이름")
    ap.add_argument("--skip-preprocess", action="store_true", help="data/processed가 이미 있으면 전처리 건너뜀")
    ap.add_argument("--dry-run", action="store_true", help="실행할 명령만 출력")
    ap.add_argument("--with-cs", action="store_true", help="기본 단계 뒤에 청천 기준 목표(cs) 제출 2종도 생성·비교")
    ap.add_argument("--cs-name", default="e4cs5_mirror", help="cs 제출 폴더 이름 (--with-cs)")
    ap.add_argument("--cs-dg-name", default="e4cs5_mirror_dg", help="cs+DG 제출 폴더 이름 (--with-cs)")
    ap.add_argument("--with-fx", action="store_true", help="위 단계 뒤에 cs+F1 제출 2종도 생성·비교. e4cs5_mirror·e4cs5_mirror_dg 필요")
    ap.add_argument("--fx-name", default="e4csfx5_mirror", help="cs+F1 제출 폴더 이름 (--with-fx)")
    ap.add_argument("--fx-dg-name", default="e4csfx5_mirror_dg", help="cs+F1+DG 제출 폴더 이름 (--with-fx)")
    ap.add_argument("--with-gfs", action="store_true", help="GFS 받기·점검 후 위 단계 뒤에 cs+F1+G1 제출 2종도 생성·비교. e4ens5_mirror·e4cs5_mirror·e4cs5_mirror_dg 필요")
    ap.add_argument("--gfs-name", default="e4csfxg5_mirror", help="cs+F1+G1 제출 폴더 이름 (--with-gfs)")
    ap.add_argument("--gfs-dg-name", default="e4csfxg5_mirror_dg", help="cs+F1+G1+DG 제출 폴더 이름 (--with-gfs)")
    ap.add_argument("--with-g2", action="store_true", help="GFS 받기·점검 후 위 단계 뒤에 cs+F1+G2 제출 2종도 생성·비교. e4ens5_mirror·e4cs5_mirror·e4cs5_mirror_dg 필요")
    ap.add_argument("--g2-name", default="e4csfxgr5_mirror", help="cs+F1+G2 제출 폴더 이름 (--with-g2)")
    ap.add_argument("--g2-dg-name", default="e4csfxgr5_mirror_dg", help="cs+F1+G2+DG 제출 폴더 이름 (--with-g2)")
    ap.add_argument("--with-p3", action="store_true", help="GFS 받기·점검 후 위 단계 뒤에 G2 + CatBoost 50:50 결합 제출 2종도 생성·비교. e4csfxgr5_mirror·e4ens5_mirror·e4cs5_mirror·e4cs5_mirror_dg 필요")
    ap.add_argument("--p3-name", default="e4csfxgrc5_mirror", help="결합 제출 폴더 이름 (--with-p3)")
    ap.add_argument("--p3-dg-name", default="e4csfxgrc5_mirror_dg", help="결합+DG 제출 폴더 이름 (--with-p3)")
    ap.add_argument("--with-p8", action="store_true", help="위 단계 뒤에 증류 학생 + CatBoost 50:50 결합 제출 2종도 생성·비교 (리더보드 9회차). e4csfxgr5_mirror·e4csfxgrc5_mirror 필요")
    ap.add_argument("--p8-name", default="e4csfxgrdc5_mirror", help="증류 결합 제출 폴더 이름 (--with-p8)")
    ap.add_argument("--p8-dg-name", default="e4csfxgrdc5_mirror_dg", help="증류 결합+DG 제출 폴더 이름 (--with-p8)")
    ap.add_argument("--with-p13", action="store_true", help="위 단계 뒤에 학습량 결합 제출 2종(e4csfxgrdcm5_mirror·_dg, 이름 고정)도 생성·비교 (리더보드 10회차). P8 교사 OOF·학생·P3 CatBoost 시드 저장본 필요")
    a = ap.parse_args()
    names = {"E4": a.name, "DG": a.dg_name}
    extra = ""
    if a.with_cs:
        names.update(CS=a.cs_name, CSDG=a.cs_dg_name)
        extra = f", cs {a.cs_name}, cs+DG {a.cs_dg_name}"
    if a.with_fx:
        names.update(FX=a.fx_name, FXDG=a.fx_dg_name)
        extra += f", cs+F1 {a.fx_name}, cs+F1+DG {a.fx_dg_name}"
    if a.with_gfs:
        names.update(FXG=a.gfs_name, FXGDG=a.gfs_dg_name)
        extra += f", cs+F1+G1 {a.gfs_name}, cs+F1+G1+DG {a.gfs_dg_name}"
    if a.with_g2:
        names.update(FXGR=a.g2_name, FXGRDG=a.g2_dg_name)
        extra += f", cs+F1+G2 {a.g2_name}, cs+F1+G2+DG {a.g2_dg_name}"
    if a.with_p3:
        names.update(P3=a.p3_name, P3DG=a.p3_dg_name)
        extra += f", P3 {a.p3_name}, P3+DG {a.p3_dg_name}"
    if a.with_p8:
        names.update(P8=a.p8_name, P8DG=a.p8_dg_name)
        extra += f", P8 {a.p8_name}, P8+DG {a.p8_dg_name}"
    if a.with_p13:
        names.update(P13=P13_NAME, P13DG=P13_DG_NAME)
        extra += f", P13 {P13_NAME}, P13+DG {P13_DG_NAME}"
    print(f"재현 실행: E4 {a.name}, DG {a.dg_name}{extra}, 시드 {SEEDS} | Python {sys.version.split()[0]}", flush=True)
    for n in names.values():
        if os.path.exists(os.path.join(SUB, n)) and not a.dry_run:
            sys.exit(f"[중단] 출력 폴더가 이미 있음 (덮어쓰지 않음): outputs/submissions/{n} → 다른 이름을 --name·--dg-name으로")

    print("\n== 0) 입력 확인 ==", flush=True)
    check_inputs(a.dry_run, a.with_cs, a.with_fx, a.with_gfs, a.with_g2, a.with_p3 or a.with_p8 or a.with_p13)
    if a.with_p8 or a.with_p13:
        check_requirements()
    if a.with_fx:
        check_fx_needs({a.cs_name, a.cs_dg_name} if a.with_cs else set())
    if a.with_gfs or a.with_g2 or a.with_p3 or a.with_p8 or a.with_p13:
        check_gfs_needs({a.name, a.dg_name} | ({a.cs_name, a.cs_dg_name} if a.with_cs else set()),
                        "·".join(o for o, f in (("--with-gfs", a.with_gfs), ("--with-g2", a.with_g2), ("--with-p3", a.with_p3), ("--with-p8", a.with_p8),
                                                ("--with-p13", a.with_p13)) if f))
    if a.with_p3:
        check_p3_needs({a.g2_name, a.g2_dg_name} if a.with_g2 else set())
    if a.with_p8:
        check_p8_needs(({a.g2_name} if a.with_g2 else set()) | ({a.p3_name} if a.with_p3 else set()), a.p3_name)
    if a.with_p13:
        check_p13_needs(({a.p3_name} if a.with_p3 else set()) | ({a.p8_dg_name} if a.with_p8 else set()), a.p3_name, a.p8_name, a.p8_dg_name)
    times: list = []
    if a.with_gfs or a.with_g2 or a.with_p3 or a.with_p8 or a.with_p13:   # 받기 실패·해시 불일치를 학습 전에 잡는다. 출력 폴더가 생기기 전이라 같은 명령으로 다시 시작할 수 있다. 둘 다 주면 한 번만
        run_step("0a) GFS 받기 fetch_gfs (이미 받은 실행은 건너뜀)", ["src/fetch_gfs.py"], a.dry_run, times)
        run_step("0b) GFS 저장본 점검 fetch_gfs --verify", ["src/fetch_gfs.py", "--verify"], a.dry_run, times)
        check_manifest(a.dry_run, times)
    if not a.skip_preprocess:
        run_step("1) 전처리 preprocess", ["src/preprocess.py"], a.dry_run, times)
    run_step("2) 전체 기간 재학습·평가 구간 예측 train_final",
             ["src/train_final.py", "--name", a.name, "--cfg", "data/processed/best_stage1_cfg.json",
              "--composition", "data/processed/composition_mirror.csv", "--seeds", SEEDS, "--local-s", "NA(run_all)"],
             a.dry_run, times)
    run_step("3) [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.name, "--name", a.dg_name],
             a.dry_run, times)
    check_steps("4", [a.name, a.dg_name], a.dry_run, times)
    if a.with_cs:
        run_step("5) 청천 기준 목표(cs) 전체 기간 재학습·평가 구간 예측 train_final",
                 ["src/train_final.py", "--name", a.cs_name, "--cfg", "config/cs_cfg.json",
                  "--composition", "data/processed/composition_mirror.csv", "--seeds", SEEDS, "--local-s", "NA(run_all)"],
                 a.dry_run, times)
        run_step("6) cs [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.cs_name,
                                                        "--name", a.cs_dg_name], a.dry_run, times)
        check_steps("7", [a.cs_name, a.cs_dg_name], a.dry_run, times)
    if a.with_fx:
        n = 8 if a.with_cs else 5
        run_step(f"{n}) cs+F1 전체 기간 재학습·평가 구간 예측 train_final",
                 ["src/train_final.py", "--name", a.fx_name, "--cfg", "config/csfx_cfg.json",
                  "--composition", "data/processed/composition_mirror.csv", "--seeds", SEEDS, "--local-s", "NA(run_all)"],
                 a.dry_run, times)
        run_step(f"{n + 1}) F1 [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.fx_name,
                                                              "--name", a.fx_dg_name], a.dry_run, times)
        check_steps(str(n + 2), [a.fx_name, a.fx_dg_name], a.dry_run, times)
    if a.with_gfs:
        n = 5 + (3 if a.with_cs else 0) + (3 if a.with_fx else 0)
        run_step(f"{n}) cs+F1+G1 전체 기간 재학습·평가 구간 예측 train_final",
                 ["src/train_final.py", "--name", a.gfs_name, "--cfg", "config/csfxg_cfg.json",
                  "--composition", "data/processed/composition_mirror.csv", "--seeds", SEEDS, "--local-s", "NA(run_all)"],
                 a.dry_run, times)
        run_step(f"{n + 1}) G1 [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.gfs_name,
                                                              "--name", a.gfs_dg_name], a.dry_run, times)
        check_steps(str(n + 2), [a.gfs_name, a.gfs_dg_name], a.dry_run, times)
    if a.with_g2:
        n = 5 + (3 if a.with_cs else 0) + (3 if a.with_fx else 0) + (3 if a.with_gfs else 0)
        run_step(f"{n}) cs+F1+G2 전체 기간 재학습·평가 구간 예측 train_final",
                 ["src/train_final.py", "--name", a.g2_name, "--cfg", "config/csfxg2_cfg.json",
                  "--composition", "data/processed/composition_mirror.csv", "--seeds", SEEDS, "--local-s", "NA(run_all)"],
                 a.dry_run, times)
        run_step(f"{n + 1}) G2 [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.g2_name,
                                                              "--name", a.g2_dg_name], a.dry_run, times)
        check_steps(str(n + 2), [a.g2_name, a.g2_dg_name], a.dry_run, times)
    if a.with_p3:
        n = 5 + (3 if a.with_cs else 0) + (3 if a.with_fx else 0) + (3 if a.with_gfs else 0) + (3 if a.with_g2 else 0)
        run_step(f"{n}) G2 + CatBoost 결합 전체 기간 학습·평가 구간 예측 make_p3_submission",
                 ["src/make_p3_submission.py", "--name", a.p3_name, "--repro"], a.dry_run, times)
        run_step(f"{n + 1}) P3 [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.p3_name,
                                                              "--name", a.p3_dg_name], a.dry_run, times)
        check_steps(str(n + 2), [a.p3_name, a.p3_dg_name], a.dry_run, times)
    if a.with_p8:
        n = 5 + 3 * sum([a.with_cs, a.with_fx, a.with_gfs, a.with_g2, a.with_p3])
        run_step(f"{n}) 증류(교사 OOF → 학생 5시드) + CatBoost 결합 make_p8_submission",
                 ["src/make_p8_submission.py", "--name", a.p8_name, "--repro"], a.dry_run, times)
        run_step(f"{n + 1}) P8 [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.p8_name,
                                                              "--name", a.p8_dg_name], a.dry_run, times)
        check_steps(str(n + 2), [a.p8_name, a.p8_dg_name], a.dry_run, times)
    if a.with_p13:
        n = 5 + 3 * sum([a.with_cs, a.with_fx, a.with_gfs, a.with_g2, a.with_p3, a.with_p8])
        run_step(f"{n}) 학습량(학생m 1800라운드 5시드 + CatBoostm 2400회 5시드) 결합 make_p13_submission",
                 ["src/make_p13_submission.py", "--repro"], a.dry_run, times)
        run_step(f"{n + 1}) P13 [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", P13_NAME,
                                                               "--name", P13_DG_NAME], a.dry_run, times)
        check_steps(str(n + 2), [P13_NAME, P13_DG_NAME], a.dry_run, times)
    if a.dry_run:
        return 0
    summary(times)
    return 0 if compare(names) else 3


if __name__ == "__main__":
    sys.exit(main())
