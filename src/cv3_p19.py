"""[P19] 신경망 학생: P11 신경망 N과 구조·전처리·학습 설정이 같고 학습 정답만 교사 OOF ŷ_T로 바꾼 N′. P19 = (학생m + CatBoostm + N′) ÷ 3, 그 뒤 DG.
규칙: CLAUDE.md [P19-SCREEN]·[P19]·[P19-SUB]·[P19-LB] (2026-11-10 21:42 실행 전 고정, 커밋 758fc8a). 설계·계산 순서: 그 커밋의 docs/PLAN_p19_20261110.md.
비교 기준은 로컬 기준 P13+DG(cv3_p13 저장 예측 4칸, 4칸 평균 128.834M).

    python src/cv3_p19.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)
    python src/cv3_p19.py --run --no-other-training           # 사전 확인 → 1단계(fold2·S1, fold3·S1 + 결정성) → 선별 보고 → 통과 + 사전 승인이면 2단계(S2 두 칸) → 판정 v2 보고 (기록 없음)
    python src/cv3_p19.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p19.py --screen-report [--log]             # 저장본으로 선별 보고 (--log: 1단계에서 닫을 때 memo:신경망 학생 P19 선별 판정)
    python src/cv3_p19.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p19:P19:<세트>:<fold>, memo:신경망 학생 P19 판정)

N′: cv3_p11.fit_nn 그대로(NN 설정, Prep, 홀드아웃 61일 A단계 → E* → B단계, torch 2.15.0 CPU, 스레드 8·interop 1·결정성).
  pipeline.train_predict 안 fit만 hook으로 바꾼다(pipeline.py·cv3_p11.py·cv3_p8.py·cv3_p16.py는 고치지 않는다).
학습 정답 (학습 구간 값만, 학습 정답에만 쓰임):
  ŷ_T = 교사 OOF 저장본(cv3_p8.run_teacher 저장본, 교사는 다시 학습하지 않는다)의 y_teacher. 교사 kWh 예측 ÷ 설비용량을 0~1.2로 자른 float32(이용률).
  넣는 행 = P13 학생m과 같다(cv3_p8.set_student_y: 학습 프레임 round 17의 y 자리 중 교사 행이고 exclude 아닌 행).
  그 뒤 cs 변환(y ÷ cs 분모, 0~3)·가중치·학습 행·클립은 pipeline.train_predict 같은 코드다. 홀드아웃 지표와 E*도 교체된 정답 기준이다.
피처 생성 시각·원천 종류: G2 163열 그대로다(예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  새 피처·외부 자료·패키지·다운로드는 없다. 평가 구간 실적·SMP·실측은 읽지 않는다. 사전학습 가중치는 없다(무작위 초기화).
확인: 칸마다 교사 OOF 저장본 y 열 = 학습 프레임 실적, 학습 행 y = ŷ_T, 학습 뒤 y 원복(해시). 학습마다 신경망에 들어간 정답 = clip(ŷ_T ÷ cs 분모, 0, 3)
  (X.index 기준, 값이 정확히 같음), X.index = 학습 행 위치, 피처 = G2 163열 해시, 학습 뒤 pipeline.fit 원래 함수. 결정성: fold3·S1 시드 2024 2회(값·파일 해시 같음).
torch는 함수 안에서 불러온다(cv3_p11과 같음, requirements.txt 밖). 구조·학습 설정·정답·비율·시드·문턱을 바꾸는 명령줄 인자는 없다. 제출 파일은 만들지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2nt_<세트>_<fold>[_seed<시드>[_rep]].parquet·.json,
  outputs/p19_fold_times.csv, p19_determinism.csv, p19_label.json, p19_screen.txt, p19_report.txt, p19_status.txt, p19_run.log, p19_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, hashlib, json, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, load_saved, pred_path, run_fold
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, EXIT_WARN, TRAIN_END,
                    Tee, append_csv, attach_fx, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_p2 import dg_apply
import cv3_p3 as C3
from cv3_p3 import FEATS_SHA, N_G2, feats_sha, meta_path, rho_mid
import cv3_p5 as Q5
from cv3_p6 import sub_threshold, sub_gate, remaining_submissions
import cv3_p8 as Q8
import cv3_p11 as C11
import cv3_p13 as N13
import cv3_p14 as N14
import cv3_p16 as N16
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
STM_TAG, CBM_TAG = N13.STM_TAG, N13.CBM_TAG           # P13 저장 예측 "E4csF1G2dsm"·"E4csF1G2cbm" (기준이자 후보의 두 몫, 새 학습 없음)
NN_TAG = C11.TAG                                      # P11 신경망 저장 예측 "E4csF1G2nn" (참고 비교)
TAG = "E4csF1G2nt"                                    # N′ 저장 예측 (n = 신경망, t = 교사 정답)
NN_FIXED = {"hidden": (256, 256, 128), "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch": 2048, "max_epochs": 60, "patience": 6,
            "clip_z": 10.0, "std_floor": 1e-12, "holdout_days": 61, "threads": 8, "interop": 1}    # = cv3_p11.NN ([P11-SCREEN] 고정, 바꾸지 않음)
RULE_KEY = "[P19-SCREEN] 신경망 학생 1단계 선별 (2026-11-10 21:42 실행 전 고정"
RULE_KEY2 = "[P19] 신경망 학생 결합 판정 (2026-11-10 21:42 실행 전 고정"
RULE_COMMIT = "758fc8a"
CHANGE_TEXT = "학습 정답만 교사 OOF ŷ_T(저장본 p8_teacher_oof_<세트>_<fold> 그대로, 교사는 다시 학습하지 않는다)로 바꾼 모델이다"
PLACE_TEXT = "정답을 넣는 행은 P13 학생m과 같다(cv3_p8.set_student_y: 학습 프레임 round 17의 y 자리 중 교사 행이고 exclude 아닌 행)"
BLEND_TEXT = "P19 = (학생m + CatBoostm + N′) ÷ 3, 그 뒤 DG(s·t̄는 cv3_dg.slope_s·t_bar), 비율 1/3 고정"
SCREEN_TEXT = ("선별 문턱: 두 칸 평균 ΔW < −500,000원(−500,000원 정확히는 불통과)이고 fold2·S1 ΔW ≤ +300,000원(+300,000원 정확히는 통과)일 때만 "
               "2단계로 간다")
LABEL_TEXT = "신경망에 들어간 학습 정답 = clip(ŷ_T ÷ cs 분모, 0, 3)(X.index 기준, 값이 정확히 같음)"
DET_TEXT = "결정성 확인: fold3·S1 시드 2024를 한 번 더 학습해 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다"
STAGE2_TEXT = "(사용자 사전 승인 2026-11-10, 결과 전: 1단계가 문턱을 통과하면 승인 없이 2단계를 이어서 실행하고 판정까지 기록한다"
SUB_APPROVAL = "(사용자 사전 승인 2026-11-10, 결과 전: 판정이 생성 조건을 충족하면 승인 없이 제출 파일을 만들고 [P19-SUB] 점검까지 한다"
# [P19-SUB] 학생m 재사용: 10회차 생성 때 저장된 시드별 예측 (2026-11-10 규칙 고정 전에 존재·SHA256 확인). CatBoostm은 cv3_p16.CBM10_SHA256
DSM10_SHA256 = {7: "79CE50723674FF4653ECBDDB6D27836915DFE1601EF525D563536389D23F0725",
                42: "11DA421E82FBFF3B48510A4036EE07E2A324768D9C9C69691090BE3C712390E6",
                123: "C2328FCC22495415788B428E1044290B73701F30593AC65D830A3876B9414331",
                2024: "B60A19DE1289B67B158562B699D05847151942F1BC88C30F6324C52261CDE8E0",
                31337: "FDE306B5EFF61E5598512F9140F7624B0DB6AAF057FF29E2314F4CC7A1DABB6C"}
RULE_TEXTS = (RULE_KEY, RULE_KEY2, CHANGE_TEXT, PLACE_TEXT, BLEND_TEXT, SCREEN_TEXT, LABEL_TEXT, DET_TEXT, STAGE2_TEXT, SUB_APPROVAL, *DSM10_SHA256.values())
SCREEN_MEAN_THR = -500_000.0          # 원. 두 칸 평균 ΔW가 미만(<)이면 통과, −500,000원 정확히는 불통과
SCREEN_F2_MAX = 300_000.0             # 원. fold2·S1 ΔW가 이하(≤)이면 통과, +300,000원 정확히는 통과
SCREEN_CELLS = [("S1", "fold2"), ("S1", "fold3")]
STAGE2_CELLS = [("S2", "fold2"), ("S2", "fold3")]
DET_CELL, DET_SEED = ("S1", "fold3"), 2024
P13_MEAN_M = 128.834
G2_CHECK_SEED = 2024
MEMO = "memo:신경망 학생 P19 판정"
MEMO_SCREEN = "memo:신경망 학생 P19 선별 판정"
MODEL_NAME = "N′"

TIMES = f"{OUTD}/p19_fold_times.csv"
DET_CSV = f"{OUTD}/p19_determinism.csv"
LABEL_JSON = f"{OUTD}/p19_label.json"
SCREEN_OUT = f"{OUTD}/p19_screen.txt"
REPORT_OUT = f"{OUTD}/p19_report.txt"
STATUS = f"{OUTD}/p19_status.txt"
AV_REPORT = f"{OUTD}/p19_availability_report.csv"
RUNLOG = f"{OUTD}/p19_run.log"
LAST = ["시작 전"]
Y0_SHA = [None]                       # 학습 프레임 원래 정답 y(실적)의 해시
YT_SHA = [None]                       # 지금 칸의 교사 정답을 넣은 y 전체의 해시


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def power_ok() -> bool:
    ok = on_ac_power() is True
    if not ok:
        status(f"중단: 학습 중 전원 끊김 ({power_str()})")
        print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 시드 저장본은 남음, --resume으로 이어서 가능", flush=True)
    return ok


def fold_of(name: str) -> tuple:
    return next(x for x in FOLDS if x[0] == name)


def seed_path(s: str, fold: str, seed: int, rep: bool = False) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}_seed{seed}{'_rep' if rep else ''}.parquet"


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------- 판정에 쓰는 수식 (이 함수들로만 계산한다)
def screen_pass(dw_mean: float, dw_f2: float) -> bool:
    """[P19-SCREEN] 두 칸 평균 ΔW < −500,000원(경계 불통과) 그리고 fold2·S1 ΔW ≤ +300,000원(경계 통과). 단위 원, P13+DG 대비."""
    return bool(dw_mean < SCREEN_MEAN_THR and dw_f2 <= SCREEN_F2_MAX)


# ---------------------------------------------------------------- 정답 교체 (cv3_p8.set_student_y와 같은 행)
def swap_label(F: dict, m: np.ndarray, yT: np.ndarray, start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """F[17].y의 교사 행(m) 중 exclude 아닌 행을 ŷ_T로 바꾼다(cv3_p8.set_student_y 그대로). 반환 (원래 y, 바꾼 y 전체, 학습 행 표시).
    학습 행(ts < start, exclude 아님) = 교사 행 중 exclude 아닌 행, 학습 행 y = ŷ_T, 나머지 행 y = 원래 값이 아니면 ValueError (그때 y는 되돌린다)."""
    yT = np.asarray(yT, dtype="float32")
    if not np.isfinite(yT).all() or (yT < 0).any() or (yT > Q8.YT_MAX).any():
        raise ValueError(f"ŷ_T가 0~{Q8.YT_MAX} 이용률이 아님 (결측 또는 범위 밖)")
    idx = np.flatnonzero(m)
    if len(idx) != len(yT):
        raise ValueError(f"교사 행 {len(idx):,} ≠ ŷ_T {len(yT):,}")
    y0 = Q8.set_student_y(F, m, yT)
    try:
        y1 = F[17].y.to_numpy(dtype="float32").copy()
        tr = ((F[17].ts < start) & ~F[17].exclude).to_numpy()
        trm = ~F[17].exclude.to_numpy()[idx]
        if not np.array_equal(np.flatnonzero(tr), idx[trm]):
            raise ValueError("학습 행이 교사 행 중 exclude 아닌 행과 다름")
        if not np.array_equal(y1[tr], yT[trm]):
            raise ValueError("학습 행의 y가 ŷ_T와 다름")
        if not np.array_equal(y1[~tr], y0[~tr]):
            raise ValueError("학습 행 밖의 y가 바뀜")
    except ValueError:
        F[17]["y"] = y0
        raise
    return y0, y1, tr


# ---------------------------------------------------------------- 학습 (P11 신경망 경로, 정답 도달 확인)
def train_predict_nt(cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, expect_last: datetime.date,
                     y_expect: np.ndarray, verbose: str = "", max_epochs: int | None = None) -> tuple:
    """pipeline.train_predict를 그대로 부르고 그 안의 fit만 cv3_p11.fit_nn으로 바꾼다(cv3_p11.train_predict_nn과 같은 hook에 정답 도달 확인을 더함).
    y_expect = TR[17] 행 순서의 학습 정답 전체(이용률). 학습 뒤 원래 fit으로 되돌린다(예외가 나도).
    반환 (예측, 모델, 피처, 정보). 정답·행이 어긋나면 ValueError. max_epochs는 selftest 전용(실제 경로는 넘기지 않는다)."""
    torch = C11.load_torch()
    info = {"torch_setup": C11.torch_setup(torch), "fit": 0.0, "predict": 0.0}
    ts_all = TR[17].ts.reset_index(drop=True)
    ghi = TR[17].ghi_cs.to_numpy()
    yexp = np.asarray(y_expect)
    if len(yexp) != len(TR[17]):
        raise ValueError(f"정답 길이 {len(yexp):,} ≠ 학습 프레임 {len(TR[17]):,}")
    cache = {}

    class Timed:
        def __init__(self, m):
            self.m = m

        def predict(self, X):
            t0 = time.time()
            p = self.m.predict(X)
            info["predict"] += time.time() - t0
            return p

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=P.N_ROUNDS):
        if objective != "l1" or (params or {}).get("seed") != seed or w is None:
            raise ValueError(f"G2 경로가 아님: objective {objective}, params {params}")
        if "m" in cache:
            raise ValueError("fit이 두 번 불림 (mode both는 한 번)")
        idx = X.index.to_numpy()
        if not np.array_equal(idx, np.flatnonzero(tr_mask)):
            raise ValueError("X.index ≠ 학습 행 위치 (행 순서가 바뀜)")
        d = P.cs_denom(pd.DataFrame({"ghi_cs": ghi[idx]}))
        expect = np.clip(yexp[idx] / d, 0.0, P.CS_RATIO_MAX)
        if not np.array_equal(np.asarray(y, dtype="float64"), expect):
            raise ValueError("신경망에 들어간 학습 정답 ≠ clip(ŷ_T ÷ cs 분모, 0, 3)")
        hold, txt = C11.holdout_split(ts_all.iloc[idx], expect_last)
        info["holdout"] = txt
        t0 = time.time()
        m, fi = C11.fit_nn(torch, X.to_numpy(dtype="float32"), y, w, seed, hold, max_epochs=max_epochs, verbose=verbose)
        info["fit"] += time.time() - t0
        info.update(fi)
        info["label_rows"] = int(len(idx))
        cache["m"] = Timed(m)
        return cache["m"]

    orig = P.fit
    P.fit = hook
    try:
        p, models, feats = P.train_predict({**cfg, "params": {"seed": seed}}, TR, PR, tr_mask, smp, return_models=True)
    finally:
        P.fit = orig
    if len(models) != 1:
        raise ValueError(f"mode both가 아니라 모델이 {len(models)}개")
    info["pred_only_nan_cols"] = models[0].m.other_nan
    return np.asarray(p, dtype="float64"), models[0].m, feats, info


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in RULE_TEXTS + tuple(N16.CBM10_SHA256.values()):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    g2 = C3.g2_cfg_plan()
    f = P.feats_for(g2)
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or g2.get("target") != "cs" or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]
            or C11.NN != NN_FIXED or Q8.YT_MAX != 1.2 or P.CS_RATIO_MAX != 3.0 or STM_TAG != "E4csF1G2dsm" or CBM_TAG != "E4csF1G2cbm"):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 목표 {g2.get('target')}, 시드 {SETS}, 신경망 설정 {C11.NN}")
    done(f"규칙 확인: 피처 {len(f)}개(G2 해시), 목표 cs, N′ = cv3_p11 신경망(은닉층 {C11.NN['hidden']}, 홀드아웃 {C11.NN['holdout_days']}일) + 정답 ŷ_T, "
         f"P19 = (학생m + CatBoostm + N′) ÷ 3 + DG, 문턱 평균 ΔW < {SCREEN_MEAN_THR / M_:+.1f}M 그리고 fold2·S1 ΔW ≤ {SCREEN_F2_MAX / M_:+.1f}M (P13+DG 대비)")
    done(f"버전: {Q5.check_versions()}")
    done(C11.check_torch(C11.load_torch()))
    m = Q5.make_fit("p3", iterations=2)(pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=list("abc")).astype("float32"),
                                        np.random.default_rng(1).normal(size=200), None, 1)
    bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("p3"), "iterations": 2, "random_seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] P3 CatBoost 설정이 규칙과 다름: {bad}")
    done("P3 CatBoost 설정 확인 (기본값 포함, 저장 예측을 만든 설정)")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임, 실적, G2 cfg)."""
    check_rule()
    if on_ac_power() is not True:
        sys.exit(f"[사전 확인 실패] 전원 상태: {power_str()}")
    done(f"전원: {power_str()}")
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    N14.check_p13_base(par, mirror, cap, smp, smp_df, log)      # P13+DG 4칸 = 로그 cv3p13(1원 이내), 4칸 평균 128.834M, 세트 파일 8개 설정, 교사 OOF 저장본 4칸
    done("기준 P13+DG 확인 (cv3_p14.check_p13_base, 세트 파일 8개 설정·교사 OOF 저장본 4칸 포함)")
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")
    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    if abs(W - ref) >= 0.5 or round(ref / M_, 6) != REPRO_REF_M:
        sys.exit(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {W - ref:+,.3f}원)")
    done(f"E4 시드 42 fold1 재현: {W / M_:.6f}M, 로그와 차이 {W - ref:+.3f}원 ({fmt(time.time() - tf)})")
    del va
    import train_final as TF
    from check_availability import availability
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)
    cfg = add_g2_to_cfg(cfg, F, PR)
    feats = P.feats_for(cfg)
    if (len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA or "teacher_obs" in cfg or "n_rounds" in cfg or "params" in cfg
            or cfg.get("target") != "cs"):
        sys.exit("[사전 확인 실패] G2 피처 이름·순서·목표가 다르거나 교사 플래그·라운드·params 키가 있음")
    Q8.student_cfg(cfg)
    Q8.frames_clean(F)
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2, 목표 cs, 실측 열 없음")
    P.check_no_leak(feats, cfg, F, PR, where="P19 사전 확인")
    done(f"누출 검사 통과: 입력 {len(feats)}개")
    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (G2 설정)")
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음:", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과 (G2 163열): 실패 없음, 경고 없음")
    del PR
    gc.collect()
    Y0_SHA[0] = arr_sha(F[17].y.to_numpy(dtype="float32"))
    N16.teacher_checks(F)                                        # 교사 OOF 4칸·제출용 저장본의 y 열 = 학습 프레임 실적 (읽기만)
    t3 = time.time()
    _, s2, e2 = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, s2, e2, smp)
    d = Q5.compare_g2(va, load_saved("E4csF1G2", "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    if P.fit.__name__ != "fit":
        sys.exit("[사전 확인 실패] pipeline.fit이 원래 함수가 아님")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} G2 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t3)}), pipeline.fit 원래 함수")
    if arr_sha(F[17].y.to_numpy(dtype="float32")) != Y0_SHA[0]:
        sys.exit("[사전 확인 실패] 사전 확인 중 정답 y가 바뀜")
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 칸 학습
def now_meta(extra: dict | None = None) -> dict:
    base = {"model": "N′ (P11 신경망 경로, 정답 = 교사 OOF)", "torch": C11.TORCH_VER, "nn": {k: list(v) if isinstance(v, tuple) else v for k, v in NN_FIXED.items()},
            "target": "cs", "label": "teacher_oof", "n_feats": N_G2, "feats_sha": FEATS_SHA, "rule_commit": RULE_COMMIT}
    return {**base, **(extra or {})}


def make_seed_meta(now: dict, info: dict) -> dict:
    clash = sorted(set(now) & set(info))
    if clash:
        raise AssertionError(f"시드 메타의 학습 정보가 설정 키를 덮어씀: {clash}")
    return {**now, **info}


def check_y(F: dict, state: str) -> None:
    """state "orig" = 원래 실적, "teacher" = 지금 칸의 교사 정답. 해시가 아니면 멈춘다."""
    got = arr_sha(F[17].y.to_numpy(dtype="float32"))
    want = Y0_SHA[0] if state == "orig" else YT_SHA[0]
    if want is None or got != want:
        sys.exit("[중단] 학습 프레임 정답 y가 예상과 다름 (" + ("원래 실적이어야 함" if state == "orig" else "교사 정답이어야 함") + ")")


def train_seed(cfg, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, now: dict, y_t: np.ndarray, rep: bool = False) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    check_y(F, "teacher")
    _, start, end = fold_of(fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    tw, p0 = time.time(), power_str()
    lab = " (결정성 확인 2회차)" if rep else ""
    print(f"  학습 시작: {MODEL_NAME} {s} {fold} 시드 {seed}{lab} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    try:
        p, m, feats, info = train_predict_nt(cfg, F, PR, tr_mask, smp, seed, C11.expect_last_of(start), y_t, verbose=f"{s} {fold} {seed}")
    except (ValueError, AssertionError) as e:
        sys.exit(f"[중단] {MODEL_NAME} {s} {fold} 시드 {seed}: {e}")
    if P.fit.__name__ != "fit":
        sys.exit("[중단] 학습 뒤 pipeline.fit이 원래 함수가 아님")
    if len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA:
        sys.exit("[중단] 학습 피처가 G2 163열과 다름")
    del m
    col = f"kwh_{seed}"
    day = PR[17][["site_id", "ts"]].copy()
    vg = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = vg.merge(day.assign(**{col: p}), on=["site_id", "ts"], how="left")
    va[[col]] = va[[col]].fillna(0.0)
    va = va[["site_id", "ts", "energy", col]]
    saved = load_saved(STM_TAG, s, fold)
    if not (va.site_id.equals(saved.site_id) and va.ts.equals(saved.ts)):
        sys.exit("[중단] P13 저장본과 행(site_id, ts)이 다름")
    t = time.time() - tw
    extra = {"seed": seed, **{k: info[k] for k in C11.SEED_INFO_KEYS}, "fit_sec": round(info["fit"], 1), "predict_sec": round(info["predict"], 1),
             "t_sec": round(t, 1), "label_rows": info["label_rows"], "label_ok": True, "rep": rep,
             "value_sha": arr_sha(va[col].to_numpy(dtype="float64")), "power": f"{p0} → {power_str()}"}
    meta = make_seed_meta(now, extra)
    va.to_parquet(path, index=False)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": fold, "seed": seed, "rep": rep,
                       "train_rows": int(tr_mask.sum()), "fit_rows": info["fit_rows"], "E_star": info["E_star"], "A_epochs": info["A_epochs_run"],
                       "A_best_hold": round(info["A_best_hold"], 6), "A_sec": info["A_sec"], "B_sec": info["B_sec"], "fit_sec": round(info["fit"], 1),
                       "predict_sec": round(info["predict"], 1), "t_sec": round(t, 1), "power_start": p0, "power_end": power_str()})
    done(f"{MODEL_NAME} {s} {fold} 시드 {seed}{lab} 저장: 학습+예측 {fmt(t)} (A단계 {info['A_epochs_run']}에폭 {fmt(info['A_sec'])}, E* {info['E_star']}, "
         f"B단계 {fmt(info['B_sec'])}) | {info['holdout']} | 정답 도달 확인 통과({info['label_rows']:,}행), 예측 행에만 NaN 열 {info['pred_only_nan_cols']}")
    del va, PR
    gc.collect()


def check_det(s: str, f: str, seed: int) -> str:
    """결정성 확인: 같은 시드 2회 학습의 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다. 어긋나면 멈춘다."""
    a, b = seed_path(s, f, seed), seed_path(s, f, seed, rep=True)
    col = f"kwh_{seed}"
    va, vb = (arr_sha(pd.read_parquet(p)[col].to_numpy(dtype="float64")) for p in (a, b))
    fa, fb = N16.file_sha(a), N16.file_sha(b)
    append_csv(DET_CSV, {"checked_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME, "set": s, "fold": f, "seed": seed,
                         "value_sha_1": va, "value_sha_2": vb, "file_sha_1": fa, "file_sha_2": fb, "value_same": va == vb, "file_same": fa == fb})
    if va != vb or fa != fb:
        status(f"중단: 결정성 확인 실패 {MODEL_NAME}")
        sys.exit(f"[중단] 결정성 확인 실패: {MODEL_NAME} {s} {f} 시드 {seed} 값 해시 {'같음' if va == vb else '다름'}, 파일 해시 {'같음' if fa == fb else '다름'}")
    txt = f"결정성 확인: {MODEL_NAME} {s} {f} 시드 {seed} 2회 학습 → 값 해시 {va[:16]}… 같음, 파일 SHA256 {fa[:16]}… 같음"
    done(txt)
    return txt


def assemble(s: str, f: str, paths: dict, now: dict) -> None:
    keys = ["site_id", "ts", "energy"]
    out = None
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            m = json.load(fh)
        if (list(x.columns) != keys + [f"kwh_{sd}"] or {k: m.get(k) for k in now} != now or m.get("label_ok") is not True
                or m.get("rep") is not False or m.get("seed") != sd):
            sys.exit(f"[중단] 시드 저장본 열·설정이 예상과 다름: {paths[sd]}")
        if out is None:
            out = x
        else:
            if not out[keys].equals(x[keys]):
                sys.exit(f"[중단] 시드 저장본 행이 서로 다름: {paths[sd]}")
            out[f"kwh_{sd}"] = x[f"kwh_{sd}"].to_numpy()
    p = pred_path(TAG, s, f)
    if os.path.exists(p):
        sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음): {p}")
    out.to_parquet(p, index=False)
    with open(meta_path(p), "w", encoding="utf-8") as fh:
        json.dump({**now, "seeds": SETS[s]}, fh, ensure_ascii=False, indent=1)
    done(f"{MODEL_NAME} {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(s: str, f: str) -> dict:
    p = pred_path(TAG, s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    want = now_meta()
    if {k: saved.get(k) for k in want} != want or saved.get("seeds") != SETS[s]:
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")
    with open(meta_path(Q8.teacher_path(s, f)), encoding="utf-8") as fh:
        tm = json.load(fh)
    if saved.get("teacher_y_sha") != tm.get("y_teacher_sha") or saved.get("teacher_seed") != Q8.teacher_seed(s) or not saved.get("label_sha"):
        sys.exit(f"[중단] N′ 세트 파일의 교사 OOF 기록이 저장본과 다름: {p}")
    return saved


def save_label(key: str, body: dict) -> None:
    allm = {}
    if os.path.exists(LABEL_JSON):
        with open(LABEL_JSON, encoding="utf-8") as fh:
            allm = json.load(fh)
    if key in allm:
        if allm[key].get("label_sha") != body["label_sha"]:
            sys.exit(f"[중단] {key} 교사 정답 해시가 저장된 기록과 다름")
        return
    allm[key] = body
    with open(LABEL_JSON, "w", encoding="utf-8") as fh:
        json.dump(allm, fh, ensure_ascii=False, indent=1)


def train_cell(cfg, F, gen_raw, smp, s: str, f: str, resume: bool, now: dict, y_t: np.ndarray) -> None:
    if os.path.exists(pred_path(TAG, s, f)):
        if not resume:
            sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(TAG, s, f)}")
        saved = set_meta_ok(s, f)
        if saved.get("label_sha") != now["label_sha"]:
            sys.exit(f"[중단] 세트 파일의 교사 정답 해시가 지금 계산한 값과 다름: {s} {f}")
        print(f"  {MODEL_NAME} {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    paths = {}
    for sd in SETS[s]:
        q = seed_path(s, f, sd)
        paths[sd] = q
        if os.path.exists(q):
            if not resume:
                sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
            with open(meta_path(q), encoding="utf-8") as fh:
                mq = json.load(fh)
            if {k: mq.get(k) for k in now} != now:
                sys.exit(f"[중단] 시드 저장본 설정이 현재와 다름: {q}")
            print(f"  {MODEL_NAME} {s} {f} 시드 {sd}: 저장본 사용", flush=True)
        else:
            train_seed(cfg, F, gen_raw, smp, s, f, sd, q, now, y_t)
        if (s, f) == DET_CELL and sd == DET_SEED:      # 결정성 확인: 같은 시드를 한 번 더 학습
            r = seed_path(s, f, sd, rep=True)
            if os.path.exists(r):
                if not resume:
                    sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {r}")
                print(f"  {MODEL_NAME} {s} {f} 시드 {sd} 결정성 확인 2회차: 저장본 사용", flush=True)
            else:
                train_seed(cfg, F, gen_raw, smp, s, f, sd, r, now, y_t, rep=True)
            check_det(s, f, sd)
    assemble(s, f, paths, now)


def train_nt_cell(cfg, F, gen_raw, sites, smp, s: str, f: str, resume: bool) -> None:
    """N′ 한 칸: 저장된 교사 OOF(교사는 다시 학습하지 않음)로 정답을 바꾸고 → 시드 3개 → 세트 파일 → 정답을 되돌린다."""
    if not os.path.exists(Q8.teacher_path(s, f)):
        sys.exit(f"[중단] 저장된 교사 OOF 없음 → 교사를 다시 학습하지 않고 멈춤: {Q8.teacher_path(s, f)}")
    check_y(F, "orig")
    m, yT, tmeta = Q8.run_teacher(cfg, F, sites, smp, s, f, resume=True)     # 저장본이 있으면 읽기만 한다 (위에서 존재 확인)
    try:
        n = N16.teacher_actual_check(Q8.teacher_path(s, f), F[17].loc[m, ["site_id", "ts", "y"]])
    except ValueError as e:
        sys.exit(f"[중단] {s} {f}: {e}")
    _, start, _ = fold_of(f)
    try:
        y0, y1, tr = swap_label(F, m, yT, start)
    except ValueError as e:
        sys.exit(f"[중단] {s} {f} 교사 정답: {e}")
    YT_SHA[0] = arr_sha(y1)
    try:
        if arr_sha(y0) != Y0_SHA[0]:
            sys.exit("[중단] 원래 정답 해시가 사전 확인 때와 다름")
        st = N16.mix_stats(y1[tr], y0[tr], y1[tr])
        label_sha = arr_sha(y1[tr])
        save_label(f"{s}_{f}", {"rows": st["rows"], "abs_teacher_minus_y": st["abs_teacher_minus_y"], "teacher_mean": st["teacher_mean"],
                                "y_mean": st["y_mean"], "label_sha": label_sha, "teacher_y_sha": tmeta["y_teacher_sha"], "teacher_rows": n})
        now = now_meta({"teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": tmeta["seed"], "label_sha": label_sha})
        done(f"N′ 정답 교체: {s} {f} 학습 {int(tr.sum()):,}행의 y ← ŷ_T (교사 시드 {tmeta['seed']}, 다시 학습하지 않음, 교사 OOF y 열 = 실적 {n:,}행) | "
             f"|ŷ_T − y| 평균 {st['abs_teacher_minus_y']:.4f}, ŷ_T 평균 {st['teacher_mean']:.4f}, y 평균 {st['y_mean']:.4f}")
        train_cell(cfg, F, gen_raw, smp, s, f, resume, now, y1)
    finally:
        F[17]["y"] = y0
        YT_SHA[0] = None
    check_y(F, "orig")
    if P.fit.__name__ != "fit":
        sys.exit("[중단] 칸 학습 뒤 pipeline.fit이 원래 함수가 아님")


# ---------------------------------------------------------------- 보고
def bundle_w_p19(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) Sm·Cm·N′ 묶음 합 → (2) 1/3 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, Sm, Cm, N′)."""
    gs = bundles(st, f, mirror, cap, tag=STM_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CBM_TAG)
    gn = bundles(st, f, mirror, cap, tag=TAG)
    Q5.same_rows(gs, gc_, gn)
    S, C, N = (g.forecast.to_numpy(dtype="float64") for g in (gs, gc_, gn))
    s_, tb, _ = par[f]
    t = years(gs.ts)
    fc = dg_apply(C11.blend3(S, C, N), s_, t, tb)
    after = float(np.abs(fc - C11.blend3(*(dg_apply(v, s_, t, tb) for v in (S, C, N)))).max())
    if after >= 1e-6:
        raise AssertionError(f"평균 뒤 DG와 DG 뒤 평균의 최대 차이 {after:.3e} kWh")
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C, N


def seed_meta(s: str, f: str) -> list[dict]:
    out = []
    for sd in SETS[s]:
        p = meta_path(seed_path(s, f, sd))
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                out.append({"seed": sd, **json.load(fh)})
    return out


def cell_numbers(s: str, f: str, par, mirror, cap, smp, smp_df) -> dict:
    """한 칸의 기준·후보 W와 참고 값(판정에 안 씀)."""
    set_meta_ok(s, f)
    N13.set_meta_ok(STM_TAG, s, f)
    N13.set_meta_ok(CBM_TAG, s, f)
    gb, fb, rb, db, Sb, Cb = N13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
    gp, fc, rc, dc, S, C, N = bundle_w_p19(s, f, par, mirror, cap, smp, smp_df)
    g11 = bundles(s, f, mirror, cap, tag=NN_TAG)
    Q5.same_rows(gb, gp, g11)
    if not (np.array_equal(S, Sb) and np.array_equal(C, Cb)):
        sys.exit("[중단] P19의 학생m·CatBoostm 묶음 합이 P13과 다름")
    s_, tb, _ = par[f]
    t = years(gp.ts)
    a_ = gp.actual.to_numpy(dtype="float64")
    base = gp[["group", "ts", "actual"]]
    fN, fS, fC, f11 = (dg_apply(v, s_, t, tb) for v in (N, S, C, g11.forecast.to_numpy(dtype="float64")))
    WN, WS, WC, W11 = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fN, fS, fC, f11))
    wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
    h = gp.ts.dt.hour.to_numpy()
    dwr = wt * (np.abs(fc - a_) - np.abs(fb - a_))
    bd = {lab: float(dwr[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
    if abs(sum(bd.values()) - (rc["W"] - rb["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
        sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
    x = WN / rb["W"]
    rho_b = rho_mid(fN, fb, a_, gp.ts)
    q = C11.expected_q(x, rho_b)
    x_ = db.index
    ref = float((dc - db)[[REF_FROM <= d <= REF_TO for d in x_]].sum()) if f == "fold3" else float("nan")
    return {"W_P13": rb["W"], "W_P19": rc["W"], "dw": rc["W"] - rb["W"], "W_N": WN, "W_S": WS, "W_C": WC, "W_N11": W11, "res": rc, "d_base": db, "d_cand": dc,
            "x": x, "rho_b": rho_b, "q": q, "pred_dw": (q - 1.0) * rb["W"], "spread": (WS + WC + WN) / 3.0 - rc["W"], "bands": bd, "ref": ref,
            "rho": {"N′·학생m": rho_mid(fN, fS, a_, gp.ts), "N′·CatBoostm": rho_mid(fN, fC, a_, gp.ts), "학생m·CatBoostm": rho_mid(fS, fC, a_, gp.ts),
                    "N′·P11 신경망": rho_mid(fN, f11, a_, gp.ts), "N′·P13+DG": rho_b}}


def det_text() -> str | None:
    if not os.path.exists(DET_CSV):
        return None
    d = pd.read_csv(DET_CSV, encoding="utf-8-sig")
    r = d.iloc[-1]
    return (f"결정성 {r['set']} {r['fold']} 시드 {r['seed']} 2회: 값 해시 {'같음' if r['value_same'] else '다름'}, "
            f"파일 SHA256 {'같음' if r['file_same'] else '다름'}")


def seed_table(cells: list) -> str:
    rows = []
    for s, f in cells:
        for m in seed_meta(s, f):
            rows.append({"칸": f"{s} {f}", "시드": m["seed"], "E*": m.get("E_star"), "A단계 에폭": m.get("A_epochs_run"),
                         "A 최소 홀드아웃(ŷ_T 기준)": round(m.get("A_best_hold", float("nan")), 6), "A초/에폭": m.get("A_sec_per_epoch"),
                         "학습+예측": fmt(m.get("t_sec", 0)), "입력 열": m.get("n_in_B"), "예측 행에만 NaN 열": m.get("pred_only_nan_cols")})
    return pd.DataFrame(rows).to_string(index=False)


def screen_report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> bool:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    n = {c: cell_numbers(*c, par, mirror, cap, smp, smp_df) for c in SCREEN_CELLS}
    check_log({c: n[c]["W_P13"] for c in SCREEN_CELLS}, {c: f"cv3p13:P13:{c[0]}:{c[1]}" for c in SCREEN_CELLS}, log, "기준 P13+DG")
    f2 = n[("S1", "fold2")]["dw"]
    mean = float(np.mean([n[c]["dw"] for c in SCREEN_CELLS]))
    ok = screen_pass(mean, f2)
    out(f"===== [P19-SCREEN] 1단계 선별 (S1·fold2, S1·fold3) {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    for c in SCREEN_CELLS:
        out(f"{c[0]} {c[1]}: P13+DG W {n[c]['W_P13']:,.0f}원 (로그 cv3p13 1원 이내) → P19+DG W {n[c]['W_P19']:,.0f}원, ΔW {n[c]['dw']:+,.0f}원 ({n[c]['dw'] / M_:+.3f}M)")
    out(f"두 칸 평균 ΔW {mean:+,.0f}원 ({mean / M_:+.3f}M) (문턱 < {SCREEN_MEAN_THR / M_:+.1f}M, 경계 불통과) | fold2·S1 ΔW {f2 / M_:+.3f}M "
        f"(문턱 ≤ {SCREEN_F2_MAX / M_:+.1f}M, 경계 통과)")
    out(f"→ {'통과' if ok else '미달 → P19를 닫는다 (2단계 실행 안 함)'}")
    out("\n=== (참고, 선별에 안 씀) ===")
    for c in SCREEN_CELLS:
        v = n[c]
        out(f"[{c[0]} {c[1]}] 단독+DG W: N′ {v['W_N']:,.0f} | 학생m {v['W_S']:,.0f} | CatBoostm {v['W_C']:,.0f} | P11 신경망 {v['W_N11']:,.0f} (원)")
        out(f"  N′ − P13+DG {(v['W_N'] - v['W_P13']) / M_:+.3f}M, N′ − P11 신경망 {(v['W_N'] - v['W_N11']) / M_:+.3f}M, N′ − 학생m {(v['W_N'] - v['W_S']) / M_:+.3f}M")
        out("  한낮(ts 11~15) 오차 상관(DG 뒤): " + ", ".join(f"{k} {r:.4f}" for k, r in v["rho"].items()))
        out(f"  분산 효과 (W_학생m + W_CatBoostm + W_N′) ÷ 3 − W_P19 = {v['spread'] / M_:+.3f}M | 1/3 공식 예상 ΔW {v['pred_dw'] / M_:+.3f}M "
            f"(x {v['x']:.4f}, ρ {v['rho_b']:.4f}), 실제 {v['dw'] / M_:+.3f}M")
        out("  시간대별 ΔW (백만 원): " + ", ".join(f"{k} {b / M_:+.3f}" for k, b in v["bands"].items())
            + (f" | fold3 대상일 {REF_FROM}~{REF_TO} ΔW {v['ref'] / M_:+.3f}M" if c[1] == "fold3" else ""))
    rep = det_text()
    if rep:
        out(rep)
    out("\n=== (참고) 시드별 E*·에폭·시간 ===\n" + seed_table(SCREEN_CELLS))
    sm = seed_meta(*SCREEN_CELLS[0])
    if sm:
        out(f"홀드아웃 예: {sm[0].get('holdout')}")
    with open(SCREEN_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    if write_log:
        if ok:
            print("(1단계 통과라 선별 memo를 쓰지 않음, 판정 memo는 --report-only --log)", flush=True)
        elif (log.experiment == MEMO_SCREEN).any():
            sys.exit(f"[중단] experiment_log에 {MEMO_SCREEN} 행이 이미 있음")
        else:
            es = "; ".join(f"{c[0]} {c[1]} " + "/".join(str(m.get("E_star")) for m in seed_meta(*c)) for c in SCREEN_CELLS)
            rho_t = "; ".join(f"{c[0]} {c[1]} " + ", ".join(f"{k} {r:.3f}" for k, r in n[c]["rho"].items()) for c in SCREEN_CELLS)
            log_experiment([(MEMO_SCREEN, (
                f"[P19-SCREEN] (학생m + CatBoostm + N′) ÷ 3, 결합 뒤 DG. N′ = P11 신경망(torch {C11.TORCH_VER} CPU MLP, G2 163열, 256·256·128, 61일 홀드아웃 "
                f"→ E* → 학습 행 전체 다시 학습)과 같고 학습 정답만 교사 OOF 저장본 ŷ_T, src/cv3_p19.py, 기준 P13+DG(cv3_p13 저장 예측): "
                f"ΔW S1 fold2 {f2 / M_:+.3f}M, S1 fold3 {n[('S1', 'fold3')]['dw'] / M_:+.3f}M, 두 칸 평균 {mean / M_:+.3f}M "
                f"(문턱 평균 < −0.5M 그리고 fold2 ≤ +0.3M) → 미달, P19를 닫음. 참고 N′ 단독+DG − P13+DG "
                + "/".join(f"{(n[c]['W_N'] - n[c]['W_P13']) / M_:+.3f}" for c in SCREEN_CELLS) + ", N′ − P11 신경망 "
                + "/".join(f"{(n[c]['W_N'] - n[c]['W_N11']) / M_:+.3f}" for c in SCREEN_CELLS) + f"(fold2/fold3), 한낮 상관 {rho_t}, 분산 효과 "
                + "/".join(f"{n[c]['spread'] / M_:+.3f}" for c in SCREEN_CELLS) + f", E* {es}, {rep or ''}. "
                f"규칙 CLAUDE.md [P19-SCREEN] 2026-11-10 21:42 고정(커밋 {RULE_COMMIT}). 제출 파일 없음, 운영 모델 변경 없음."), "NA", "NA", "NA", "NA")])
            print(f"experiment_log에 {MEMO_SCREEN} 추가", flush=True)
    print(f"\n기록: {SCREEN_OUT}", flush=True)
    return ok


def report2(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    W, D, NB = {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            v = cell_numbers(s, f, par, mirror, cap, smp, smp_df)
            NB[(s, f)] = v
            W[("base", s, f)], W[("cand", s, f)] = v["W_P13"], v["W_P19"]
            D[("base", s, f)], D[("cand", s, f)] = v["d_base"], v["d_cand"]
            rows.append({"세트": s, "fold": f, "기준 P13+DG W (원)": f"{v['W_P13']:,.0f}", "P19+DG W (원)": f"{v['W_P19']:,.0f}",
                         "ΔW (원)": f"{v['dw']:+,.0f}", "ΔW ÷ 기준 %": f"{v['dw'] / v['W_P13'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3p13:P13:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P13+DG")
    out(f"===== [P19] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: (학생m {STM_TAG} + CatBoostm {CBM_TAG} + N′ {TAG}) ÷ 3, 그 뒤 DG | 기준 P13+DG W = 로그 cv3p13 (1원 이내)")
    out("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()))
    out("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))
    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        out(f"  {s}: " + " / ".join(f"{dws[s][f] / M_:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M_:+.3f} 백만 원")
    out("  두 세트 평균: " + " / ".join(f"{dmean[f] / M_:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M_:+.3f} 백만 원")
    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    out("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 P13+DG) ===")
    out(f"A = {st['A']:+.3f} 백만 원")
    out(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    out(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    out(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    out("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
        + f" → 위반 {','.join(bad) if bad else '없음'}")
    out(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P19-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P19-SUB]·[SUB-1106] (A는 로컬 기준 P13+DG) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
        f"기각 아님 {raw != '기각'}, A {st['A']:+.3f}M → " + ("생성 조건 충족 → 사용자 사전 승인으로 제출 파일 생성·점검 (제출은 하지 않음)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
    ref = {s: NB[(s, "fold3")]["ref"] for s in RUN_SETS}
    ref_mean = float(np.mean(list(ref.values())))
    out(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ===")
    out(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{NB[(s, f)]['bands'][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([NB[(s, f)]['bands'][lab] for s in RUN_SETS for f in JUDGE]) / M_:+.3f}"
        brows.append(row)
    out("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    orows = [{"세트": s, "fold": f, "N′+DG W": f"{NB[(s, f)]['W_N']:,.0f}", "N′ − P13+DG (M)": f"{(NB[(s, f)]['W_N'] - NB[(s, f)]['W_P13']) / M_:+.3f}",
              "N′ − P11 신경망 (M)": f"{(NB[(s, f)]['W_N'] - NB[(s, f)]['W_N11']) / M_:+.3f}", "N′ − 학생m (M)": f"{(NB[(s, f)]['W_N'] - NB[(s, f)]['W_S']) / M_:+.3f}",
              **{f"한낮 상관 {k}": f"{r:.4f}" for k, r in NB[(s, f)]["rho"].items()}, "분산 효과 (M)": f"{NB[(s, f)]['spread'] / M_:+.3f}",
              "1/3 공식 예상 (M)": f"{NB[(s, f)]['pred_dw'] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    out("\n=== (참고) N′ 단독 + DG, 한낮 오차 상관, 분산 효과 (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    nb = {f: float(np.mean([NB[(s, f)]["W_N"] - NB[(s, f)]["W_P13"] for s in RUN_SETS])) / M_ for f in JUDGE}
    n11 = {f: float(np.mean([NB[(s, f)]["W_N"] - NB[(s, f)]["W_N11"] for s in RUN_SETS])) / M_ for f in JUDGE}
    out("N′ 단독+DG ΔW (두 세트 평균, 백만 원): P13+DG 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in nb.items()) + f" | 평균 {np.mean(list(nb.values())):+.3f}; "
        "P11 신경망 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in n11.items()) + f" | 평균 {np.mean(list(n11.values())):+.3f}")
    corr_m = {k: float(np.mean([NB[c]["rho"][k] for c in NB])) for k in next(iter(NB.values()))["rho"]}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + " (P11 4칸 평균 N·학생 0.867, N·CatBoost 0.885)")
    spread_v = float(np.mean([NB[c]["spread"] for c in NB])) / M_
    out(f"분산 효과 (W_학생m + W_CatBoostm + W_N′) ÷ 3 − W_P19 평균 {spread_v:+.3f}M (P13 0.5 × (W_학생m + W_CatBoostm) − W_P13 평균 +3.127M)")
    s1m = float(np.mean([NB[c]["dw"] for c in SCREEN_CELLS])) / M_
    out(f"1단계 두 칸(S1 fold2·fold3) 평균 {s1m:+.3f}M, 4칸 A {st['A']:+.3f}M")
    rep = det_text()
    if rep:
        out(rep)
    out("\n=== (참고) 시드별 E*·에폭·시간 ===\n" + seed_table([(s, f) for f in JUDGE for s in RUN_SETS]))
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        tm_txt = f"학습+예측 합 {fmt(pd.to_numeric(tm.t_sec, errors='coerce').sum())} (결정성 2회차 포함 {len(tm)}회)"
        out(tm_txt)
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p19:P19:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p19 또는 memo:신경망 학생 P19 판정 행이 이미 있음 → 추가 안 함")
    text0 = (f"[P19] (학생m E4csF1G2dsm + CatBoostm E4csF1G2cbm + N′) ÷ 3, 결합 뒤 DG. N′ = P11 신경망(torch {C11.TORCH_VER} CPU MLP, G2 163열, cs 목표, "
             "256·256·128, 61일 홀드아웃 → E* → 학습 행 전체 다시 학습)과 같고 학습 정답만 교사 OOF 저장본 ŷ_T, 세트 시드 3개 중앙값")
    log_experiment([(f"cv3p19:P19:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", NB[(s, f)]["res"]["S"], NB[(s, f)]["res"]["W"],
                     NB[(s, f)]["res"]["R"], NB[(s, f)]["res"]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p19.py: 기준 P13+DG(cv3_p13 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 1단계 [P19-SCREEN] S1 두 칸 평균 {s1m:+.3f}M·fold2 {dws['S1']['fold2'] / M_:+.3f}M로 통과(문턱 평균 < −0.5M 그리고 fold2 ≤ +0.3M), 2단계는 사용자 사전 승인. "
            f"참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, N′ 단독+DG − P13+DG " + "/".join(f"{nb[f]:+.3f}" for f in JUDGE)
            + ", N′ − P11 신경망 " + "/".join(f"{n11[f]:+.3f}" for f in JUDGE) + ", 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items())
            + f", 분산 효과 평균 {spread_v:+.3f}M" + (f", {tm_txt}" if tm_txt else "") + f", {rep or ''}. "
            f"[P19-SUB]·[SUB-1106](A는 로컬 기준 P13+DG) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}. "
            f"규칙 CLAUDE.md [P19-SCREEN]·[P19] 2026-11-10 21:42 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p19 행 {len(names)}개와 {MEMO} 추가", flush=True)


# ---------------------------------------------------------------- 실행
def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    if a.check_only:
        check_rule()
        print(f"남은 제출 {remaining_submissions()}회 → [SUB-1106] A 기준 {sub_threshold(remaining_submissions())}M")
        return
    par = dg_params(sites, cap)
    if a.screen_report:
        screen_report(par, mirror, cap, smp, smp_df, log, a.log)
        return
    if a.report_only:
        report2(par, mirror, cap, smp, smp_df, log, a.log)
        return
    if not a.no_other_training:
        sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
    res = C11.synthetic_check()                      # P11 합성 시험 ⓪ (신경망 경로가 그대로인지)
    done("합성 시험 ⓪ 통과: " + " / ".join(x.split(":")[0] for x in res))
    F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
    stop = start_watchdog(check=power_ok, note=False)
    for s, f in SCREEN_CELLS:
        train_nt_cell(cfg, F, gen_raw, sites, smp, s, f, a.resume)
    done("1단계 학습")
    ok = screen_report(par, mirror, cap, smp, smp_df, log, False)
    done("1단계 선별 보고")
    if not ok:
        stop.set()
        print("\n1단계 미달 → P19를 닫는다. 기록은 --screen-report --log", flush=True)
        return
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if STAGE2_TEXT not in fh.read():
            stop.set()
            sys.exit("[중단] CLAUDE.md [P19]에 2단계 사전 승인 표시가 없음 → 2단계 학습 안 함")
    done("2단계 시작 조건: 1단계 통과, 사용자 사전 승인 표시 있음")
    for s, f in STAGE2_CELLS:
        train_nt_cell(cfg, F, gen_raw, sites, smp, s, f, a.resume)
    stop.set()
    del F
    gc.collect()
    done("2단계 학습")
    report2(par, mirror, cap, smp, smp_df, log, False)
    done("판정 v2 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="사전 확인 → 1단계 → (통과 + 사전 승인이면) 2단계 → 보고 (기록 없음)")
    ap.add_argument("--screen-report", action="store_true", help="저장본으로 선별 보고")
    ap.add_argument("--report-only", action="store_true", help="저장본으로 판정 v2 보고")
    ap.add_argument("--log", action="store_true", help="--screen-report·--report-only와 함께: experiment_log 기록")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="규칙 문구·고정값·버전만 확인 (학습 없음)")
    a = ap.parse_args()
    if sum([a.run, a.screen_report, a.report_only, a.check_only]) != 1:
        ap.error("--run, --screen-report, --report-only, --check-only 중 하나만")
    if a.log and not (a.screen_report or a.report_only):
        ap.error("--log는 --screen-report·--report-only와 함께만")
    if a.check_only:
        run(a)
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    print(f"\n===== cv3_p19 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
    status("시작 (" + ("학습" if a.run else "보고") + (", 이어서" if a.resume else "") + (", 기록" if a.log else "") + ")")
    try:
        run(a)
    except SystemExit as e:
        if e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        status(f"오류로 중단: {type(e).__name__}: {e}")
        with open(STATUS, "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc() + "\n")
        raise
    status("완료")


if __name__ == "__main__":
    main()
