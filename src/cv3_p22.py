"""[P22] P13 + CAMS 전 지구 예보 열 2개: 입력 열 cams_kt·cams_tcc 추가(163 → 165열, 학생·CatBoost 둘 다). P22 = 0.5 × 학생e + 0.5 × CatBooste + DG, 기준 P13+DG.
규칙: CLAUDE.md [P22]·[P22-SUB]·[P22-LB] (2026-11-11 16:25 실행 전 고정, 커밋 9422267). 설계·계산 순서: 그 커밋의 docs/PLAN_p22_20261111.md.
[G5]에서 닫은 외부 기상 새 열 실험을 CAMS에 한해 사용자가 다시 연 실험이다. 틀은 cv3_p20(열 추가, 1단계 → 2단계)이다.

    python src/cv3_p22.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)
    python src/cv3_p22.py --run --no-other-training           # 사전 확인 → 1단계(S1 두 칸, 두 모델 + 결정성) → 선별 보고 → 통과 + 사전 승인이면 2단계(S2 두 칸) → 판정 v2 보고 (기록 없음)
    python src/cv3_p22.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p22.py --screen-report [--log]             # 저장본으로 선별 보고 (--log: 1단계에서 닫을 때 memo:P13 CAMS P22 선별 판정)
    python src/cv3_p22.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p22:P22:<세트>:<fold>, memo:P13 CAMS P22 판정)

피처 생성 시각·원천 종류:
  cams_kt·cams_tcc : src/cams_features.py 머리말. D-2 12 UTC CAMS 전 지구 예보(ADS) 실행의 ssrd·ssrdc·tcc, 예보 시간 32~47, 사각형 33~39°N·125~130°E 195점 단순 평균.
                     원천 시각 −1020분(D-1 07:00 KST, 문서 보장 시각 D-2 22:00 UTC), 원천 종류 external_cams. NaN = ts 시 6~20 밖. 받아 둔 저장본(data/external/cams/)만 읽는다.
  나머지 163열은 G2와 같다(예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  런타임 외부 호출은 없다. 평가 구간 실적·SMP·실측은 읽지 않는다.
학습: pipeline.train_predict 안의 fit만 hook으로 바꾼다(pipeline.py는 고치지 않는다). 목표·가중치·학습 행·클립·야간 0은 같은 코드다.
  학생e: P13 학생m 경로(pipeline.LGB_PARAMS, cfg "params"에 시드만, cfg "n_rounds" 1800) + 두 열. 학습 정답 = 저장된 교사 OOF(교사는 다시 학습하지 않는다).
  CatBooste: P13 CatBoostm 경로(cv3_p3.CB_PARAMS에서 iterations만 2400) + 두 열. 정답은 실적.
학습마다 확인 (어긋나면 멈춘다): 피처 165열 해시, 끝 두 열 cams_kt·cams_tcc, 학생e Booster 설정 = LGB_PARAMS(seed만 다름)·나무 1800개, CatBooste 실제 설정 = P3 설정(iterations 2400·random_seed만 다름),
  학습 프레임 두 열 값 해시 = 사전 확인 값, 학생e는 y = 교사 OOF·CatBooste는 y = 실적.
결정성 확인: fold2·S1 시드 2024를 두 모델 각각 2회 학습해 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다(두 번째 예측은 _rep 파일, 판정에 안 씀).
열 정의·라운드·반복 수·비율·시드·문턱을 바꾸는 명령줄 인자는 없다. 제출 파일은 이 스크립트가 만들지 않는다([P22-SUB] 충족 때 별도 스크립트).
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_{E4csF1G2dse,E4csF1G2cbe}_<세트>_<fold>[_seed<시드>[_rep]].parquet·.json,
  outputs/p22_fold_times.csv, p22_determinism.csv, p22_screen.txt, p22_report.txt, p22_status.txt, p22_run.log, p22_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, hashlib, json, os, re, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
import cams_grib as CG
import cams_features as CF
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
import cv3_p13 as N13
import cv3_p14 as N14
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
STM_TAG, CBM_TAG = N13.STM_TAG, N13.CBM_TAG           # P13 저장 예측 "E4csF1G2dsm"·"E4csF1G2cbm" (기준·참고 비교)
STE_TAG, CBE_TAG = "E4csF1G2dse", "E4csF1G2cbe"       # e = ECMWF CAMS
LGB_ROUNDS, CB_ITERS = 1800, 2400                     # P13과 같음
LR = 0.06                                             # pipeline.LGB_PARAMS·cv3_p3.CB_PARAMS 학습률 그대로
COLS = ["cams_kt", "cams_tcc"]
N_T = N_G2 + 2
FEATS_SHA_T = "7b4c46ce73ebea4d0479516af7e17755d514466eceddbcb56ea675f726975cde"   # 165열 이름·순서 (규칙 커밋 9422267에 적은 값)
DET_CELL, DET_SEED = ("S1", "fold2"), 2024
RULE_KEY = "[P22] CAMS 전 지구 예보 열 결합 판정 (2026-11-11 16:25 실행 전 고정"
RULE_COMMIT = "9422267"
CHANGE_TEXT = "변경은 하나다: 입력 열 cams_kt·cams_tcc 2개 추가(163 → 165열, 학생·CatBoost 둘 다, 교사 OOF 저장본 재사용)"
SRC_TEXT = "원천 시각 −1020분(D−2 22:00 UTC = D−1 07:00 KST, 문서 원문 \"12 UTC forecast data availability guaranteed by 22:00 UTC\"), 원천 종류 external_cams"
DEF_TEXT = "cams_kt = min(ssrd 시간 평균 ÷ max(ssrdc 시간 평균, 50), 3.0), cams_tcc = tcc 앞뒤 시각 평균(0~1)"
BLEND_TEXT = "P22 = 0.5 × 학생e + 0.5 × CatBooste, 그 뒤 DG"
SCREEN_TEXT = "통과 = 두 칸 평균 ΔW < −300,000원(−300,000원 정확히는 불통과) 그리고 fold2·S1 ΔW ≤ +300,000원(+300,000원 정확히는 통과)"
DET_TEXT = "fold2·S1 시드 2024 두 모델 결정성 2회째"
STAGE2_TEXT = "(사용자 사전 승인 2026-11-11, 결과 전: 1단계가 통과하면 승인 없이 2단계(fold2·S2, fold3·S2 × 시드 11·99·777 × 두 모델)를 실행하고 판정까지 기록한다)"
SUB_APPROVAL = "(사용자 사전 승인 2026-11-11, 결과 전: 충족하면 승인 없이 제출 파일을 만들고 [P22-SUB] 점검까지 한다. 제출은 하지 않는다)"
RULE_TEXTS = (RULE_KEY, CHANGE_TEXT, SRC_TEXT, DEF_TEXT, BLEND_TEXT, SCREEN_TEXT, DET_TEXT, STAGE2_TEXT, SUB_APPROVAL, FEATS_SHA_T)
# 단락 경계 = [P22-SUB]·[P22-LB] 단락 머리말 (2026-11-13 정정: 11/12 결정 기록 본문의 "[P22-SUB] 생성" 문구가
# 처음 나오는 "[P22-SUB]"가 되어 [P22] 단락이 해시 기록 앞에서 끊겼다. 규칙 문구·값은 그대로)
SUB_HEAD = "[P22-SUB] (2026-11-11 16:25"
LB_HEAD = "[P22-LB] (2026-11-11 16:25"
SCREEN_MEAN_THR = -300_000.0          # 원. 두 칸 평균 ΔW가 미만(<)이면 통과, −300,000원 정확히는 불통과
SCREEN_F2_MAX = 300_000.0             # 원. fold2·S1 ΔW가 이하(≤)이면 통과, +300,000원 정확히는 통과
SCREEN_CELLS = [("S1", "fold2"), ("S1", "fold3")]
STAGE2_CELLS = [("S2", "fold2"), ("S2", "fold3")]
CYCLE_SPLIT = {"fold2": (datetime.date(2023, 6, 29), "47r3", "48r1"), "fold3": (datetime.date(2024, 11, 14), "48r1", "49r1")}   # PLAN 5장 (대상일 기준 첫 새 판)
P13_MEAN_M = 128.834
G2_CHECK_SEED = 2024
MEMO = "memo:P13 CAMS P22 판정"
MEMO_SCREEN = "memo:P13 CAMS P22 선별 판정"
MODEL_NAME = {STE_TAG: "학생e", CBE_TAG: "CatBooste"}
BASE_TAG = {STE_TAG: STM_TAG, CBE_TAG: CBM_TAG}

TIMES = f"{OUTD}/p22_fold_times.csv"
DET_CSV = f"{OUTD}/p22_determinism.csv"
SCREEN_OUT = f"{OUTD}/p22_screen.txt"
REPORT_OUT = f"{OUTD}/p22_report.txt"
STATUS = f"{OUTD}/p22_status.txt"
AV_REPORT = f"{OUTD}/p22_availability_report.csv"
RUNLOG = f"{OUTD}/p22_run.log"
LAST = ["시작 전"]
Y0_SHA = [None]                       # 학습 프레임 원래 정답 y(실적)의 해시
CK_SHA = [None]                       # 학습 프레임 두 열 값 해시 (사전 확인 때)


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


def seed_path(tag: str, s: str, fold: str, seed: int, rep: bool = False) -> str:
    return f"{P.PROC}/cv3_seedpred_{tag}_{s}_{fold}_seed{seed}{'_rep' if rep else ''}.parquet"


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def ck_sha(d: pd.DataFrame) -> str:
    return arr_sha(d[COLS].to_numpy(dtype="float32"))


# ---------------------------------------------------------------- 판정에 쓰는 수식 (이 함수들로만 계산한다)
def screen_pass(dw_mean: float, dw_f2: float) -> bool:
    """[P22] 1단계: 두 칸 평균 ΔW < −300,000원(경계 불통과) 그리고 fold2·S1 ΔW ≤ +300,000원(경계 통과). 단위 원, P13+DG 대비."""
    return bool(dw_mean < SCREEN_MEAN_THR and dw_f2 <= SCREEN_F2_MAX)


# ---------------------------------------------------------------- CAMS 열
def e_cfg(cfg: dict) -> dict:
    """G2 cfg → P22 cfg (열을 붙이지 않고 등록만): 두 열을 뒤에 붙이고 원천 시각(−1020)·종류(external_cams)를 등록한다."""
    if any(c in cfg.get("extra", []) for c in COLS):
        raise ValueError("이미 CAMS 열이 있는 cfg")
    return {**cfg, "extra": list(cfg["extra"]) + CF.P22_FEATS, "extra_src": {**cfg["extra_src"], **{k: CF.P22_SRC_MIN for k in CF.P22_FEATS}},
            "extra_kind": {**cfg["extra_kind"], **CF.P22_KINDS}}


def check_feats_t(cfg_t: dict, cfg_g2: dict) -> list[str]:
    """P22 피처 = G2 163열(해시 같음) + 두 열, 165열 해시 = 규칙 값, 교사 플래그·실측 열 없음. 아니면 ValueError."""
    ft = P.feats_for(cfg_t)
    if (len(ft) != N_T or feats_sha(ft) != FEATS_SHA_T or ft[:N_G2] != P.feats_for(cfg_g2) or feats_sha(ft[:N_G2]) != FEATS_SHA
            or ft[N_G2:] != COLS or "teacher_obs" in cfg_t or any(c.startswith(P.OBS_PREFIX) for c in ft)):
        raise ValueError(f"P22 피처가 규칙과 다름: {len(ft)}개")
    return ft


def attach_ce(cfg: dict, TR: dict, PR: dict, table: pd.DataFrame) -> dict:
    """cams_features.add_p22_to_cfg로 TR[17]·PR[17]에 두 열을 붙인다. 안에서 결측 위치 = 설계(학습·평가 프레임)를 확인한다.
    돌려받은 cfg가 e_cfg(cfg)와 같아야 한다(원천 시각·종류 등록이 규칙 값)."""
    cfg_t = CF.add_p22_to_cfg(cfg, TR, PR, table)
    if cfg_t != e_cfg(cfg):
        raise ValueError("add_p22_to_cfg의 등록이 규칙 값과 다름")
    return cfg_t


# ---------------------------------------------------------------- 학습 (P13 경로 + 두 열, 모델 설정 확인)
def train_one(kind: str, cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, total: int | None = None) -> tuple:
    """pipeline.train_predict 안의 fit만 바꿔 한 번 학습·예측하고 피처 끝 두 열·모델 설정을 확인한다(어긋나면 ValueError).
    반환 (예측, 모델, 피처, 학습 초, 중요도 {열: {"share", "rank", "n"}}). total은 selftest 전용이다 (기본 = 규칙 값)."""
    total = (LGB_ROUNDS if kind == "lgb" else CB_ITERS) if total is None else total
    if kind == "lgb" and cfg.get("n_rounds") != total:
        raise ValueError(f"학생e cfg의 n_rounds {cfg.get('n_rounds')} ≠ {total}")
    want = {"seed": seed}
    cache = {}
    orig = P.fit

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=None):
        if objective != "l1" or params != want:
            raise ValueError(f"설정이 P13 경로와 다름: objective={objective}, params={params}")
        if "m" in cache:
            raise ValueError("fit이 두 번 불림 (mode both는 한 번)")
        if list(X.columns)[-2:] != COLS:
            raise ValueError(f"학습 행렬의 끝 두 열이 {COLS}가 아님")
        t0 = time.time()
        if kind == "lgb":
            if n_rounds != total:
                raise ValueError(f"LightGBM 라운드 {n_rounds} ≠ {total}")
            m = orig(X, y, w, objective=objective, params=params, n_rounds=n_rounds)
            bad = N14.lgb_problems(m, seed, P.LGB_PARAMS["learning_rate"], total)
            imp = np.asarray(m.feature_importance(importance_type="gain"), dtype="float64")
        else:
            m = N13.cb_fit_m(X, y, w, seed, iterations=total)
            bad = C3.resolved_problems(C3.model_params(m), {**C3.CB_RESOLVED, "iterations": total, "random_seed": seed})
            if m.tree_count_ != total:
                bad.append(f"나무 {m.tree_count_} ≠ {total}")
            imp = np.asarray(m.get_feature_importance(), dtype="float64")
        if bad:
            raise ValueError(f"모델 설정이 규칙과 다름 ({kind}): {bad}")
        tot = imp.sum()
        im = {}
        for j, c in zip((len(imp) - 2, len(imp) - 1), COLS):
            im[c] = {"share": round(float(imp[j] / tot), 6) if tot > 0 else 0.0, "rank": int(1 + (imp > imp[j]).sum()), "n": int(len(imp))}
        cache.update(m=m, t=time.time() - t0, imp=im)
        return m

    P.fit = hook
    try:
        p, _, feats = P.train_predict({**cfg, "params": want}, TR, PR, tr_mask, smp, return_models=True)
    finally:
        P.fit = orig
    return np.asarray(p, dtype="float64"), cache["m"], feats, cache["t"], cache["imp"]


# ---------------------------------------------------------------- 사전 확인
def rule_block(text: str, start: str, end: str) -> str:
    i = text.find(start)
    j = text.find(end, i + 1) if i >= 0 else -1
    return text[i:j] if i >= 0 and j > i else ""


def check_rule(need_store: bool = False) -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in RULE_TEXTS:
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    if text.count(SUB_HEAD) != 1 or text.count(LB_HEAD) != 1:
        sys.exit("[사전 확인 실패] CLAUDE.md [P22-SUB]·[P22-LB] 머리말이 하나씩이 아님")
    if STAGE2_TEXT not in rule_block(text, RULE_KEY, SUB_HEAD) or SUB_APPROVAL not in rule_block(text, SUB_HEAD, LB_HEAD):
        sys.exit("[사전 확인 실패] CLAUDE.md [P22]·[P22-SUB]의 사전 승인 문구 위치가 다름")
    if need_store and (CF.CAMS_MANIFEST_SHA256 is None or CF.CAMS_MANIFEST_SHA256 not in rule_block(text, RULE_KEY, SUB_HEAD)):
        sys.exit("[사전 확인 실패] CAMS manifest 해시가 코드(cams_features)와 CLAUDE.md [P22] 정정 표시에 같이 있어야 함")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    g2 = C3.g2_cfg_plan()
    try:
        ft = check_feats_t(e_cfg(g2), g2)
    except ValueError as e:
        sys.exit(f"[사전 확인 실패] {e}")
    if (SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777] or C3.BLEND_WEIGHT != 0.5
            or (LGB_ROUNDS, CB_ITERS) != (1800, 2400) or (N13.LGB_ROUNDS, N13.CB_ITERS) != (1800, 2400) or P.N_ROUNDS != 600 or C3.CB_PARAMS["iterations"] != 1200
            or P.LGB_PARAMS["learning_rate"] != LR or C3.CB_PARAMS["learning_rate"] != LR
            or (CF.P22_FEATS, CF.P22_SRC_MIN, CF.P22_KINDS, CF.N_RUNS) != (COLS, -1020, {c: ("external_cams",) for c in COLS}, 1959)
            or CG.STEPS != list(range(32, 48)) or CG.L_OFF != 27 or (CG.H_FIRST, CG.H_LAST) != (6, 20) or CG.AREA != [39, 125, 33, 130] or CG.RUN_HOUR != 12
            or (CG.FIRST_RUN, CG.LAST_RUN) != (datetime.date(2021, 1, 17), datetime.date(2026, 5, 29))
            or "external_cams" not in LC.ALLOWED_KINDS or "external_cams" not in LC.EXTERNAL_KINDS):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 시드 {SETS}, 라운드 {LGB_ROUNDS}, 반복 {CB_ITERS}, 학습률 {P.LGB_PARAMS['learning_rate']}/{C3.CB_PARAMS['learning_rate']}, "
                 f"CAMS {CF.P22_FEATS}/{CF.P22_SRC_MIN}/{CF.P22_KINDS}/{CF.N_RUNS}, 예보 시간 {CG.STEPS}, 영역 {CG.AREA}")
    done(f"규칙 확인: 피처 {len(ft)}개(앞 {N_G2}개 = G2 해시, 끝 {COLS}), 165열 해시 {FEATS_SHA_T[:16]}…, 학습률 {LR}, 학생 {LGB_ROUNDS}라운드, "
         f"CatBoost {CB_ITERS}회, 비율 0.5·0.5, 원천 {CF.P22_SRC_MIN}분·external_cams, 실행 {CG.FIRST_RUN}~{CG.LAST_RUN} 12 UTC, 예보 시간 32~47")
    done(f"버전: {Q5.check_versions()}")
    m = Q5.make_fit("p3", iterations=2)(pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=list("abc")).astype("float32"),
                                        np.random.default_rng(1).normal(size=200), None, 1)
    bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("p3"), "iterations": 2, "random_seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] P3 CatBoost 설정이 규칙과 다름: {bad}")
    done("P3 CatBoost 설정 확인 (기본값 포함, 저장 예측을 만든 설정)")


def check_cams_store() -> pd.DataFrame:
    """CAMS 항목: manifest SHA256 = 규칙 정정 표시 값, 받기 점검(접속 없음, fetch_cams.verify), 표 1,959일."""
    import fetch_cams as FC
    if CF.manifest_sha() != CF.CAMS_MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] CAMS manifest.csv SHA256이 다름: {CF.manifest_sha()}")
    t0 = time.time()
    if FC.verify() != 0:
        sys.exit("[사전 확인 실패] CAMS 받기 점검 실패")
    t = CF.load_table()
    if len(t) != CF.N_RUNS or not t.index.is_monotonic_increasing or not np.isfinite(t.to_numpy()).all():
        sys.exit("[사전 확인 실패] CAMS 표가 다름")
    done(f"CAMS 저장본: manifest SHA256 {CF.CAMS_MANIFEST_SHA256[:16]}… 일치, 받기 점검 통과, 대상일 {len(t):,}일 ({t.index[0]}~{t.index[-1]}) ({fmt(time.time() - t0)})")
    return t


def leak_negative(feats_t: list[str], cfg_t: dict, F: dict, PR: dict) -> None:
    """CAMS 열 원천 시각을 −419분(전일 17:01)으로 바꾼 시험 cfg는 열마다 누출 검사에 실패해야 한다."""
    for c in COLS:
        bad_cfg = {**cfg_t, "extra_src": {**cfg_t["extra_src"], c: -419}}
        try:
            P.check_no_leak(feats_t, bad_cfg, F, PR, where=f"P22 시험 ({c} 원천 시각 −419)")
        except AssertionError:
            continue
        sys.exit(f"[사전 확인 실패] {c} 원천 시각 −419분 cfg가 누출 검사를 통과함")


def ref_corr(F: dict) -> str:
    """(참고) 학습 구간(ts ≤ TRAIN_END) 시각별 값으로 상관: cams_kt·gfs_kt, cams_tcc·wa/wb_cloud_fleet, 판별 cams_kt 평균과 cams_kt − gfs_kt."""
    cols = [c for c in ["cams_kt", "cams_tcc", "gfs_kt", "wa_cloud_fleet", "wb_cloud_fleet"] if c in F[17].columns]
    d = F[17].loc[F[17].ts <= TRAIN_END, ["ts"] + cols].drop_duplicates("ts").dropna(subset=COLS)
    c = d[cols].corr()
    out = [f"cams_kt·gfs_kt {c.loc['cams_kt', 'gfs_kt']:.3f}" if "gfs_kt" in cols else ""]
    out += [f"cams_tcc·{k} {c.loc['cams_tcc', k]:.3f}" for k in ("wa_cloud_fleet", "wb_cloud_fleet") if k in cols]
    out += [f"cams_kt·cams_tcc {c.loc['cams_kt', 'cams_tcc']:.3f}"]
    day = (d.ts - pd.Timedelta(hours=1)).dt.date
    cyc = np.select([day < datetime.date(2021, 5, 20), day < datetime.date(2021, 10, 14), day < datetime.date(2023, 6, 29), day < datetime.date(2024, 11, 14)],
                    ["47r1", "47r2", "47r3", "48r1"], "49r1")
    g = d.assign(cyc=cyc, gap=d.cams_kt - d.gfs_kt if "gfs_kt" in cols else np.nan).groupby("cyc")
    out += ["판별 cams_kt 평균 / cams_kt − gfs_kt 평균: " + ", ".join(f"{k} {v.cams_kt.mean():.3f}/{v.gap.mean():+.3f}({len(v):,}시각)" for k, v in g)]
    return ", ".join(x for x in out if x)


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임(두 열 붙음), 실적, G2 cfg, P22 cfg)."""
    check_rule(need_store=True)
    if on_ac_power() is not True:
        sys.exit(f"[사전 확인 실패] 전원 상태: {power_str()}")
    done(f"전원: {power_str()} (덮개 열림은 사용자 확인)")
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    N14.check_p13_base(par, mirror, cap, smp, smp_df, log)      # P13+DG 4칸 = 로그 cv3p13(1원 이내), 4칸 평균 128.834M, 교사 OOF 저장본 4칸
    done("기준 P13+DG 확인 (cv3_p14.check_p13_base와 같은 함수)")
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")
    table = check_cams_store()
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
    if len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA or "teacher_obs" in cfg or "n_rounds" in cfg or "params" in cfg:
        sys.exit("[사전 확인 실패] G2 피처 이름·순서가 다르거나 교사 플래그·라운드·params 키가 있음")
    Q8.student_cfg(cfg)
    Q8.frames_clean(F)
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2, 실측 열 없음")
    Y0_SHA[0] = arr_sha(F[17].y.to_numpy(dtype="float32"))
    t2 = time.time()
    try:
        cfg_t = attach_ce(cfg, F, PR, table)         # 안에서 결측 위치 = 설계 (학습·평가 프레임)
        feats_t = check_feats_t(cfg_t, cfg)
    except (AssertionError, ValueError) as e:
        sys.exit(f"[사전 확인 실패] CAMS 열: {e}")
    CK_SHA[0] = ck_sha(F[17])
    nan_tr = {c: float(F[17][c].isna().mean()) for c in COLS}
    nan_te = {c: float(PR[17][c].isna().mean()) for c in COLS}
    done(f"CAMS 열 생성 ({fmt(time.time() - t2)}): 결측 위치 = 설계(학습·평가 프레임, cams_features.expected_nan), 결측률 학습 {nan_tr}·평가 {nan_te}, "
         f"학습 프레임 값 해시 {CK_SHA[0][:16]}…")
    done("(참고, 판정에 안 씀) 학습 구간 시각별 상관·판별 평균: " + ref_corr(F))
    P.check_no_leak(feats, cfg, F, PR, where="P22 사전 확인 (G2 163열)")
    P.check_no_leak(feats_t, cfg_t, F, PR, where="P22 사전 확인 (165열)")
    leak_negative(feats_t, cfg_t, F, PR)
    done(f"누출 검사 통과: 입력 {len(feats_t)}개(CAMS 열 원천 시각 {CF.P22_SRC_MIN}분 ≤ −420·종류 external_cams), 원천 시각 −419분 시험 cfg는 열마다 실패")
    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg_t, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (P22 165열)")
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음:", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    av = pd.read_csv(AV_REPORT, encoding="utf-8-sig")
    rows = av[av.feature.isin(COLS)]
    if len(rows) != len(COLS):
        sys.exit("[사전 확인 실패] 동적 검사 보고에 CAMS 열 행이 없음")
    done("평가 구간 동적 검사 통과 (165열): 실패 없음, 경고 없음 | " + "; ".join(
        f"{a_.feature} 결측률 학습 {a_.train_nan:.4%}·평가 {a_.eval_nan:.4%}, 최빈값 비율 {a_.train_top_share:.2%}·{a_.eval_top_share:.2%}, {a_.status}" for a_ in rows.itertuples()))
    del PR
    gc.collect()
    t3 = time.time()
    _, s2, e2 = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, s2, e2, smp)
    d = Q5.compare_g2(va, load_saved("E4csF1G2", "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    if P.fit.__name__ != "fit":
        sys.exit("[사전 확인 실패] pipeline.fit이 원래 함수가 아님")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} G2 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t3)})")
    if arr_sha(F[17].y.to_numpy(dtype="float32")) != Y0_SHA[0] or ck_sha(F[17]) != CK_SHA[0]:
        sys.exit("[사전 확인 실패] 사전 확인 중 정답 y 또는 CAMS 열이 바뀜")
    return F, gen_raw, cfg, cfg_t


# ---------------------------------------------------------------- 칸 학습
def now_meta(tag: str, extra: dict | None = None) -> dict:
    base = {"model": MODEL_NAME[tag], "n_feats": N_T, "feats_sha": FEATS_SHA_T, "new_cols": COLS, "rule_commit": RULE_COMMIT,
            "cams_manifest": CF.CAMS_MANIFEST_SHA256, "cams_src_min": CF.P22_SRC_MIN}
    if tag == CBE_TAG:
        base.update({"catboost": C3.PINS["catboost"], "params": {**C3.CB_PARAMS, "iterations": CB_ITERS}})
    else:
        base.update({"lightgbm": "pipeline.LGB_PARAMS", "n_rounds": LGB_ROUNDS})
    return {**base, **(extra or {})}


def make_seed_meta(now: dict, info: dict) -> dict:
    clash = sorted(set(now) & set(info))
    if clash:
        raise AssertionError(f"시드 메타의 학습 정보가 설정 키를 덮어씀: {clash}")
    return {**now, **info}


def check_y(F: dict, want_teacher: bool) -> None:
    same = arr_sha(F[17].y.to_numpy(dtype="float32")) == Y0_SHA[0]
    if Y0_SHA[0] is None or same == want_teacher:
        sys.exit("[중단] 학습 프레임 정답 y가 예상과 다름 (" + ("교사 OOF로 바뀌어 있어야 함" if want_teacher else "원래 실적이어야 함") + ")")


def train_seed(tag: str, cfg_t, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, now: dict, rep: bool = False) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    check_y(F, tag == STE_TAG)
    if CK_SHA[0] is None or ck_sha(F[17]) != CK_SHA[0]:
        sys.exit("[중단] 학습 프레임의 CAMS 열이 사전 확인 값이 아님")
    _, start, end = fold_of(fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    kind = "lgb" if tag == STE_TAG else "cb"
    c = {**cfg_t, "n_rounds": LGB_ROUNDS} if kind == "lgb" else cfg_t
    tw, p0 = time.time(), power_str()
    lab = " (결정성 확인 2회차)" if rep else ""
    print(f"  학습 시작: {MODEL_NAME[tag]} {s} {fold} 시드 {seed}{lab} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    try:
        p, m, feats, t_fit, imp = train_one(kind, c, F, PR, tr_mask, smp, seed)
    except ValueError as e:
        sys.exit(f"[중단] {MODEL_NAME[tag]} {s} {fold} 시드 {seed}: {e}")
    if len(feats) != N_T or feats_sha(feats) != FEATS_SHA_T:
        sys.exit("[중단] 학습 피처가 165열 규칙 값과 다름")
    del m
    col = f"kwh_{seed}"
    day = PR[17][["site_id", "ts"]].copy()
    vg = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = vg.merge(day.assign(**{col: p}), on=["site_id", "ts"], how="left")
    va[[col]] = va[[col]].fillna(0.0)
    va = va[["site_id", "ts", "energy", col]]
    saved = load_saved(BASE_TAG[tag], s, fold)
    if not (va.site_id.equals(saved.site_id) and va.ts.equals(saved.ts)):
        sys.exit("[중단] P13 저장본과 행(site_id, ts)이 다름")
    t = time.time() - tw
    meta = make_seed_meta(now, {"seed": seed, "t_sec": round(t, 1), "fit_sec": round(t_fit, 1), "train_rows": int(tr_mask.sum()),
                                "settings_ok": True, "rep": rep, "value_sha": arr_sha(va[col].to_numpy(dtype="float64")),
                                "ce_importance": imp, "power": f"{p0} → {power_str()}"})
    va.to_parquet(path, index=False)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME[tag], "set": s, "fold": fold, "seed": seed,
                       "rep": rep, "train_rows": int(tr_mask.sum()), "fit_sec": round(t_fit, 1), "t_sec": round(t, 1),
                       "kt_share": imp["cams_kt"]["share"], "kt_rank": imp["cams_kt"]["rank"], "tcc_share": imp["cams_tcc"]["share"], "tcc_rank": imp["cams_tcc"]["rank"],
                       "power_start": p0, "power_end": power_str()})
    done(f"{MODEL_NAME[tag]} {s} {fold} 시드 {seed}{lab} 저장: 학습+예측 {fmt(t)} (학습 {fmt(t_fit)}), 학습 {int(tr_mask.sum()):,}행, 모델 설정 확인 통과, "
         + ", ".join(f"{c_} 중요도 {imp[c_]['share']:.4f}·{imp[c_]['rank']}/{imp[c_]['n']}" for c_ in COLS))
    del va, PR
    gc.collect()


def check_det(tag: str, s: str, f: str, seed: int) -> None:
    """결정성 확인: 같은 시드 2회 학습의 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다. 어긋나면 멈춘다."""
    a, b = seed_path(tag, s, f, seed), seed_path(tag, s, f, seed, rep=True)
    col = f"kwh_{seed}"
    va, vb = (arr_sha(pd.read_parquet(p)[col].to_numpy(dtype="float64")) for p in (a, b))
    fa, fb = file_sha(a), file_sha(b)
    append_csv(DET_CSV, {"checked_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME[tag], "set": s, "fold": f, "seed": seed,
                         "value_sha_1": va, "value_sha_2": vb, "file_sha_1": fa, "file_sha_2": fb, "value_same": va == vb, "file_same": fa == fb})
    if va != vb or fa != fb:
        status(f"중단: 결정성 확인 실패 {MODEL_NAME[tag]}")
        sys.exit(f"[중단] 결정성 확인 실패: {MODEL_NAME[tag]} {s} {f} 시드 {seed} 값 해시 {'같음' if va == vb else '다름'}, 파일 해시 {'같음' if fa == fb else '다름'}")
    done(f"결정성 확인: {MODEL_NAME[tag]} {s} {f} 시드 {seed} 2회 학습 → 값 해시 {va[:16]}… 같음, 파일 SHA256 {fa[:16]}… 같음")


def assemble(tag: str, s: str, f: str, paths: dict, now: dict) -> None:
    keys = ["site_id", "ts", "energy"]
    out = None
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            m = json.load(fh)
        if (list(x.columns) != keys + [f"kwh_{sd}"] or {k: m.get(k) for k in now} != now or m.get("settings_ok") is not True
                or m.get("rep") is not False):
            sys.exit(f"[중단] 시드 저장본 열·설정이 예상과 다름: {paths[sd]}")
        if out is None:
            out = x
        else:
            if not out[keys].equals(x[keys]):
                sys.exit(f"[중단] 시드 저장본 행이 서로 다름: {paths[sd]}")
            out[f"kwh_{sd}"] = x[f"kwh_{sd}"].to_numpy()
    p = pred_path(tag, s, f)
    if os.path.exists(p):
        sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음): {p}")
    out.to_parquet(p, index=False)
    with open(meta_path(p), "w", encoding="utf-8") as fh:
        json.dump({**now, "seeds": SETS[s]}, fh, ensure_ascii=False, indent=1)
    done(f"{MODEL_NAME[tag]} {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(tag: str, s: str, f: str) -> dict:
    p = pred_path(tag, s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    want = now_meta(tag)
    if {k: saved.get(k) for k in want} != want or saved.get("seeds") != SETS[s]:
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")
    if CK_SHA[0] is not None and saved.get("cams_sha") != CK_SHA[0]:
        sys.exit(f"[중단] 세트 파일의 CAMS 열 값 해시가 지금 계산한 값과 다름: {p}")
    if tag == STE_TAG:
        with open(meta_path(Q8.teacher_path(s, f)), encoding="utf-8") as fh:
            tm = json.load(fh)
        if saved.get("teacher_y_sha") != tm.get("y_teacher_sha") or saved.get("teacher_seed") != Q8.teacher_seed(s):
            sys.exit(f"[중단] 학생e 세트 파일의 교사 OOF가 저장본과 다름: {p}")
    return saved


def train_cell(tag: str, cfg_t, F, gen_raw, smp, s: str, f: str, resume: bool, now: dict) -> None:
    if os.path.exists(pred_path(tag, s, f)):
        if not resume:
            sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(tag, s, f)}")
        set_meta_ok(tag, s, f)
        print(f"  {MODEL_NAME[tag]} {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    paths = {}
    for sd in SETS[s]:
        q = seed_path(tag, s, f, sd)
        paths[sd] = q
        if os.path.exists(q):
            if not resume:
                sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
            print(f"  {MODEL_NAME[tag]} {s} {f} 시드 {sd}: 저장본 사용", flush=True)
        else:
            train_seed(tag, cfg_t, F, gen_raw, smp, s, f, sd, q, now)
        if (s, f) == DET_CELL and sd == DET_SEED:     # 결정성 확인: 같은 시드를 한 번 더 학습
            r = seed_path(tag, s, f, sd, rep=True)
            if os.path.exists(r):
                if not resume:
                    sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {r}")
                print(f"  {MODEL_NAME[tag]} {s} {f} 시드 {sd} 결정성 확인 2회차: 저장본 사용", flush=True)
            else:
                train_seed(tag, cfg_t, F, gen_raw, smp, s, f, sd, r, now, rep=True)
            check_det(tag, s, f, sd)
    assemble(tag, s, f, paths, now)


def train_student_cell(cfg, cfg_t, F, gen_raw, sites, smp, s: str, f: str, resume: bool) -> None:
    """학생e 한 칸: 저장된 교사 OOF(교사는 다시 학습하지 않음)로 정답을 바꾸고 → 시드 3개 → 세트 파일 → 정답을 되돌린다."""
    if os.path.exists(pred_path(STE_TAG, s, f)) and resume:
        set_meta_ok(STE_TAG, s, f)
        print(f"  학생e {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    if not os.path.exists(Q8.teacher_path(s, f)):
        sys.exit(f"[중단] 저장된 교사 OOF 없음 → 교사를 다시 학습하지 않고 멈춤: {Q8.teacher_path(s, f)}")
    check_y(F, False)
    m, yT, tmeta = Q8.run_teacher(cfg, F, sites, smp, s, f, resume=True)
    now = now_meta(STE_TAG, {"teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": tmeta["seed"], "cams_sha": CK_SHA[0]})
    y0 = Q8.set_student_y(F, m, yT)
    try:
        _, start, _ = fold_of(f)
        tr = ((F[17].ts < start) & ~F[17].exclude).to_numpy()
        if not np.array_equal(F[17].y.to_numpy(dtype="float32")[tr], yT[(~F[17].exclude.to_numpy())[m]]):
            sys.exit("[중단] 학생e 학습 행의 y가 교사 OOF와 다름")
        done(f"학생e 정답 교체: {s} {f} 학습 {int(tr.sum()):,}행의 y ← 저장된 교사 OOF ŷ_T (교사 시드 {tmeta['seed']}, 다시 학습하지 않음)")
        train_cell(STE_TAG, cfg_t, F, gen_raw, smp, s, f, resume, now)
    finally:
        F[17]["y"] = y0
    check_y(F, False)


def train_both(cfg, cfg_t, F, gen_raw, sites, smp, cells: list, resume: bool) -> None:
    for s, f in cells:
        train_student_cell(cfg, cfg_t, F, gen_raw, sites, smp, s, f, resume)
        check_y(F, False)
        train_cell(CBE_TAG, cfg_t, F, gen_raw, smp, s, f, resume, now_meta(CBE_TAG, {"cams_sha": CK_SHA[0]}))


# ---------------------------------------------------------------- 판정 보고
def bundle_w_p22(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) Se·Ce 묶음 합 → (2) 50:50 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, Se, Ce). P21은 적용하지 않는다."""
    gs = bundles(st, f, mirror, cap, tag=STE_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CBE_TAG)
    Q5.same_rows(gs, gc_)
    S, C = gs.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(S, C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C


def cell_numbers(s: str, f: str, par, mirror, cap, smp, smp_df) -> dict:
    """한 칸의 기준·후보 W와 참고 값(판정에 안 씀)."""
    set_meta_ok(STE_TAG, s, f)
    set_meta_ok(CBE_TAG, s, f)
    N13.set_meta_ok(STM_TAG, s, f)
    N13.set_meta_ok(CBM_TAG, s, f)
    gp, fp, rp, dp, Sm, Cm = N13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
    gm, fc, rc, dc, Se, Ce = bundle_w_p22(s, f, par, mirror, cap, smp, smp_df)
    Q5.same_rows(gp, gm)
    s_, tb, _ = par[f]
    t = years(gp.ts)
    a_ = gp.actual.to_numpy(dtype="float64")
    base = gp[["group", "ts", "actual"]]
    fSe, fCe, fSm, fCm = (dg_apply(v, s_, t, tb) for v in (Se, Ce, Sm, Cm))
    wSe, wCe, wSm, wCm = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fSe, fCe, fSm, fCm))
    wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
    h = gp.ts.dt.hour.to_numpy()
    dwr = wt * (np.abs(fc - a_) - np.abs(fp - a_))
    bd = {lab: float(dwr[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
    if abs(sum(bd.values()) - (rc["W"] - rp["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
        sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
    dd = dc - dp
    cut, old, new = CYCLE_SPLIT[f]
    cyc = {old: float(dd[[d < cut for d in dd.index]].sum()), new: float(dd[[d >= cut for d in dd.index]].sum())}
    if abs(sum(cyc.values()) - (rc["W"] - rp["W"])) >= 1.0:
        sys.exit("[중단] 판별 합계 ≠ fold ΔW")
    ref = float(dd[[REF_FROM <= d <= REF_TO for d in dd.index]].sum()) if f == "fold3" else float("nan")
    return {"W_P13": rp["W"], "W_P22": rc["W"], "dw": rc["W"] - rp["W"], "res": rc, "d_base": dp, "d_cand": dc,
            "solo": {"학생e": wSe, "CatBooste": wCe, "학생m": wSm, "CatBoostm": wCm}, "spread": 0.5 * (wSe + wCe) - rc["W"], "bands": bd, "ref": ref, "cyc": cyc,
            "rho": {"학생e·CatBooste": rho_mid(fSe, fCe, a_, gp.ts), "학생m·CatBoostm(P13)": rho_mid(fSm, fCm, a_, gp.ts),
                    "학생e·학생m": rho_mid(fSe, fSm, a_, gp.ts), "CatBooste·CatBoostm": rho_mid(fCe, fCm, a_, gp.ts)}}


def imp_table(cells: list) -> tuple[pd.DataFrame, str]:
    """시드 메타의 CAMS 열 중요도(학생e LightGBM gain, CatBooste 기본 중요도) 표와 요약."""
    rows = []
    for tag in (STE_TAG, CBE_TAG):
        for s, f in cells:
            for sd in SETS[s]:
                p = meta_path(seed_path(tag, s, f, sd))
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as fh:
                        im = json.load(fh).get("ce_importance") or {}
                    for c in COLS:
                        x = im.get(c) or {}
                        rows.append({"모델": MODEL_NAME[tag], "열": c, "세트": s, "fold": f, "시드": sd, "비중": x.get("share"), "순위": x.get("rank"), "열 수": x.get("n")})
    t = pd.DataFrame(rows)
    if t.empty:
        return t, ""
    summ = "; ".join(f"{k[0]} {k[1]} 비중 중앙값 {g['비중'].median():.4f}(범위 {g['비중'].min():.4f}~{g['비중'].max():.4f}), 순위 중앙값 {g['순위'].median():.0f}/{int(g['열 수'].iloc[0])}"
                     for k, g in t.groupby(["모델", "열"], sort=False))
    return t, summ


def ck_sha_consistent(cells: list) -> str:
    """세트 파일들의 CAMS 열 값 해시가 모두 같은지 (다르면 멈춘다)."""
    shas = set()
    for tag in (STE_TAG, CBE_TAG):
        for s, f in cells:
            with open(meta_path(pred_path(tag, s, f)), encoding="utf-8") as fh:
                shas.add(json.load(fh).get("cams_sha"))
    if len(shas) != 1 or None in shas:
        sys.exit(f"[중단] 세트 파일의 CAMS 열 값 해시가 서로 다름: {shas}")
    return next(iter(shas))


def det_text() -> str | None:
    if not os.path.exists(DET_CSV):
        return None
    d = pd.read_csv(DET_CSV, encoding="utf-8-sig")
    return "결정성 확인(fold2·S1 시드 2024 2회) " + ", ".join(f"{r.model} 값·파일 {'같음' if bool(r.value_same) and bool(r.file_same) else '다름'}" for r in d.itertuples())


def cell_lines(c: tuple, v: dict) -> list[str]:
    so = v["solo"]
    return [f"[{c[0]} {c[1]}] 단독+DG W: 학생e {so['학생e']:,.0f} | CatBooste {so['CatBooste']:,.0f} | 학생m {so['학생m']:,.0f} | CatBoostm {so['CatBoostm']:,.0f} (원)",
            f"  학생e − 학생m {(so['학생e'] - so['학생m']) / M_:+.3f}M, CatBooste − CatBoostm {(so['CatBooste'] - so['CatBoostm']) / M_:+.3f}M",
            "  한낮(ts 11~15) 오차 상관(DG 뒤): " + ", ".join(f"{k} {r:.4f}" for k, r in v["rho"].items()),
            f"  분산 효과 0.5 × (W_Se + W_Ce) − W_P22 = {v['spread'] / M_:+.3f}M",
            "  시간대별 ΔW (백만 원): " + ", ".join(f"{k} {b / M_:+.3f}" for k, b in v["bands"].items())
            + (f" | fold3 대상일 {REF_FROM}~{REF_TO} ΔW {v['ref'] / M_:+.3f}M" if c[1] == "fold3" else ""),
            "  판별 ΔW (대상일 기준, PLAN 5장): " + ", ".join(f"{k} {x / M_:+.3f}M" for k, x in v["cyc"].items())]


def screen_report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> bool:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    n = {c: cell_numbers(*c, par, mirror, cap, smp, smp_df) for c in SCREEN_CELLS}
    check_log({c: n[c]["W_P13"] for c in SCREEN_CELLS}, {c: f"cv3p13:P13:{c[0]}:{c[1]}" for c in SCREEN_CELLS}, log, "기준 P13+DG")
    csha = ck_sha_consistent(SCREEN_CELLS)
    f2 = n[("S1", "fold2")]["dw"]
    mean = float(np.mean([n[c]["dw"] for c in SCREEN_CELLS]))
    ok = screen_pass(mean, f2)
    out(f"===== [P22] 1단계 선별 (S1·fold2, S1·fold3) {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    for c in SCREEN_CELLS:
        out(f"{c[0]} {c[1]}: P13+DG W {n[c]['W_P13']:,.0f}원 (로그 cv3p13 1원 이내) → P22+DG W {n[c]['W_P22']:,.0f}원, ΔW {n[c]['dw']:+,.0f}원 ({n[c]['dw'] / M_:+.3f}M)")
    out(f"두 칸 평균 ΔW {mean:+,.0f}원 ({mean / M_:+.3f}M) (문턱 < {SCREEN_MEAN_THR / M_:+.1f}M, 경계 불통과) | fold2·S1 ΔW {f2 / M_:+.3f}M "
        f"(문턱 ≤ {SCREEN_F2_MAX / M_:+.1f}M, 경계 통과)")
    out(f"→ {'통과' if ok else '미달 → P22를 닫는다 (2단계 실행 안 함)'}")
    out(f"\n=== (참고, 선별에 안 씀) 세트 파일 CAMS 열 값 해시 {csha[:16]}… (4개 같음) ===")
    for c in SCREEN_CELLS:
        for x in cell_lines(c, n[c]):
            out(x)
    it, imp_txt = imp_table(SCREEN_CELLS)
    if not it.empty:
        out("\n=== (참고) CAMS 열 중요도 (학생e LightGBM gain 비중, CatBooste 기본 중요도 비중, 165열 중 순위) ===\n" + it.to_string(index=False))
        out(imp_txt)
    rep = det_text()
    if rep:
        out(rep)
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간 ===\n" + tm[["model", "set", "fold", "seed", "rep", "fit_sec", "t_sec", "kt_share", "kt_rank", "tcc_share", "tcc_rank"]].to_string(index=False))
        tm_txt = f"학습+예측 합 {fmt(pd.to_numeric(tm.t_sec, errors='coerce').sum())} ({len(tm)}회, 결정성 2회차 포함)"
        out(tm_txt)
    with open(SCREEN_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    if write_log:
        if ok:
            print("(1단계 통과라 선별 memo를 쓰지 않음, 판정 memo는 --report-only --log)", flush=True)
        elif (log.experiment == MEMO_SCREEN).any():
            sys.exit(f"[중단] experiment_log에 {MEMO_SCREEN} 행이 이미 있음")
        else:
            rho_t = "; ".join(f"{c[0]} {c[1]} " + ", ".join(f"{k} {r:.3f}" for k, r in n[c]["rho"].items()) for c in SCREEN_CELLS)
            solo_t = "; ".join(f"{c[0]} {c[1]} 학생e − 학생m {(n[c]['solo']['학생e'] - n[c]['solo']['학생m']) / M_:+.3f}M·CatBooste − CatBoostm "
                               f"{(n[c]['solo']['CatBooste'] - n[c]['solo']['CatBoostm']) / M_:+.3f}M" for c in SCREEN_CELLS)
            cyc_t = "; ".join(f"{c[0]} {c[1]} " + "·".join(f"{k} {x / M_:+.3f}M" for k, x in n[c]["cyc"].items()) for c in SCREEN_CELLS)
            log_experiment([(MEMO_SCREEN, (
                f"[P22] 1단계: 0.5 × 학생e + 0.5 × CatBooste, 결합 뒤 DG. P13에서 입력 열 cams_kt·cams_tcc(CAMS 전 지구 예보 D-2 12 UTC, 원천 −1020분) 2개만 더함(165열, 학생 정답 = 저장된 교사 OOF), "
                f"src/cv3_p22.py, 기준 P13+DG(cv3_p13 저장 예측): ΔW S1 fold2 {f2 / M_:+.3f}M, S1 fold3 {n[('S1', 'fold3')]['dw'] / M_:+.3f}M, 두 칸 평균 {mean / M_:+.3f}M "
                f"(문턱 평균 < −0.3M 그리고 fold2 ≤ +0.3M) → 미달, P22를 닫음. 참고(선별에 안 씀) 단독+DG {solo_t}, 한낮 상관 {rho_t}, 분산 효과 "
                + "/".join(f"{n[c]['spread'] / M_:+.3f}" for c in SCREEN_CELLS) + f"(fold2/fold3), fold3 2025-01~05 {n[('S1', 'fold3')]['ref'] / M_:+.3f}M, 판별 ΔW {cyc_t}"
                + (f", CAMS 열 중요도 {imp_txt}" if imp_txt else "") + (f", {rep}" if rep else "") + (f", {tm_txt}" if tm_txt else "") + ". "
                f"[G5]에서 닫은 외부 기상 새 열 실험을 CAMS에 한해 다시 연 실험. 규칙 CLAUDE.md [P22] 2026-11-11 16:25 고정(커밋 {RULE_COMMIT}). "
                "제출 파일 없음, 운영 모델 변경 없음."), "NA", "NA", "NA", "NA")])
            print(f"experiment_log에 {MEMO_SCREEN} 추가", flush=True)
    print(f"\n기록: {SCREEN_OUT}", flush=True)
    return ok


def gate_from_log(log: pd.DataFrame, remaining: int | None = None) -> tuple[bool, str]:
    """[P22-SUB]·[SUB-1106] 생성 조건을 experiment_log로 확인한다: memo:P13 CAMS P22 판정의 판정 등급·가드 위반 문구 + 로그 4칸으로 다시 계산한 A(P22 − P13).
    반환 (충족 여부, 설명). 기록이 없으면 충족 아님. remaining은 selftest에서만 넘긴다(기본은 submission_log로 센다)."""
    memo = log.loc[log.experiment == MEMO, "change"]
    if memo.empty:
        return False, f"{MEMO} 행 없음"
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    names = [(f"cv3p22:P22:{s}:{f}", f"cv3p13:P13:{s}:{f}") for s in RUN_SETS for f in JUDGE]
    miss = [n for pair in names for n in pair if n not in W.index]
    if miss:
        return False, f"로그 행 없음 {miss}"
    a_m = float(np.mean([W[c] - W[b] for c, b in names])) / M_
    txt = str(memo.iloc[-1])
    m = re.search(r"판정 v2 fold2·3 → ([^,]+?), 최종", txt)
    g = re.search(r"가드 위반 ([^.]+?)\.", txt)
    if not (m and g):
        return False, "판정 문구를 읽지 못함"
    raw, bad = m.group(1), ([] if g.group(1) == "없음" else [g.group(1)])
    rem = remaining_submissions() if remaining is None else remaining
    thr = sub_threshold(rem)
    return sub_gate(raw, bad, a_m, rem), (f"판정 {raw}, 가드 위반 {g.group(1)}, A {a_m:+.3f}M (로그 4칸, P22 − P13), 남은 제출 {rem}회 → 기준 "
                                          + ("새 후보에 쓰지 않음" if thr is None else f"A ≤ {thr}M"))


def report2(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    cells = [(s, f) for f in JUDGE for s in RUN_SETS]
    W, D, NB = {}, {}, {}
    rows = []
    for s, f in cells:
        v = cell_numbers(s, f, par, mirror, cap, smp, smp_df)
        NB[(s, f)] = v
        W[("base", s, f)], W[("cand", s, f)] = v["W_P13"], v["W_P22"]
        D[("base", s, f)], D[("cand", s, f)] = v["d_base"], v["d_cand"]
        rows.append({"세트": s, "fold": f, "기준 P13+DG W (원)": f"{v['W_P13']:,.0f}", "P22+DG W (원)": f"{v['W_P22']:,.0f}",
                     "ΔW (원)": f"{v['dw']:+,.0f}", "ΔW ÷ 기준 %": f"{v['dw'] / v['W_P13'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s, f in cells}, {(s, f): f"cv3p13:P13:{s}:{f}" for s, f in cells}, log, "기준 P13+DG")
    csha = ck_sha_consistent(cells)
    out(f"===== [P22] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: 0.5 × 학생e {STE_TAG}({LGB_ROUNDS}라운드, 165열) + 0.5 × CatBooste {CBE_TAG}({CB_ITERS}회, 165열), 그 뒤 DG (P21 없음) "
        f"| 기준 P13+DG W = 로그 cv3p13 (1원 이내) | 세트 파일 CAMS 열 값 해시 {csha[:16]}… (8개 같음)")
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
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P22-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P22-SUB]·[SUB-1106] (A는 로컬 기준 P13+DG, P21 없이) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
        f"기각 아님 {raw != '기각'}, A {st['A']:+.3f}M → " + ("생성 조건 충족 → 사용자 사전 승인으로 제출 파일 생성·[P22-SUB] 점검 (제출은 하지 않음)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
    ref = {s: NB[(s, "fold3")]["ref"] for s in RUN_SETS}
    ref_mean = float(np.mean(list(ref.values())))
    out(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ===")
    out(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for s, f in cells:
            row[f"{f} {s}"] = f"{NB[(s, f)]['bands'][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([NB[c]['bands'][lab] for c in cells]) / M_:+.3f}"
        brows.append(row)
    out("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    orows = [{"세트": s, "fold": f, "학생e − 학생m (M)": f"{(NB[(s, f)]['solo']['학생e'] - NB[(s, f)]['solo']['학생m']) / M_:+.3f}",
              "CatBooste − CatBoostm (M)": f"{(NB[(s, f)]['solo']['CatBooste'] - NB[(s, f)]['solo']['CatBoostm']) / M_:+.3f}",
              **{f"한낮 상관 {k}": f"{r:.4f}" for k, r in NB[(s, f)]["rho"].items()}, "분산 효과 (M)": f"{NB[(s, f)]['spread'] / M_:+.3f}",
              **{f"판 {k} ΔW (M)": f"{x / M_:+.3f}" for k, x in NB[(s, f)]["cyc"].items()}, "P22 ΔW (M)": f"{NB[(s, f)]['dw'] / M_:+.3f}"} for s, f in cells]
    out("\n=== (참고) 단독 + DG의 P13 쪽 단독 대비 ΔW, 한낮 오차 상관, 분산 효과, 판별 ΔW (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    solo_m = {k: float(np.mean([NB[c]["solo"][k + "e"] - NB[c]["solo"][k + "m"] for c in cells])) / M_ for k in ("학생", "CatBoost")}
    out("단독+DG ΔW 4칸 평균: 학생e − 학생m " + f"{solo_m['학생']:+.3f}M, CatBooste − CatBoostm {solo_m['CatBoost']:+.3f}M")
    corr_m = {k: float(np.mean([NB[c]["rho"][k] for c in cells])) for k in next(iter(NB.values()))["rho"]}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean([NB[c]["spread"] for c in cells])) / M_
    out(f"분산 효과 0.5 × (W_Se + W_Ce) − W_P22 평균 {spread_v:+.3f}M (P13 +3.127M)")
    cyc_m = {f: {k: float(np.mean([NB[(s, f)]["cyc"][k] for s in RUN_SETS])) / M_ for k in NB[("S1", f)]["cyc"]} for f in JUDGE}
    out("판별 ΔW 두 세트 평균: " + "; ".join(f"{f} " + ", ".join(f"{k} {v:+.3f}M" for k, v in cyc_m[f].items()) for f in JUDGE))
    s1m = float(np.mean([NB[c]["dw"] for c in SCREEN_CELLS])) / M_
    out(f"1단계 두 칸(S1 fold2·fold3) 평균 {s1m:+.3f}M, 4칸 A {st['A']:+.3f}M")
    it, imp_txt = imp_table(cells)
    if not it.empty:
        out("\n=== (참고) CAMS 열 중요도 (학생e LightGBM gain 비중, CatBooste 기본 중요도 비중, 165열 중 순위) ===\n" + it.to_string(index=False))
        out(imp_txt)
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        main_ = tm[~tm.rep.astype(str).str.lower().eq("true")]
        tm_txt = "학습+예측 합(결정성 2회차 제외) " + ", ".join(f"{k} {fmt(v)}" for k, v in main_.groupby("model", sort=False).t_sec.sum().items())
        out("\n" + tm_txt + f", 전체 합 {fmt(tm.t_sec.sum())} ({len(tm)}회)")
    rep = det_text()
    if rep:
        out(rep)
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p22:P22:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p22 또는 memo:P13 CAMS P22 판정 행이 이미 있음 → 추가 안 함")
    text0 = ("[P22] 0.5 × 학생e + 0.5 × CatBooste, 결합 뒤 DG. P13에서 입력 열 cams_kt·cams_tcc(CAMS 전 지구 예보 D-2 12 UTC, 사각형 195점 평균, 원천 −1020분) "
             "2개만 더함(165열, 학생 정답 = 저장된 교사 OOF, 세트 시드 3개 중앙값)")
    log_experiment([(f"cv3p22:P22:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", NB[(s, f)]["res"]["S"], NB[(s, f)]["res"]["W"],
                     NB[(s, f)]["res"]["R"], NB[(s, f)]["res"]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p22.py: 기준 P13+DG(cv3_p13 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 1단계 S1 두 칸 평균 {s1m:+.3f}M·fold2 {dws['S1']['fold2'] / M_:+.3f}M로 통과(문턱 평균 < −0.3M 그리고 fold2 ≤ +0.3M), 2단계는 사용자 사전 승인. "
            f"참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, 단독+DG 4칸 평균 학생e − 학생m {solo_m['학생']:+.3f}M·CatBooste − CatBoostm "
            f"{solo_m['CatBoost']:+.3f}M, 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + f", 분산 효과 평균 {spread_v:+.3f}M(P13 +3.127M), "
            "판별 ΔW " + "; ".join(f"{f} " + "·".join(f"{k} {v:+.3f}M" for k, v in cyc_m[f].items()) for f in JUDGE)
            + (f", CAMS 열 중요도 {imp_txt}" if imp_txt else "") + (f", {tm_txt}" if tm_txt else "") + (f", {rep}" if rep else "") + ", 모델 설정 확인 통과. "
            f"[P22-SUB]·[SUB-1106](A는 로컬 기준 P13+DG, P21 없이) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}"
            + (" → 사용자 사전 승인으로 제출 파일 생성·점검(제출은 안 함)" if sg else ", 제출 파일 없음")
            + f". [G5]에서 닫은 외부 기상 새 열 실험을 CAMS에 한해 다시 연 실험. 규칙 CLAUDE.md [P22] 2026-11-11 16:25 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p22 행 {len(names)}개와 {MEMO} 추가", flush=True)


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
    F, gen_raw, cfg, cfg_t = precheck(sites, cap, mirror, smp, smp_df, log, par)
    stop = start_watchdog(check=power_ok, note=False)
    train_both(cfg, cfg_t, F, gen_raw, sites, smp, SCREEN_CELLS, a.resume)
    done("1단계 학습 (학생e 6회, CatBooste 6회, 결정성 확인 2회)")
    ok = screen_report(par, mirror, cap, smp, smp_df, log, False)
    done("1단계 선별 보고")
    if not ok:
        stop.set()
        print("\n1단계 미달 → P22를 닫는다. 기록은 --screen-report --log", flush=True)
        return
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if STAGE2_TEXT not in rule_block(fh.read(), RULE_KEY, SUB_HEAD):
            stop.set()
            sys.exit("[중단] CLAUDE.md [P22]에 2단계 사전 승인 표시가 없음 → 2단계 학습 안 함")
    done("2단계 시작 조건: 1단계 통과, 사용자 사전 승인 표시 있음")
    train_both(cfg, cfg_t, F, gen_raw, sites, smp, STAGE2_CELLS, a.resume)
    stop.set()
    del F
    gc.collect()
    done("2단계 학습 (학생e 6회, CatBooste 6회)")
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
    print(f"\n===== cv3_p22 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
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
