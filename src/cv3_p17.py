"""[P17] 최근 연도 가중: 학습 가중치에 연도 계수 0.8^n만 곱한다(학생·CatBoost 둘 다). P17 = 0.5 × 학생r + 0.5 × CatBoostr + DG, 기준 P13+DG.
규칙: CLAUDE.md [P17]·[P17-SUB]·[P17-LB] (2026-11-09 00:21 실행 전 고정, 커밋 8bed226). 설계·계산 순서: 그 커밋의 docs/PLAN_p17_20261109.md.
P16 결과(0421f7f)를 본 뒤의 설계다. 동기는 P15 리더보드 악화의 원인 후보 "학습 구간 평균의 노후화"다. E4 때 최근 가중치(cv3rec) 결과도 본 뒤다.

    python src/cv3_p17.py --run --no-other-training           # 사전 확인 → 4칸 학습(학생r 12회, CatBoostr 12회 + 결정성 확인 2회) → 판정 v2 보고 (기록 없음)
    python src/cv3_p17.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p17.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p17:P17:<세트>:<fold>, memo:최근 연도 가중 P17 판정)
    python src/cv3_p17.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)

피처 생성 시각·원천 종류: G2 163열 그대로다(예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  새 피처·외부 자료·패키지·다운로드는 없다. 평가 구간 실적·SMP·실측은 읽지 않는다.
연도 계수 (학습 가중치, 피처 아님): 대상일 = ts − 1시간의 날짜(cv3_p8.target_days). D_end = 그 fold 학습 행(ts < fold 시작, exclude 아님)의 대상일 최댓값
  (fold 시작 대상일의 전날이어야 한다). n = floor((D_end − 대상일) ÷ 365.25일), 계수 = 0.8^n.
  가중치 w(train SMP × k × 설비용량 × cs 분모, pipeline.train_predict가 fit에 넘기는 값)에 곱하기만 한다: w_r = w × 0.8^n.
학습: pipeline.train_predict 안의 fit만 hook으로 바꾼다(pipeline.py는 고치지 않는다). hook이 X.index(학습 행 위치) 순서의 계수를 w에 곱한 뒤 학습한다.
  학생r: P13 학생m 경로(pipeline.LGB_PARAMS, cfg "params"에 시드만, cfg "n_rounds" 1800). 학습 정답 = 저장된 교사 OOF(교사는 다시 학습하지 않는다).
  CatBoostr: P13 CatBoostm 경로(cv3_p3.CB_PARAMS에서 iterations만 2400). 정답은 실적.
학습마다 가중치 확인: X.index = 학습 행 위치, 넘어온 w = pipeline.train_weights × pipeline.cs_denom(따로 계산)과 정확히 같음, n별 Σ w_r ÷ Σ w = 0.8^n(1e-12).
학습마다 모델 설정 확인: 피처 G2 163열 해시, 학생r Booster = LGB_PARAMS(seed만)·나무 1800개, CatBoostr 실제 설정 = P3 설정(iterations 2400·random_seed만).
결정성 확인: fold2·S1 시드 2024를 두 모델 각각 2회 학습해 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다(두 번째 예측은 _rep 파일, 판정에 안 씀).
계수·연도 길이·라운드·비율·시드를 바꾸는 명령줄 인자는 없다. 제출 파일은 이 스크립트가 만들지 않는다(src/make_p17_submission.py).
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_{E4csF1G2dsr,E4csF1G2cbr}_<세트>_<fold>[_seed<시드>[_rep]].parquet·.json,
  outputs/p17_fold_times.csv, p17_determinism.csv, p17_weights.csv, p17_report.txt, p17_status.txt, p17_run.log, p17_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, hashlib, json, os, re, subprocess, sys, time, traceback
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
import cv3_p13 as N13
import cv3_p14 as N14
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
STM_TAG, CBM_TAG = N13.STM_TAG, N13.CBM_TAG           # P13 저장 예측 "E4csF1G2dsm"·"E4csF1G2cbm" (기준·참고 비교)
STR_TAG, CBR_TAG = "E4csF1G2dsr", "E4csF1G2cbr"       # r = recent
LGB_ROUNDS, CB_ITERS = 1800, 2400                     # P13과 같음
LR = 0.06                                             # pipeline.LGB_PARAMS·cv3_p3.CB_PARAMS 학습률 그대로
RATE = 0.8                                            # 연도 계수 밑. 하나만, 결과 뒤 바꾸지 않는다
YEAR_DAYS = 365.25
RATIO_TOL = 1e-12                                     # n별 Σ w_r ÷ Σ w와 0.8^n의 상대 오차 허용
D_END_WANT = {"fold2": "2023-05-31", "fold3": "2024-05-31", "final": "2025-05-31"}
DET_CELL, DET_SEED = ("S1", "fold2"), 2024
RULE_KEY = "[P17] 최근 연도 가중 결합 판정 (2026-11-09 00:21 실행 전 고정"
RULE_COMMIT = "8bed226"
CHANGE_TEXT = "변경은 하나다: 학습 가중치에 연도 계수 0.8^n을 곱한다(학생·CatBoost 둘 다, 0.8 하나, 결과를 본 뒤 바꾸지 않는다)"
N_TEXT = "n = floor((D_end − 행의 대상일) ÷ 365.25일), 대상일 = ts − 1시간의 날짜(cv3_p8.target_days)"
DEND_TEXT = "D_end = 그 fold 학습 행(ts < fold 시작, exclude 아님)의 대상일 최댓값이고 fold 시작 대상일의 전날이어야 한다(fold2 2023-05-31, fold3 2024-05-31, 제출 경로 2025-05-31, 다르면 멈춘다)"
W_TEXT = "w_r = w × 0.8^n"
BLEND_TEXT = "P17 = 0.5 × 학생r + 0.5 × CatBoostr, 그 뒤 DG"
WCHECK_TEXT = "넘어온 w = 학습 행의 pipeline.train_weights × pipeline.cs_denom을 따로 계산한 값과 정확히 같음, n별 Σ w_r ÷ Σ w = 0.8^n(상대 오차 1e-12 이내)"
DET_TEXT = "fold2·S1 시드 2024를 학생r·CatBoostr 각각 2회 학습해 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다"
SUB_APPROVAL = "(사용자 사전 승인 2026-11-09, 결과 전: 판정이 생성 조건을 충족하면 승인 없이 제출 파일을 만들고 [P17-SUB] 점검까지 한다"
RULE_TEXTS = (RULE_KEY, CHANGE_TEXT, N_TEXT, DEND_TEXT, W_TEXT, BLEND_TEXT, WCHECK_TEXT, DET_TEXT, SUB_APPROVAL)
CELLS = [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")]
P13_MEAN_M = 128.834
G2_CHECK_SEED = 2024
MEMO = "memo:최근 연도 가중 P17 판정"
MODEL_NAME = {STR_TAG: "학생r", CBR_TAG: "CatBoostr"}
BASE_TAG = {STR_TAG: STM_TAG, CBR_TAG: CBM_TAG}
BEFORE = TRAIN_END + pd.Timedelta(hours=1)            # 제출 경로의 학습 구간 끝 (= 평가 구간 첫 시각)

TIMES = f"{OUTD}/p17_fold_times.csv"
DET_CSV = f"{OUTD}/p17_determinism.csv"
W_CSV = f"{OUTD}/p17_weights.csv"
REPORT_OUT = f"{OUTD}/p17_report.txt"
STATUS = f"{OUTD}/p17_status.txt"
AV_REPORT = f"{OUTD}/p17_availability_report.csv"
RUNLOG = f"{OUTD}/p17_run.log"
LAST = ["시작 전"]
Y0_SHA = [None]                       # 학습 프레임 원래 정답 y의 해시 (학생 정답 교체 뒤 되돌렸는지 확인)
COEF = {}                             # fold → (행별 계수 배열, n 배열, D_end 문자열, 학습 행 계수 해시)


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


# ---------------------------------------------------------------- 연도 계수
def year_n(days: np.ndarray, d_end: np.datetime64) -> np.ndarray:
    """n = floor((D_end − 대상일) ÷ 365.25일). days·d_end는 datetime64[D]. 날짜 차이는 정수 일."""
    delta = (np.datetime64(d_end, "D") - np.asarray(days, dtype="datetime64[D]")).astype("int64")
    return np.floor(delta / YEAR_DAYS).astype("int64")


def year_coef(n: np.ndarray) -> np.ndarray:
    """계수 = 0.8^n (float64)."""
    return np.power(RATE, np.asarray(n, dtype="float64"))


def day_before_start(before: pd.Timestamp) -> str:
    """fold 시작(첫 검증 시각)의 대상일 전날 = 기대 D_end."""
    first = Q8.target_days(pd.Series([before]))[0]
    return str(first - np.timedelta64(1, "D"))


def coef_for(d17: pd.DataFrame, before: pd.Timestamp, where: str) -> tuple[np.ndarray, np.ndarray, str]:
    """d17 행별 계수(ts < before 행만, 그 밖은 NaN)·n(그 밖은 −1)·D_end. D_end = 학습 행(ts < before, exclude 아님) 대상일 최댓값이고 before 대상일 전날이어야 한다."""
    early = (d17.ts < before).to_numpy()
    tr = early & ~d17.exclude.to_numpy()
    days = Q8.target_days(d17.ts)
    d_end = days[tr].max()
    want = day_before_start(before)
    if str(d_end) != want:
        sys.exit(f"[중단] {where}: D_end {d_end} ≠ fold 시작 대상일 전날 {want}")
    n = np.full(len(d17), -1, dtype="int64")
    n[early] = year_n(days[early], d_end)
    if (n[early] < 0).any():
        sys.exit(f"[중단] {where}: 학습 구간 행에 D_end 뒤 대상일이 있음")
    coef = np.full(len(d17), np.nan)
    coef[early] = year_coef(n[early])
    return coef, n, str(d_end)


def n_table(n: np.ndarray, w: np.ndarray, coef: np.ndarray) -> list[dict]:
    """n별 학습 행 수·원래 가중치 합·곱한 뒤 합·비율. 비율이 0.8^n과 상대 오차 1e-12 밖이면 ValueError."""
    w = np.asarray(w, dtype="float64")
    wr = w * coef
    rows = []
    for k in np.unique(n):
        sel = n == k
        a, b = float(w[sel].sum()), float(wr[sel].sum())
        ratio = b / a if a > 0 else float("nan")
        if not (a > 0 and abs(ratio / RATE ** int(k) - 1.0) <= RATIO_TOL):
            raise ValueError(f"n {k}: Σ w_r ÷ Σ w = {ratio} ≠ 0.8^{k}")
        rows.append({"n": int(k), "rows": int(sel.sum()), "w_sum": a, "wr_sum": b, "ratio": ratio, "coef": RATE ** int(k)})
    tot_a, tot_b = sum(r["w_sum"] for r in rows), sum(r["wr_sum"] for r in rows)
    for r in rows:
        r["w_share"], r["wr_share"] = r["w_sum"] / tot_a, r["wr_sum"] / tot_b
    return rows


def ntab_text(t: list[dict]) -> str:
    return ", ".join(f"n{r['n']} {r['rows']:,}행·몫 {r['w_share']:.3f}→{r['wr_share']:.3f}" for r in t)


# ---------------------------------------------------------------- 학습 (P13 경로, 가중치만 × 0.8^n, 가중치·모델 설정 확인)
def train_one(kind: str, cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, coef: np.ndarray, n_all: np.ndarray,
              total: int | None = None) -> tuple:
    """pipeline.train_predict 안의 fit만 바꿔 w × 계수로 한 번 학습·예측하고 가중치·모델 설정을 확인한다(어긋나면 ValueError).
    coef·n_all = TR[17] 행 순서의 계수·n. 반환 (예측, 모델, 피처, 학습 초, n별 가중치 표). total은 selftest 전용이다 (기본 = 규칙 값)."""
    total = (LGB_ROUNDS if kind == "lgb" else CB_ITERS) if total is None else total
    if kind == "lgb" and cfg.get("n_rounds") != total:
        raise ValueError(f"학생r cfg의 n_rounds {cfg.get('n_rounds')} ≠ {total}")
    if cfg.get("recency_hl") or cfg.get("weight", "smpkcap") != "smpkcap" or cfg.get("target") != "cs":
        raise ValueError(f"가중치 종류·목표가 P13과 다름: weight {cfg.get('weight')}, recency_hl {cfg.get('recency_hl')}, target {cfg.get('target')}")
    want = {"seed": seed}
    cache = {}
    orig = P.fit
    d17 = TR[17]

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=None):
        if objective != "l1" or params != want:
            raise ValueError(f"설정이 P13 경로와 다름: objective={objective}, params={params}")
        if "m" in cache:
            raise ValueError("fit이 두 번 불림 (mode both는 한 번)")
        idx = X.index.to_numpy()
        if not np.array_equal(idx, np.flatnonzero(tr_mask)):
            raise ValueError("X.index ≠ 학습 행 위치 (행 순서가 바뀜)")
        sub = pd.DataFrame({"ts": d17.ts.iloc[idx].reset_index(drop=True), "cap": d17.cap.to_numpy()[idx]})
        w_want = np.asarray(P.train_weights(sub, cfg, smp), dtype="float64") * P.cs_denom(pd.DataFrame({"ghi_cs": d17.ghi_cs.to_numpy()[idx]}))
        if w is None or not np.array_equal(np.asarray(w, dtype="float64"), w_want):
            raise ValueError("넘어온 가중치 ≠ train_weights × cs_denom (P13 가중치와 다름)")
        cf = coef[idx]
        if not np.isfinite(cf).all() or (cf <= 0).any():
            raise ValueError("학습 행 계수에 결측·0 이하가 있음")
        tab = n_table(n_all[idx], w_want, cf)
        wr = np.asarray(w, dtype="float64") * cf
        t0 = time.time()
        if kind == "lgb":
            if n_rounds != total:
                raise ValueError(f"LightGBM 라운드 {n_rounds} ≠ {total}")
            m = orig(X, y, wr, objective=objective, params=params, n_rounds=n_rounds)
            bad = N14.lgb_problems(m, seed, P.LGB_PARAMS["learning_rate"], total)
        else:
            m = N13.cb_fit_m(X, y, wr, seed, iterations=total)
            bad = C3.resolved_problems(C3.model_params(m), {**C3.CB_RESOLVED, "iterations": total, "random_seed": seed})
            if m.tree_count_ != total:
                bad.append(f"나무 {m.tree_count_} ≠ {total}")
        if bad:
            raise ValueError(f"모델 설정이 규칙과 다름 ({kind}): {bad}")
        cache.update(m=m, t=time.time() - t0, tab=tab)
        return m

    P.fit = hook
    try:
        p, _, feats = P.train_predict({**cfg, "params": want}, TR, PR, tr_mask, smp, return_models=True)
    finally:
        P.fit = orig
    return np.asarray(p, dtype="float64"), cache["m"], feats, cache["t"], cache["tab"]


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in RULE_TEXTS:
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    g2 = C3.g2_cfg_plan()
    f = P.feats_for(g2)
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or g2.get("target") != "cs" or g2.get("recency_hl") or g2.get("weight", "smpkcap") != "smpkcap"
            or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777] or C3.BLEND_WEIGHT != 0.5
            or (LGB_ROUNDS, CB_ITERS) != (1800, 2400) or (N13.LGB_ROUNDS, N13.CB_ITERS) != (1800, 2400) or P.N_ROUNDS != 600 or C3.CB_PARAMS["iterations"] != 1200
            or P.LGB_PARAMS["learning_rate"] != LR or C3.CB_PARAMS["learning_rate"] != LR or (RATE, YEAR_DAYS) != (0.8, 365.25)):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 목표 {g2.get('target')}, 가중치 {g2.get('weight')}/{g2.get('recency_hl')}, 시드 {SETS}, "
                 f"라운드 {LGB_ROUNDS}, 반복 {CB_ITERS}, 학습률 {P.LGB_PARAMS['learning_rate']}/{C3.CB_PARAMS['learning_rate']}, 계수 {RATE}/{YEAR_DAYS}")
    done(f"규칙 확인: 피처 {len(f)}개(G2 해시), 목표 cs, 가중치 smpkcap·recency_hl 없음, 연도 계수 {RATE}^n(n = floor(일 ÷ {YEAR_DAYS})), "
         f"학습률 {LR}, 학생 {LGB_ROUNDS}라운드, CatBoost {CB_ITERS}회, 비율 0.5·0.5")
    done(f"버전: {Q5.check_versions()}")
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
    done("기준 P13+DG 확인 (cv3_p14.check_p13_base와 같은 함수)")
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
            or cfg.get("target") != "cs" or cfg.get("recency_hl") or cfg.get("weight", "smpkcap") != "smpkcap"):
        sys.exit("[사전 확인 실패] G2 피처 이름·순서·목표·가중치 종류가 다르거나 교사 플래그·라운드·params·recency_hl 키가 있음")
    Q8.student_cfg(cfg)
    Q8.frames_clean(F)
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2, 목표 cs, 가중치 smpkcap, recency_hl 없음, 실측 열 없음")
    P.check_no_leak(feats, cfg, F, PR, where="P17 사전 확인")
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
    for key, before in (("fold2", fold_of("fold2")[1]), ("fold3", fold_of("fold3")[1]), ("final", BEFORE)):
        coef, n, d_end = coef_for(F[17], before, key)
        if d_end != D_END_WANT[key]:
            sys.exit(f"[사전 확인 실패] {key} D_end {d_end} ≠ {D_END_WANT[key]}")
        tr = ((F[17].ts < before) & ~F[17].exclude).to_numpy()
        u, c = np.unique(n[tr], return_counts=True)
        done(f"연도 계수 {key}: D_end {d_end}, 학습 행 n별 " + ", ".join(f"n{a} {b:,}행(계수 {RATE ** int(a):.4f})" for a, b in zip(u, c)))
        if key != "final":
            COEF[key] = (coef, n, d_end, arr_sha(coef[tr]))
    t3 = time.time()
    _, s2, e2 = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, s2, e2, smp)
    d = Q5.compare_g2(va, load_saved("E4csF1G2", "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    if P.fit.__name__ != "fit":
        sys.exit("[사전 확인 실패] pipeline.fit이 원래 함수가 아님")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} G2 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t3)})")
    Y0_SHA[0] = arr_sha(F[17].y.to_numpy(dtype="float32"))
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 칸 학습
def now_meta(tag: str, extra: dict | None = None) -> dict:
    base = {"model": MODEL_NAME[tag], "n_feats": N_G2, "feats_sha": FEATS_SHA, "rule_commit": RULE_COMMIT, "rate": RATE, "year_days": YEAR_DAYS}
    if tag == CBR_TAG:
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


def train_seed(tag: str, cfg, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, now: dict, rep: bool = False) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    check_y(F, tag == STR_TAG)
    coef, n_all, d_end, csha = COEF[fold]
    _, start, end = fold_of(fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    if arr_sha(coef[tr_mask]) != csha:
        sys.exit(f"[중단] {fold} 계수가 사전 확인 값과 다름")
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    kind = "lgb" if tag == STR_TAG else "cb"
    c = {**cfg, "n_rounds": LGB_ROUNDS} if kind == "lgb" else cfg
    tw, p0 = time.time(), power_str()
    lab = " (결정성 확인 2회차)" if rep else ""
    print(f"  학습 시작: {MODEL_NAME[tag]} {s} {fold} 시드 {seed}{lab} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    try:
        p, m, feats, t_fit, tab = train_one(kind, c, F, PR, tr_mask, smp, seed, coef, n_all)
    except ValueError as e:
        sys.exit(f"[중단] {MODEL_NAME[tag]} {s} {fold} 시드 {seed}: {e}")
    if len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA:
        sys.exit("[중단] 학습 피처가 G2 163열과 다름")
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
                                "settings_ok": True, "weights_ok": True, "rep": rep, "value_sha": arr_sha(va[col].to_numpy(dtype="float64")),
                                "n_table": tab, "power": f"{p0} → {power_str()}"})
    va.to_parquet(path, index=False)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    for r in tab:
        append_csv(W_CSV, {"model": MODEL_NAME[tag], "set": s, "fold": fold, "seed": seed, "rep": rep, "d_end": d_end, **r})
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME[tag], "set": s, "fold": fold, "seed": seed,
                       "rep": rep, "train_rows": int(tr_mask.sum()), "fit_sec": round(t_fit, 1), "t_sec": round(t, 1),
                       "power_start": p0, "power_end": power_str()})
    done(f"{MODEL_NAME[tag]} {s} {fold} 시드 {seed}{lab} 저장: 학습+예측 {fmt(t)} (학습 {fmt(t_fit)}), 학습 {int(tr_mask.sum()):,}행, "
         f"가중치·모델 설정 확인 통과 | {ntab_text(tab)}")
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
                or m.get("weights_ok") is not True or m.get("rep") is not False):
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
    if {k: saved.get(k) for k in want} != want or saved.get("seeds") != SETS[s] or saved.get("d_end") != D_END_WANT[f]:
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")
    if f in COEF and saved.get("coef_sha") != COEF[f][3]:
        sys.exit(f"[중단] 세트 파일의 계수 해시가 지금 계산한 값과 다름: {p}")
    if tag == STR_TAG:
        with open(meta_path(Q8.teacher_path(s, f)), encoding="utf-8") as fh:
            tm = json.load(fh)
        if saved.get("teacher_y_sha") != tm.get("y_teacher_sha") or saved.get("teacher_seed") != Q8.teacher_seed(s):
            sys.exit(f"[중단] 학생r 세트 파일의 교사 OOF가 저장본과 다름: {p}")
    return saved


def train_cell(tag: str, cfg, F, gen_raw, smp, s: str, f: str, resume: bool, now: dict) -> None:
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
            train_seed(tag, cfg, F, gen_raw, smp, s, f, sd, q, now)
        if (s, f) == DET_CELL and sd == DET_SEED:     # 결정성 확인: 같은 시드를 한 번 더 학습
            r = seed_path(tag, s, f, sd, rep=True)
            if os.path.exists(r):
                if not resume:
                    sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {r}")
                print(f"  {MODEL_NAME[tag]} {s} {f} 시드 {sd} 결정성 확인 2회차: 저장본 사용", flush=True)
            else:
                train_seed(tag, cfg, F, gen_raw, smp, s, f, sd, r, now, rep=True)
            check_det(tag, s, f, sd)
    assemble(tag, s, f, paths, now)


def train_student_cell(cfg, F, gen_raw, sites, smp, s: str, f: str, resume: bool) -> None:
    """학생r 한 칸: 저장된 교사 OOF(교사는 다시 학습하지 않음)로 정답을 바꾸고 → 시드 3개 → 세트 파일 → 정답을 되돌린다."""
    common = {"d_end": COEF[f][2], "coef_sha": COEF[f][3]}
    if os.path.exists(pred_path(STR_TAG, s, f)) and resume:
        set_meta_ok(STR_TAG, s, f)
        print(f"  학생r {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    if not os.path.exists(Q8.teacher_path(s, f)):
        sys.exit(f"[중단] 저장된 교사 OOF 없음 → 교사를 다시 학습하지 않고 멈춤: {Q8.teacher_path(s, f)}")
    check_y(F, False)
    m, yT, tmeta = Q8.run_teacher(cfg, F, sites, smp, s, f, resume=True)
    now = now_meta(STR_TAG, {"teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": tmeta["seed"], **common})
    y0 = Q8.set_student_y(F, m, yT)
    try:
        _, start, _ = fold_of(f)
        tr = ((F[17].ts < start) & ~F[17].exclude).to_numpy()
        if not np.array_equal(F[17].y.to_numpy(dtype="float32")[tr], yT[(~F[17].exclude.to_numpy())[m]]):
            sys.exit("[중단] 학생r 학습 행의 y가 교사 OOF와 다름")
        done(f"학생r 정답 교체: {s} {f} 학습 {int(tr.sum()):,}행의 y ← 저장된 교사 OOF ŷ_T (교사 시드 {tmeta['seed']}, 다시 학습하지 않음)")
        train_cell(STR_TAG, cfg, F, gen_raw, smp, s, f, resume, now)
    finally:
        F[17]["y"] = y0
    check_y(F, False)


# ---------------------------------------------------------------- 판정 보고
def bundle_w_p17(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) Sr·Cr 묶음 합 → (2) 50:50 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, Sr, Cr)."""
    gs = bundles(st, f, mirror, cap, tag=STR_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CBR_TAG)
    Q5.same_rows(gs, gc_)
    S, C = gs.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(S, C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C


def gate_from_log(log: pd.DataFrame, remaining: int | None = None) -> tuple[bool, str]:
    """[P17-SUB]·[SUB-1106] 생성 조건을 experiment_log로 확인한다: memo:최근 연도 가중 P17 판정의 판정 등급·가드 위반 문구 + 로그 4칸으로 다시 계산한 A(P17 − P13).
    반환 (충족 여부, 설명). 기록이 없으면 충족 아님. remaining은 selftest에서만 넘긴다(기본은 submission_log로 센다)."""
    memo = log.loc[log.experiment == MEMO, "change"]
    if memo.empty:
        return False, f"{MEMO} 행 없음"
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    names = [(f"cv3p17:P17:{s}:{f}", f"cv3p13:P13:{s}:{f}") for s in RUN_SETS for f in JUDGE]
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
    return sub_gate(raw, bad, a_m, rem), (f"판정 {raw}, 가드 위반 {g.group(1)}, A {a_m:+.3f}M (로그 4칸, P17 − P13), 남은 제출 {rem}회 → 기준 "
                                          + ("새 후보에 쓰지 않음" if thr is None else f"A ≤ {thr}M"))


def report2(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    W, D, RES, BD, SOLO, CORR, SPREAD = ({} for _ in range(7))
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            set_meta_ok(STR_TAG, s, f)
            set_meta_ok(CBR_TAG, s, f)
            N13.set_meta_ok(STM_TAG, s, f)
            N13.set_meta_ok(CBM_TAG, s, f)
            gp, fp, rp, dp, Sm, Cm = N13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
            gr, fc, rc, dc, Sr, Cr = bundle_w_p17(s, f, par, mirror, cap, smp, smp_df)
            Q5.same_rows(gp, gr)
            W[("base", s, f)], W[("cand", s, f)] = rp["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = dp, dc
            RES[(s, f)] = rc
            wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
            a_ = gp.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a_) - np.abs(fp - a_))
            h = gp.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rp["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            s_, tb, _ = par[f]
            t = years(gp.ts)
            base = gp[["group", "ts", "actual"]]
            fSr, fCr, fSm, fCm = (dg_apply(v, s_, t, tb) for v in (Sr, Cr, Sm, Cm))
            wSr, wCr, wSm, wCm = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fSr, fCr, fSm, fCm))
            SOLO[(s, f)] = {"학생r": wSr, "CatBoostr": wCr, "학생m": wSm, "CatBoostm": wCm}
            CORR[(s, f)] = {"학생r·CatBoostr": rho_mid(fSr, fCr, a_, gp.ts), "학생m·CatBoostm(P13)": rho_mid(fSm, fCm, a_, gp.ts),
                            "학생r·학생m": rho_mid(fSr, fSm, a_, gp.ts), "CatBoostr·CatBoostm": rho_mid(fCr, fCm, a_, gp.ts)}
            SPREAD[(s, f)] = 0.5 * (wSr + wCr) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P13+DG W (원)": f"{rp['W']:,.0f}", "P17+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rp['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rp['W']) / rp['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3p13:P13:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P13+DG")
    out(f"===== [P17] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: 0.5 × 학생r {STR_TAG}({LGB_ROUNDS}라운드) + 0.5 × CatBoostr {CBR_TAG}({CB_ITERS}회), 둘 다 가중치 × {RATE}^n, 그 뒤 DG "
        "| 기준 P13+DG W = 로그 cv3p13 (1원 이내)")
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
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P17-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P17-SUB]·[SUB-1106] (A는 로컬 기준 P13+DG) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
        f"기각 아님 {raw != '기각'}, A {st['A']:+.3f}M → " + ("생성 조건 충족 → 사용자 사전 승인으로 제출 파일 생성·[P17-SUB] 점검 (제출은 안 함)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
    ref, ndays = {}, 0
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    out(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    out(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M_:+.3f}"
        brows.append(row)
    out("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    orows = [{"세트": s, "fold": f, "학생r − 학생m (M)": f"{(SOLO[(s, f)]['학생r'] - SOLO[(s, f)]['학생m']) / M_:+.3f}",
              "CatBoostr − CatBoostm (M)": f"{(SOLO[(s, f)]['CatBoostr'] - SOLO[(s, f)]['CatBoostm']) / M_:+.3f}",
              **{f"한낮 상관 {k}": f"{v:.4f}" for k, v in CORR[(s, f)].items()}, "분산 효과 (M)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    out("\n=== (참고) 단독 + DG의 P13 쪽 단독 대비 ΔW, 한낮 오차 상관, 분산 효과 (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    solo_m = {k: float(np.mean([SOLO[c][k + "r"] - SOLO[c][k + "m"] for c in SOLO])) / M_ for k in ("학생", "CatBoost")}
    out("단독+DG ΔW 4칸 평균: 학생r − 학생m " + f"{solo_m['학생']:+.3f}M, CatBoostr − CatBoostm {solo_m['CatBoost']:+.3f}M")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    out(f"분산 효과 0.5 × (W_Sr + W_Cr) − W_P17 평균 {spread_v:+.3f}M (P13 +3.127M)")
    w_txt = ""
    if os.path.exists(W_CSV):
        wt_ = pd.read_csv(W_CSV, encoding="utf-8-sig")
        first = wt_[(wt_.model == "학생r") & (wt_.set == "S1") & (wt_.rep.astype(str).str.lower() == "false")]
        first = first[first.seed == first.groupby("fold").seed.transform("first")]
        out("\n=== (참고) 연도 계수 표 (학생r S1 첫 시드, 학습 행) ===\n"
            + first[["fold", "d_end", "n", "rows", "coef", "ratio", "w_share", "wr_share"]].to_string(index=False))
        w_txt = "; ".join(f"{f} D_end {g.d_end.iloc[0]} " + ", ".join(f"n{int(r.n)} {int(r.rows):,}행 몫 {r.w_share:.3f}→{r.wr_share:.3f}" for r in g.itertuples())
                          for f, g in first.groupby("fold", sort=True))
        worst = float((wt_.ratio / (RATE ** wt_.n) - 1).abs().max())
        out(f"n별 Σ w_r ÷ Σ w와 0.8^n의 최대 상대 오차(전체 {wt_.groupby(['model', 'set', 'fold', 'seed', 'rep']).ngroups}회): {worst:.1e}")
    tm_txt, det_txt = "", ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간 ===\n" + tm.to_string(index=False))
        main_ = tm[~tm.rep.astype(str).str.lower().eq("true")]
        tm_txt = "학습+예측 합(결정성 2회차 제외) " + ", ".join(f"{k} {fmt(v)}" for k, v in main_.groupby("model", sort=False).t_sec.sum().items())
        out(tm_txt + f", 전체 합 {fmt(tm.t_sec.sum())}")
    if os.path.exists(DET_CSV):
        dt = pd.read_csv(DET_CSV, encoding="utf-8-sig")
        out("\n=== (참고) 결정성 확인 ===\n" + dt[["model", "set", "fold", "seed", "value_same", "file_same"]].to_string(index=False))
        det_txt = "결정성 확인(fold2·S1 시드 2024 2회) " + ", ".join(f"{r.model} 값·파일 {'같음' if bool(r.value_same) and bool(r.file_same) else '다름'}" for r in dt.itertuples())
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p17:P17:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p17 또는 memo:최근 연도 가중 P17 판정 행이 이미 있음 → 추가 안 함")
    text0 = (f"[P17] 0.5 × 학생r + 0.5 × CatBoostr, 결합 뒤 DG. P13에서 학습 가중치에 연도 계수 {RATE}^n(n = floor((D_end − 대상일) ÷ {YEAR_DAYS}일), "
             "D_end = 학습 행 마지막 대상일)만 곱함(학생·CatBoost 둘 다, G2 163열, 학생 정답 = 저장된 교사 OOF, 세트 시드 3개 중앙값)")
    log_experiment([(f"cv3p17:P17:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"])
                    for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p17.py: 기준 P13+DG(cv3_p13 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, 단독+DG 4칸 평균 학생r − 학생m {solo_m['학생']:+.3f}M·CatBoostr − CatBoostm {solo_m['CatBoost']:+.3f}M, "
            "한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + f", 분산 효과 평균 {spread_v:+.3f}M"
            + (f", 연도 계수 {w_txt}" if w_txt else "") + (f", {tm_txt}" if tm_txt else "") + (f", {det_txt}" if det_txt else "")
            + ", 가중치·모델 설정 확인 26회 통과. "
            f"[P17-SUB]·[SUB-1106](A는 로컬 기준 P13+DG) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}"
            + (" → 사용자 사전 승인으로 제출 파일 생성·점검(제출은 안 함)" if sg else ", 제출 파일 없음")
            + f". P16 결과·E4 때 최근 가중치(cv3rec)를 본 뒤의 설계. 규칙 CLAUDE.md [P17] 2026-11-09 00:21 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p17 행 {len(names)}개와 {MEMO} 추가", flush=True)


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
    if a.report_only:
        report2(par, mirror, cap, smp, smp_df, log, a.log)
        return
    if not a.no_other_training:
        sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
    F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
    stop = start_watchdog(check=power_ok, note=False)
    for s, f in CELLS:
        train_student_cell(cfg, F, gen_raw, sites, smp, s, f, a.resume)
        check_y(F, False)
        train_cell(CBR_TAG, cfg, F, gen_raw, smp, s, f, a.resume, now_meta(CBR_TAG, {"d_end": COEF[f][2], "coef_sha": COEF[f][3]}))
    stop.set()
    del F
    gc.collect()
    done("4칸 학습 (학생r 12회, CatBoostr 12회, 결정성 확인 2회)")
    report2(par, mirror, cap, smp, smp_df, log, False)
    done("판정 v2 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="사전 확인 → 4칸 학습 → 판정 v2 보고 (기록 없음)")
    ap.add_argument("--report-only", action="store_true", help="저장본으로 판정 v2 보고")
    ap.add_argument("--log", action="store_true", help="--report-only와 함께: experiment_log 기록")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="규칙 문구·고정값·버전만 확인 (학습 없음)")
    a = ap.parse_args()
    if sum([a.run, a.report_only, a.check_only]) != 1:
        ap.error("--run, --report-only, --check-only 중 하나만")
    if a.log and not a.report_only:
        ap.error("--log는 --report-only와 함께만")
    if a.check_only:
        run(a)
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    print(f"\n===== cv3_p17 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
    status("시작 (" + ("학습" if a.run else "보고") + (", 이어서" if a.resume else "") + (", 기록" if a.log else "") + ")")
    try:
        run(a)
    except SystemExit as e:
        if e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        status(f"오류: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise
    status("끝")


if __name__ == "__main__":
    main()
