"""[P9] G2 손실을 발전소 오차·묶음 오차 혼합 목적함수로 바꾼 G2j + CatBoost(P3 저장 예측) 50:50 결합, 그 뒤 DG. 비교 기준은 P8+DG.
규칙: CLAUDE.md [P9-SCREEN]·[P9]·[P9-SUB]·[P9-LB] (2026-11-07 00:20 실행 전 고정, 커밋 9f51d73). 설계·계산 순서: 그 커밋의 docs/PLAN_p9_20261107.md.

    python src/cv3_p9.py --synthetic                         # 가중치 합성 시험 ⓪ (자료 없음, 구현 첫 단계)
    python src/cv3_p9.py --run --no-other-training           # 사전 확인 → 1단계 6회 → 선별 보고 → 통과 + 사전 승인 표시면 2단계 9회 → 판정 v2 보고 (기록 없음)
    python src/cv3_p9.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p9.py --screen-report [--log]             # 저장본으로 선별 보고 (--log: 1단계에서 닫을 때 experiment_log memo)
    python src/cv3_p9.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p9:P9:<세트>:<fold>, memo:혼합 손실 P9 판정)
    python src/cv3_p9.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)

G2j: G2와 같은 163열·가중치·cs 목표·학습 행·mirror·시드 세트·LightGBM 설정(pipeline.LGB_PARAMS, 600그루)이고 손실만 사용자 정의 목적함수다.
  grad_i = w_i × [(1 − α) × sign(e_i) + α × sign(E_g(i))], hess_i = w_i. w_i = G2 가중치(train SMP × k × 설비용량 × d_i),
  e_i = cap_i × d_i × (r̂_i − r_i), E_g = 같은 (mirror 묶음, ts) 칸 학습 행의 e 합. 가중치는 grad·hess에 직접 곱하고 Dataset에는 넣지 않는다.
  시작값 c = 학습 행 r의 가중 중앙값(init_score, 예측 때 더함). 내장 L1의 잎 보정은 없다(1단계 α = 0 대조군으로 구현 손실을 잰다).
  pipeline.py는 고치지 않는다. cv3_p3.train_predict_cb처럼 pipeline.train_predict 안 fit만 hook으로 바꾸고, (묶음, ts) 색인은 X.index(= 학습 프레임 행 위치)로 만든다.
피처 생성 시각·원천 종류: G2와 같다(입력 163열, 예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  목적함수는 학습 구간 실적·mirror 묶음 이름·ts·설비용량·ghi_cs만 본다. 예측 때 묶음 정보를 쓰지 않는다. 평가 구간 실적·SMP는 읽지 않는다.
α·비율·시드·문턱을 바꾸는 명령줄 인자는 없다. 제출 파일은 만들지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2j0_S1_fold3*.parquet·.json(1단계 대조군), cv3_seedpred_E4csF1G2j5_<세트>_<fold>*.parquet·.json,
  outputs/p9_fold_times.csv, p9_synthetic.txt, p9_screen.txt, p9_report.txt, p9_status.txt, p9_run.log, p9_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, json, os, re, subprocess, sys, time, traceback
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, load_saved, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_p2 import dg_apply
import cv3_p3 as C3
from cv3_p3 import FEATS_SHA, N_G2, feats_sha, meta_path, rho_mid
import cv3_p5 as Q5
from cv3_p6 import sub_threshold, sub_gate, remaining_submissions
import cv3_p8 as Q8
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
G2_TAG = "E4csF1G2"                   # cv3g2 저장 예측
CB_TAG = C3.TAG                       # cv3p3 CatBoost 저장 예측 "E4csF1G2cb" (새 학습 없음)
ST_TAG = Q8.TAG                       # cv3_p8 학생 저장 예측 "E4csF1G2ds" (기준 P8+DG의 G2 자리)
ALPHA = 0.5                           # [P9-SCREEN] 고정
TAGS = {0.0: "E4csF1G2j0", ALPHA: "E4csF1G2j5"}      # α → 저장 태그 (α = 0은 1단계 대조군)
RULE_KEY = "[P9-SCREEN] 혼합 손실 G2j 1단계 선별 (2026-11-07 00:20 실행 전 고정"
RULE_KEY2 = "[P9] 혼합 손실 결합 판정 (2026-11-07 00:20 실행 전 고정"
RULE_COMMIT = "9f51d73"
OBJ_TEXT = "grad_i = w_i × [(1 − α) × sign(e_i) + α × sign(E_g(i))], hess_i = w_i, α = 0.5 고정"
SCREEN_TEXT = "50:50 결합+DG의 P8+DG 대비 ΔW < −0.3M일 때만 2단계로 간다"
STAGE2_TEXT = "(→ 2026-11-07 사용자 사전 승인: 1단계가 문턱을 통과하면 승인 없이 2단계를 이어서 실행하고 판정까지 기록한다"
SCREEN_THR = -300_000.0               # 원. 미만(<)이면 통과, −300,000원 정확히는 불통과
SCREEN_SET, SCREEN_FOLD = "S1", "fold3"
STAGE2_CELLS = [("S2", "fold3"), ("S1", "fold2"), ("S2", "fold2")]
P8_MEAN_M = 129.459
P3_MEAN_M = 129.914
G2_CHECK_SEED = 2024
MEMO = "memo:혼합 손실 P9 판정"
MEMO_SCREEN = "memo:혼합 손실 P9 선별 판정"

TIMES = f"{OUTD}/p9_fold_times.csv"
SYN_OUT = f"{OUTD}/p9_synthetic.txt"
SCREEN_OUT = f"{OUTD}/p9_screen.txt"
REPORT_OUT = f"{OUTD}/p9_report.txt"
STATUS = f"{OUTD}/p9_status.txt"
AV_REPORT = f"{OUTD}/p9_availability_report.csv"
RUNLOG = f"{OUTD}/p9_run.log"
LAST = ["시작 전"]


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


def seed_path(tag: str, s: str, fold: str, seed: int) -> str:
    return f"{P.PROC}/cv3_seedpred_{tag}_{s}_{fold}_seed{seed}.parquet"


# ---------------------------------------------------------------- 목적함수 (판정에 쓰는 학습 신호는 이 함수들로만 만든다)
def screen_pass(dw: float) -> bool:
    """[P9-SCREEN] ΔW(원, P8+DG 대비) < −300,000원이면 통과. −300,000원 정확히는 불통과."""
    return bool(dw < SCREEN_THR)


def weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    """가중 중앙값: v 오름차순으로 누적 가중치가 전체의 0.5 이상이 되는 첫 값 (보간 없음)."""
    v, w = np.asarray(v, dtype="float64"), np.asarray(w, dtype="float64")
    o = np.argsort(v, kind="mergesort")
    cw = np.cumsum(w[o])
    return float(v[o][int(np.searchsorted(cw, 0.5 * cw[-1], side="left"))])


def make_fobj(k: np.ndarray, K: int, capd: np.ndarray, r: np.ndarray, w: np.ndarray, alpha: float, log: dict | None = None):
    """사용자 정의 목적함수 (preds, train_data) → (grad, hess). 같은 함수로 α = 0(대조군)과 α = 0.5를 만든다.
    e = capd × (preds − r), E = 칸별 e 합(bincount), grad = w × ((1 − α) × sign(e) + α × sign(E[k])), hess = w.
    log가 있으면 마지막 호출의 학습 손실(발전소 W·묶음 W, 학습 점수 기준)을 남긴다."""
    k, capd, r, w = np.asarray(k), np.asarray(capd, dtype="float64"), np.asarray(r, dtype="float64"), np.asarray(w, dtype="float64")
    smpk = w / capd                                   # = SMP × k (같은 칸이면 같은 ts라 같은 값)

    def fobj(preds, _ds):
        e = capd * (np.asarray(preds, dtype="float64") - r)
        E = np.bincount(k, weights=e, minlength=K)
        g = w * ((1.0 - alpha) * np.sign(e) + alpha * np.sign(E[k]))
        if log is not None:
            log["n_calls"] = log.get("n_calls", 0) + 1
            log["site_W"] = float(PENALTY_RATE * np.sum(smpk * np.abs(e)))
            log["bundle_W"] = float(PENALTY_RATE * np.sum(np.bincount(k, weights=smpk, minlength=K) / np.maximum(np.bincount(k, minlength=K), 1) * np.abs(E)))
        return g, w
    return fobj


class Mixed:
    """사용자 정의 목적함수 부스터 + 시작값 c. predict(X) = booster.predict(X) + c (Booster.predict는 Dataset의 init_score를 더하지 않는다)."""
    def __init__(self, booster, c: float):
        self.booster, self.c = booster, c

    def predict(self, X):
        return self.booster.predict(X) + self.c


def fit_mix(X, y, w, seed: int, alpha: float, k: np.ndarray, K: int, capd: np.ndarray, n_rounds: int = P.N_ROUNDS,
            params_extra: dict | None = None, log: dict | None = None) -> Mixed:
    """G2와 같은 LGB_PARAMS·그루 수·시드로, 목적함수만 바꿔 학습한다. 가중치는 목적함수 안에서 곱하고 Dataset에는 넣지 않는다.
    params_extra는 selftest·합성 시험 전용(실제 경로에서는 넘기지 않는다)."""
    y, w = np.asarray(y, dtype="float64"), np.asarray(w, dtype="float64")
    c = weighted_median(y, w)
    ds = lgb.Dataset(X, label=y, init_score=np.full(len(y), c), free_raw_data=True)
    fobj = make_fobj(k, K, capd, y, w, alpha, log)
    b = lgb.train({**P.LGB_PARAMS, "seed": seed, **(params_extra or {}), "objective": fobj}, ds, num_boost_round=n_rounds)
    if log is not None:
        log["c"] = c
    return Mixed(b, c)


def bundle_keys(idx: np.ndarray, tr_mask: np.ndarray, site: np.ndarray, ts_int: np.ndarray, mirror: pd.Series) -> tuple[np.ndarray, int]:
    """학습 행(X.index = 학습 프레임 행 위치)의 (mirror 묶음, ts) 칸 번호 0..K−1. X.index가 학습 행 위치와 다르면 멈춘다."""
    if not np.array_equal(np.asarray(idx), np.flatnonzero(tr_mask)):
        raise AssertionError("[P9] X.index ≠ 학습 행 위치 (행 순서가 바뀜)")
    g = pd.Series(site[idx]).map(mirror)
    if g.isna().any() or set(g.unique()) - {"G1", "G2"}:
        raise AssertionError("[P9] mirror 묶음 이름이 G1·G2가 아닌 행이 있음")
    comb = ts_int[idx] * 2 + (g.to_numpy() == "G2").astype("int64")
    u, codes = np.unique(comb, return_inverse=True)
    return codes.astype("int64"), int(len(u))


def objective_check(k, K, capd, r, w, ts_key: np.ndarray, grp: np.ndarray) -> str:
    """학습 직전 확인: α = 0이면 grad = w × sign(e)·hess = w (비트 단위), 칸 하나에 묶음 하나·ts 하나, bincount 합 = groupby 합."""
    c = weighted_median(r, w)
    preds = np.full(len(r), c)
    g0, h0 = make_fobj(k, K, capd, r, w, 0.0)(preds, None)
    if not (np.array_equal(g0, w * np.sign(capd * (preds - r))) and np.array_equal(h0, w)):
        raise AssertionError("[P9] α = 0 목적함수가 w × sign(e)·w와 다름")
    per = pd.DataFrame({"k": k, "ts": ts_key, "g": grp}).groupby("k").nunique()
    if not ((per.ts == 1) & (per.g == 1)).all() or len(per) != K:
        raise AssertionError("[P9] 칸 번호 하나에 묶음·ts가 하나가 아님")
    e = capd * (preds - r)
    s1 = np.bincount(k, weights=e, minlength=K)
    s2 = pd.Series(e).groupby(k).sum().reindex(range(K)).to_numpy()
    if not np.allclose(s1, s2, rtol=0, atol=1e-6 * max(1.0, float(np.abs(s2).max()))):
        raise AssertionError("[P9] bincount 합 ≠ groupby 합")
    return f"α = 0 grad·hess 비트 단위 같음, 칸 {K:,}개 일대일, bincount = groupby"


def train_predict_mix(cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, alpha: float, mirror: pd.Series,
                      log: dict | None = None, params_extra: dict | None = None) -> tuple:
    """pipeline.train_predict를 그대로 부르고 그 안의 fit만 fit_mix로 바꾼다(학습 뒤 원래 fit으로 되돌린다, 예외가 나도).
    반환 (예측, 모델, 피처, {"fit": 초, "predict": 초, "check": 문구})."""
    timer = {"fit": 0.0, "predict": 0.0, "check": ""}
    site = TR[17].site_id.to_numpy()
    ts_int = TR[17].ts.dt.tz_localize(None).to_numpy().astype("datetime64[us]").view("int64")

    class Timed:
        def __init__(self, m):
            self.m = m

        def predict(self, X):
            t0 = time.time()
            p = self.m.predict(X)
            timer["predict"] += time.time() - t0
            return p

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=P.N_ROUNDS):
        if objective != "l1" or (params or {}).get("seed") != seed or w is None:
            raise ValueError(f"[P9] G2 경로가 아님: objective {objective}, params {params}")
        idx = X.index.to_numpy()
        k, K = bundle_keys(idx, tr_mask, site, ts_int, mirror)
        capd = X["cap"].to_numpy(dtype="float64") * P.cs_denom(X)
        timer["check"] = objective_check(k, K, capd, y, w, ts_int[idx], pd.Series(site[idx]).map(mirror).to_numpy())
        t0 = time.time()
        m = fit_mix(X, y, w, seed, alpha, k, K, capd, n_rounds, params_extra, log)
        timer["fit"] += time.time() - t0
        return Timed(m)

    orig = P.fit
    P.fit = hook
    try:
        p, models, feats = P.train_predict({**cfg, "params": {"seed": seed}}, TR, PR, tr_mask, smp, return_models=True)
    finally:
        P.fit = orig
    if len(models) != 1:
        raise ValueError(f"mode both가 아니라 모델이 {len(models)}개")
    return p, models[0].m, feats, timer


# ---------------------------------------------------------------- 합성 시험 ⓪ (구현 첫 단계, 자료 없음)
def synthetic_check() -> list[str]:
    """가중치 반영 확인. 실패하면 AssertionError. 반환 결과 문구."""
    rng = np.random.default_rng(11)
    n = 2000
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"]).astype("float32")
    r = rng.uniform(0.0, 3.0, n)
    capd = rng.uniform(10.0, 100.0, n)
    w = rng.uniform(1.0, 5.0, n)
    k, K = np.arange(n), n                            # α = 0이라 칸은 쓰지 않는다
    preds = np.full(n, 1.0)
    out = []
    # (가) 목적함수 출력: 가중치 2배 행의 grad·hess가 정확히 2배, 나머지는 그대로
    dbl = rng.uniform(size=n) < 0.3
    w2 = np.where(dbl, 2.0 * w, w)
    g1, h1 = make_fobj(k, K, capd, r, w, 0.0)(preds, None)
    g2, h2 = make_fobj(k, K, capd, r, w2, 0.0)(preds, None)
    assert np.array_equal(g2[dbl], 2.0 * g1[dbl]) and np.array_equal(h2[dbl], 2.0 * h1[dbl]), "가중치 2배 행의 grad·hess가 2배가 아님"
    assert np.array_equal(g2[~dbl], g1[~dbl]) and np.array_equal(h2[~dbl], h1[~dbl]), "나머지 행이 바뀜"
    assert np.array_equal(g1, w * np.sign(capd * (preds - r))) and np.array_equal(h1, w), "α = 0 grad ≠ w × sign(e)"
    out.append(f"(가) 목적함수: 가중치 2배 행 {int(dbl.sum())}개의 grad·hess 정확히 2배, 나머지 {int((~dbl).sum())}개 그대로, α = 0 grad = w × sign(e)")
    # (나) 엔진 반영: 첫 그루 잎 값 = Σ w·sign(r − c) ÷ Σ w × 학습률 (bagging·feature_fraction 끄고 1그루)
    ex = {"bagging_fraction": 1.0, "bagging_freq": 0, "feature_fraction": 1.0, "min_data_in_leaf": 100}
    lr = P.LGB_PARAMS["learning_rate"]

    def leaf_check(wv):
        lg_ = {}
        m = fit_mix(X, r, wv, 7, 0.0, k, K, capd, n_rounds=1, params_extra=ex, log=lg_)
        leaf = m.booster.predict(X, pred_leaf=True).ravel()
        got = m.booster.predict(X)
        s = np.sign(r - m.c)
        want = np.zeros(n)
        for L in np.unique(leaf):
            mm = leaf == L
            want[mm] = lr * np.sum(wv[mm] * s[mm]) / np.sum(wv[mm])
        return m, got, want, leaf
    m1, got1, want1, leaf1 = leaf_check(w)
    assert len(np.unique(leaf1)) >= 2, "합성 시험 나무에 분할이 없음"
    assert np.allclose(got1, want1, rtol=1e-5, atol=1e-7), f"잎 값이 Σ w·sign ÷ Σ w × 학습률과 다름 (최대 차이 {np.abs(got1 - want1).max():.2e})"
    m0, got0, want0, _ = leaf_check(np.ones(n))
    assert not np.allclose(got0, got1, rtol=1e-6, atol=1e-9), "가중치를 곱한 학습과 곱하지 않은 학습의 잎 값이 같음"
    out.append(f"(나) 엔진: 첫 그루 잎 {len(np.unique(leaf1))}개의 값 = Σ w·sign ÷ Σ w × {lr} (최대 차이 {np.abs(got1 - want1).max():.1e}), 가중치를 빼면 잎 값이 달라짐")
    # (다) 비율 불변: 모든 행 가중치 2배면 잎 값이 같다
    m2, got2, _, _ = leaf_check(2.0 * w)
    assert np.allclose(got2, got1, rtol=1e-6, atol=1e-9), "모든 가중치 2배인데 잎 값이 달라짐"
    out.append(f"(다) 모든 행 가중치 2배: 잎 값 같음 (최대 차이 {np.abs(got2 - got1).max():.1e})")
    # (라) 시작값: 첫 호출의 preds = c, predict + c = 시작값 + 잎 값
    seen = {}

    def spy_obj(preds_, _ds):
        seen.setdefault("first", np.array(preds_, copy=True))
        return make_fobj(k, K, capd, r, w, 0.0)(preds_, _ds)
    c = weighted_median(r, w)
    b = lgb.train({**P.LGB_PARAMS, "seed": 7, **ex, "objective": spy_obj}, lgb.Dataset(X, label=r, init_score=np.full(n, c)), num_boost_round=1)
    assert np.allclose(seen["first"], c, rtol=0, atol=1e-12), "첫 호출 preds에 init_score가 없음"
    assert np.allclose(Mixed(b, c).predict(X), c + b.predict(X)) and not np.allclose(b.predict(X), c + b.predict(X)), "예측에 시작값을 더하지 않음"
    out.append(f"(라) 시작값: 첫 호출 preds = 가중 중앙값 c {c:.4f}, Booster.predict는 c를 더하지 않아 래퍼가 더함")
    return out


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in (RULE_KEY, RULE_KEY2, OBJ_TEXT, SCREEN_TEXT):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(C3.g2_cfg_plan())
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]
            or C3.BLEND_WEIGHT != 0.5 or ALPHA != 0.5 or set(TAGS) != {0.0, 0.5}):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 비율 {C3.BLEND_WEIGHT}, α {ALPHA}, 시드 {SETS}")
    done(f"규칙 확인: 피처 {len(f)}개(G2 해시), α {ALPHA}(대조군 0), 비율 50:50, 시드 S1 {SETS['S1']}·S2 {SETS['S2']}, 문턱 ΔW < {SCREEN_THR / M_:+.1f}M(P8+DG 대비)")
    done(f"버전: {Q5.check_versions()}")
    m = Q5.make_fit("p3", iterations=2)(pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=list("abc")).astype("float32"),
                                        np.random.default_rng(1).normal(size=200), None, 1)
    bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("p3"), "iterations": 2, "random_seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] P3 CatBoost 설정이 규칙과 다름: {bad}")
    done("P3 CatBoost 설정 확인 (기본값 포함, 저장 예측을 만든 설정)")


def check_p8_base(par, mirror, cap, smp, smp_df, log) -> None:
    """기준 P8+DG: cv3_p8 저장 예측 4칸이 있고(설정 같음) 로그 cv3p8와 1원 이내, 4칸 평균 129.459M. 참고로 P3+DG도 로그와 대조한다. 어긋나면 멈춘다."""
    miss = [p for s in RUN_SETS for f in JUDGE for p in (pred_path(ST_TAG, s, f), Q8.teacher_path(s, f), pred_path(CB_TAG, s, f), pred_path(G2_TAG, s, f))
            if not os.path.exists(p)]
    if miss:
        sys.exit(f"[사전 확인 실패] 기준 P8+DG 저장 예측 없음 → 멈추고 보고: {miss}")
    for s in RUN_SETS:
        for f in JUDGE:
            Q8.set_meta_ok(s, f)
    Wp = {(s, f): Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)[2]["W"] for s in RUN_SETS for f in JUDGE}
    check_log(Wp, {(s, f): f"cv3p8:P8:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P8+DG")
    mean = float(np.mean([float(log.loc[log.experiment == f"cv3p8:P8:{s}:{f}", "val_W"].iloc[-1]) for s in RUN_SETS for f in JUDGE])) / M_
    if round(mean, 3) != P8_MEAN_M:
        sys.exit(f"[사전 확인 실패] P8+DG 4칸 평균 {mean:.3f}M ≠ {P8_MEAN_M}M")
    W3 = {(s, f): C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)[2]["W"] for s in RUN_SETS for f in JUDGE}
    check_log(W3, {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "참고 P3+DG")
    done(f"기준 P8+DG W = 로그 cv3p8 4개 (1원 이내, 저장본 설정 같음), 4칸 평균 {mean:.3f}M | 참고 P3+DG = 로그 cv3p3 (4칸 평균 {Q5.p3_mean_w(log):.3f}M)")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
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
    check_p8_base(par, mirror, cap, smp, smp_df, log)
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
    import leakcheck as LC
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)
    cfg = add_g2_to_cfg(cfg, F, PR)
    if len(P.feats_for(cfg)) != N_G2 or feats_sha(P.feats_for(cfg)) != FEATS_SHA or "teacher_obs" in cfg:
        sys.exit("[사전 확인 실패] G2 피처 이름·순서가 다르거나 교사 플래그가 있음")
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="P9 사전 확인")
    done(f"누출 검사 통과: 입력 {len(P.feats_for(cfg))}개, 외부 열 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")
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
    done("평가 구간 동적 검사 통과: 실패 없음, 경고 없음")
    del PR
    gc.collect()
    t2 = time.time()
    _, s2, e2 = fold_of("fold2")
    from cv3_seedsets import run_fold
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, s2, e2, smp)
    d = Q5.compare_g2(va, load_saved(G2_TAG, "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    if P.fit.__name__ != "fit":
        sys.exit("[사전 확인 실패] pipeline.fit이 원래 함수가 아님")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t2)}), pipeline.fit 원래 함수")
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 학습
def meta_now(feats: list[str], alpha: float) -> dict:
    return {"model": "G2j (pipeline.train_predict + 사용자 정의 목적함수)", "alpha": alpha, "target": "cs", "n_feats": len(feats),
            "feats_sha": feats_sha(feats), "rule_commit": RULE_COMMIT}


def train_seed(cfg, F, gen_raw, smp, mirror, alpha: float, s: str, fold: str, seed: int, path: str) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    _, start, end = fold_of(fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    tw, p0 = time.time(), power_str()
    print(f"  학습 시작: G2j α {alpha} {s} {fold} 시드 {seed} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    lg_ = {}
    p, m, feats, timer = train_predict_mix(cfg, F, PR, tr_mask, smp, seed, alpha, mirror, log=lg_)
    day = PR[17][["site_id", "ts"]].copy()
    day[f"kwh_{seed}"] = p
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True).merge(day, on=["site_id", "ts"], how="left")
    va[f"kwh_{seed}"] = va[f"kwh_{seed}"].fillna(0.0)
    va = va[["site_id", "ts", "energy", f"kwh_{seed}"]]
    va.to_parquet(path, index=False)
    t = time.time() - tw
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump({**meta_now(feats, alpha), "seed": seed, "init_c": m.c, "n_iter_calls": lg_.get("n_calls"), "train_site_W_last": lg_.get("site_W"),
                   "train_bundle_W_last": lg_.get("bundle_W"), "check": timer["check"], "fit_sec": round(timer["fit"], 1),
                   "predict_sec": round(timer["predict"], 1), "t_sec": round(t, 1)}, fh, ensure_ascii=False, indent=1)
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "alpha": alpha, "set": s, "fold": fold, "seed": seed,
                       "train_rows": int(tr_mask.sum()), "fit_sec": round(timer["fit"], 1), "predict_sec": round(timer["predict"], 1), "t_sec": round(t, 1),
                       "power_start": p0, "power_end": power_str()})
    done(f"G2j α {alpha} {s} {fold} 시드 {seed} 저장: 학습+예측 {fmt(t)} (학습 {fmt(timer['fit'])}), 시작값 c {m.c:.4f}, 학습 {int(tr_mask.sum()):,}행 | {timer['check']}")
    del va, PR
    gc.collect()


def assemble(tag: str, alpha: float, s: str, f: str, paths: dict, feats: list[str]) -> None:
    keys = ["site_id", "ts", "energy"]
    now = meta_now(feats, alpha)
    out = None
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            m = json.load(fh)
        if list(x.columns) != keys + [f"kwh_{sd}"] or {k: m.get(k) for k in now} != now:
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
    done(f"G2j α {alpha} {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(tag: str, alpha: float, s: str, f: str) -> None:
    p = pred_path(tag, s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    if (saved.get("alpha") != alpha or saved.get("n_feats") != N_G2 or saved.get("feats_sha") != FEATS_SHA or saved.get("seeds") != SETS[s]
            or saved.get("rule_commit") != RULE_COMMIT):
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")


def train_cell(cfg, F, gen_raw, smp, mirror, alpha: float, s: str, f: str, resume: bool) -> None:
    tag = TAGS[alpha]
    if os.path.exists(pred_path(tag, s, f)):
        if not resume:
            sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(tag, s, f)}")
        set_meta_ok(tag, alpha, s, f)
        print(f"  G2j α {alpha} {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    paths = {}
    for sd in SETS[s]:
        q = seed_path(tag, s, f, sd)
        paths[sd] = q
        if os.path.exists(q):
            if not resume:
                sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
            print(f"  G2j α {alpha} {s} {f} 시드 {sd}: 저장본 사용", flush=True)
            continue
        train_seed(cfg, F, gen_raw, smp, mirror, alpha, s, f, sd, q)
    assemble(tag, alpha, s, f, paths, P.feats_for(cfg))


# ---------------------------------------------------------------- 보고
def bundle_w_p9(st: str, f: str, tag: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) G2j·C 묶음 합 → (2) 50:50 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, G2j 묶음 합, C 묶음 합)."""
    gj = bundles(st, f, mirror, cap, tag=tag)
    gc_ = bundles(st, f, mirror, cap, tag=CB_TAG)
    Q5.same_rows(gj, gc_)
    G, C = gj.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(G, C), s_, years(gj.ts), tb)
    return gj, fc, settle(gj[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gj, fc, smp), G, C


def seed_meta_mean(tag: str, s: str, f: str, key: str) -> float | None:
    v = []
    for sd in SETS[s]:
        p = meta_path(seed_path(tag, s, f, sd))
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                x = json.load(fh).get(key)
            if x is not None:
                v.append(float(x))
    return float(np.mean(v)) if v else None


def screen_numbers(par, mirror, cap, smp, smp_df, log) -> dict:
    """1단계 수치 (S1·fold3). 선별에 쓰는 값은 'dw_p8'[α = 0.5]."""
    s, f = SCREEN_SET, SCREEN_FOLD
    for a in TAGS:
        set_meta_ok(TAGS[a], a, s, f)
    Q8.set_meta_ok(s, f)
    gp, fp, rp, dp, Sst, Cp = Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
    g3, f3, r3, _, _ = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
    check_log({(s, f): rp["W"]}, {(s, f): f"cv3p8:P8:{s}:{f}"}, log, "기준 P8+DG")
    check_log({(s, f): r3["W"]}, {(s, f): f"cv3p3:P3:{s}:{f}"}, log, "참고 P3+DG")
    s_, tb, _ = par[f]
    t = years(gp.ts)
    a_ = gp.actual.to_numpy(dtype="float64")
    base = gp[["group", "ts", "actual"]]
    g2 = bundles(s, f, mirror, cap, tag=G2_TAG)
    Q5.same_rows(gp, g2, g3)
    fG = dg_apply(g2.forecast.to_numpy(dtype="float64"), s_, t, tb)
    fC, fS = dg_apply(Cp, s_, t, tb), dg_apply(Sst, s_, t, tb)
    WG = settle(base.assign(forecast=fG), smp_df)["W"]
    check_log({(s, f): WG}, {(s, f): f"cv3g2:G2:{s}:{f}"}, log, "단독 G2+DG")
    out = {"W_P8": rp["W"], "W_P3": r3["W"], "W_G2": WG, "W_ST": settle(base.assign(forecast=fS), smp_df)["W"], "rho_G2_C": rho_mid(fG, fC, a_, gp.ts),
           "rho_ST_C": rho_mid(fS, fC, a_, gp.ts), "per": {}}
    wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
    h = gp.ts.dt.hour.to_numpy()
    fj = {}
    for a, tag in TAGS.items():
        gj, fc, rc, dc, G, C = bundle_w_p9(s, f, tag, par, mirror, cap, smp, smp_df)
        Q5.same_rows(gp, gj)
        if not np.array_equal(C, Cp):
            sys.exit("[중단] P9의 CatBoost 묶음 합이 P8과 다름")
        fj[a] = dg_apply(G, s_, t, tb)
        Wj = settle(base.assign(forecast=fj[a]), smp_df)["W"]
        dwr = wt * (np.abs(fc - a_) - np.abs(fp - a_))
        bd = {lab: float(dwr[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
        if abs(sum(bd.values()) - (rc["W"] - rp["W"])) >= 1.0:
            sys.exit("[중단] 시간대 합계 ≠ ΔW")
        out["per"][a] = {"W_blend": rc["W"], "dw_p8": rc["W"] - rp["W"], "dw_p3": rc["W"] - r3["W"], "W_alone": Wj, "x": Wj / WG,
                         "rho_C": rho_mid(fj[a], fC, a_, gp.ts), "rho_G2": rho_mid(fj[a], fG, a_, gp.ts), "bands": bd,
                         "spread": 0.5 * (Wj + settle(base.assign(forecast=fC), smp_df)["W"]) - rc["W"],
                         "c": seed_meta_mean(tag, s, f, "init_c"), "site_W": seed_meta_mean(tag, s, f, "train_site_W_last"),
                         "bundle_W": seed_meta_mean(tag, s, f, "train_bundle_W_last")}
    out["rho_j5_j0"] = rho_mid(fj[ALPHA], fj[0.0], a_, gp.ts)
    out["pass"] = screen_pass(out["per"][ALPHA]["dw_p8"])
    return out


def screen_report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> bool:
    pd.set_option("display.width", 240)
    n = screen_numbers(par, mirror, cap, smp, smp_df, log)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    p5, p0 = n["per"][ALPHA], n["per"][0.0]
    out(f"===== [P9-SCREEN] 1단계 선별 ({SCREEN_SET}·{SCREEN_FOLD}) {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"기준 P8+DG W {n['W_P8']:,.0f}원 (로그 cv3p8 1원 이내) | 참고 P3+DG {n['W_P3']:,.0f}원, G2+DG {n['W_G2']:,.0f}원, 학생+DG {n['W_ST']:,.0f}원")
    out(f"α = 0.5 결합+DG W {p5['W_blend']:,.0f}원 → P8+DG 대비 ΔW {p5['dw_p8']:+,.0f}원 ({p5['dw_p8'] / M_:+.3f}M)")
    out(f"선별 문턱 ΔW < {SCREEN_THR / M_:+.1f}M (경계 불통과) → {'통과' if n['pass'] else '미달 → P9를 닫는다 (2단계 실행 안 함)'}")
    out("\n=== (참고, 선별에 안 씀) ===")
    rows = []
    for a in (0.0, ALPHA):
        q = n["per"][a]
        rows.append({"α": a, "결합+DG W": f"{q['W_blend']:,.0f}", "ΔW vs P8 (M)": f"{q['dw_p8'] / M_:+.3f}", "ΔW vs P3 (M)": f"{q['dw_p3'] / M_:+.3f}",
                     "단독+DG W": f"{q['W_alone']:,.0f}", "x (G2+DG 대비)": f"{q['x']:.4f}", "단독 − G2 (M)": f"{(q['W_alone'] - n['W_G2']) / M_:+.3f}",
                     "한낮 상관 ·CatBoost": f"{q['rho_C']:.4f}", "한낮 상관 ·G2": f"{q['rho_G2']:.4f}", "분산 효과 (M)": f"{q['spread'] / M_:+.3f}",
                     "시작값 c": f"{q['c']:.4f}" if q["c"] is not None else "NA",
                     "학습 발전소 W·묶음 W (M)": f"{q['site_W'] / M_:.2f}·{q['bundle_W'] / M_:.2f}" if q["site_W"] is not None else "NA"})
    out(pd.DataFrame(rows).to_string(index=False))
    out(f"(α = 0.5) − (α = 0) 결합 ΔW {(p5['W_blend'] - p0['W_blend']) / M_:+.3f}M, 단독 ΔW {(p5['W_alone'] - p0['W_alone']) / M_:+.3f}M | "
        f"구현 손실 (α = 0) − G2 단독 {(p0['W_alone'] - n['W_G2']) / M_:+.3f}M")
    out(f"한낮 상관 비교: G2·CatBoost {n['rho_G2_C']:.4f}, 학생·CatBoost {n['rho_ST_C']:.4f}, α 0.5·α 0 {n['rho_j5_j0']:.4f}")
    out("시간대별 ΔW vs P8 (백만 원): " + " | ".join(f"α {a}: " + ", ".join(f"{k} {v / M_:+.3f}" for k, v in n["per"][a]["bands"].items()) for a in (0.0, ALPHA)))
    out("학습 발전소 W·묶음 W = 마지막 그루 직전 학습 점수로 계산한 학습 구간 0.1 × SMP × k × |오차| 합 (시드 3개 평균, 참고)")
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간 ===\n" + tm.to_string(index=False))
    with open(SCREEN_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    if write_log:
        if n["pass"]:
            print("(1단계 통과라 선별 memo를 쓰지 않음, 판정 memo는 --report-only --log)", flush=True)
        elif (log.experiment == MEMO_SCREEN).any():
            sys.exit(f"[중단] experiment_log에 {MEMO_SCREEN} 행이 이미 있음")
        else:
            log_experiment([(MEMO_SCREEN, (f"[P9-SCREEN] 0.5 × G2j(G2 163열, 손실만 발전소·(mirror 묶음, ts) 오차 부호 혼합 α = 0.5, 사용자 정의 목적함수) + 0.5 × CatBoost(cv3p3), "
                                           f"결합 뒤 DG, src/cv3_p9.py, fold3·S1 시드 3개: P8+DG 대비 ΔW {p5['dw_p8'] / M_:+.3f}M (문턱 < −0.3M) → 미달, P9를 닫음. "
                                           f"참고 α = 0 대조군 ΔW {p0['dw_p8'] / M_:+.3f}M, (α 0.5 − α 0) {(p5['W_blend'] - p0['W_blend']) / M_:+.3f}M, "
                                           f"P3+DG 대비 α 0.5 {p5['dw_p3'] / M_:+.3f}M, 단독+DG x α 0 {p0['x']:.4f}·α 0.5 {p5['x']:.4f}, "
                                           f"한낮 상관(CatBoost) α 0 {p0['rho_C']:.4f}·α 0.5 {p5['rho_C']:.4f}. 규칙 CLAUDE.md [P9-SCREEN] 2026-11-07 00:20 고정(커밋 {RULE_COMMIT}). "
                                           f"제출 파일 없음, 운영 모델 변경 없음."), "NA", "NA", "NA", "NA")])
            print(f"experiment_log에 {MEMO_SCREEN} 추가", flush=True)
    print(f"\n기록: {SCREEN_OUT}", flush=True)
    return n["pass"]


def report2(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    tag = TAGS[ALPHA]
    W, D, RES, BD, JW, G2W, STW, CBW, CORR, SPREAD = ({} for _ in range(10))
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            set_meta_ok(tag, ALPHA, s, f)
            Q8.set_meta_ok(s, f)
            gp, fp, rp, dp, Sst, Cp = Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
            gj, fc, rc, dc, G, C = bundle_w_p9(s, f, tag, par, mirror, cap, smp, smp_df)
            g2 = bundles(s, f, mirror, cap, tag=G2_TAG)
            Q5.same_rows(gp, gj, g2)
            if not np.array_equal(C, Cp):
                sys.exit("[중단] P9의 CatBoost 묶음 합이 P8과 다름")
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
            fJ, fC, fG, fS = (dg_apply(v, s_, t, tb) for v in (G, C, g2.forecast.to_numpy(dtype="float64"), Sst))
            JW[(s, f)], CBW[(s, f)], G2W[(s, f)], STW[(s, f)] = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fJ, fC, fG, fS))
            CORR[(s, f)] = {"G2j·CatBoost": rho_mid(fJ, fC, a_, gp.ts), "학생·CatBoost": rho_mid(fS, fC, a_, gp.ts), "G2·CatBoost": rho_mid(fG, fC, a_, gp.ts),
                            "G2j·학생": rho_mid(fJ, fS, a_, gp.ts), "G2j·G2": rho_mid(fJ, fG, a_, gp.ts)}
            SPREAD[(s, f)] = 0.5 * (JW[(s, f)] + CBW[(s, f)]) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P8+DG W (원)": f"{rp['W']:,.0f}", "P9+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rp['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rp['W']) / rp['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3p8:P8:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P8+DG")
    check_log({(s, f): G2W[(s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "단독 G2+DG")
    out(f"===== [P9] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: 0.5 × G2j(α {ALPHA}, 저장 예측 {tag}) + 0.5 × CatBoost(저장 예측 {CB_TAG}), 그 뒤 DG | 기준 P8+DG W = 로그 cv3p8 (1원 이내)")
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
    out("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 P8+DG) ===")
    out(f"A = {st['A']:+.3f} 백만 원")
    out(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    out(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    out(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    out("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
        + f" → 위반 {','.join(bad) if bad else '없음'}")
    out(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P9-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P9-SUB]·[SUB-1106] (A는 P8+DG 기준) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
        f"기각 아님 {raw != '기각'}, A {st['A']:+.3f}M → " + ("생성 조건 충족 → 생성 여부는 사용자가 정함 (이번 실행에서는 만들지 않음)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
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
    orows = [{"세트": s, "fold": f, "G2j+DG W": f"{JW[(s, f)]:,.0f}", "G2j − G2 (M)": f"{(JW[(s, f)] - G2W[(s, f)]) / M_:+.3f}",
              "G2j − 학생 (M)": f"{(JW[(s, f)] - STW[(s, f)]) / M_:+.3f}", **{f"한낮 상관 {k}": f"{v:.4f}" for k, v in CORR[(s, f)].items()},
              "분산 효과 (M)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    out("\n=== (참고) G2j 단독 + DG, 한낮 오차 상관, 분산 효과 (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    jg = {f: float(np.mean([JW[(s, f)] - G2W[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    js = {f: float(np.mean([JW[(s, f)] - STW[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    out("G2j 단독+DG ΔW (두 세트 평균, 백만 원): G2 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in jg.items()) + f" | 평균 {np.mean(list(jg.values())):+.3f}; "
        "학생 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in js.items()) + f" | 평균 {np.mean(list(js.values())):+.3f}")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    out(f"분산 효과 0.5 × (W_G2j + W_CatBoost) − W_P9 평균 {spread_v:+.3f}M (P3 +1.562M, P8 +2.853M)")
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간 ===\n" + tm.to_string(index=False))
        tm_txt = f"학습+예측 합 {fmt(pd.to_numeric(tm.t_sec, errors='coerce').sum())}"
        out(tm_txt)
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p9:P9:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p9 또는 memo:혼합 손실 P9 판정 행이 이미 있음 → 추가 안 함")
    text0 = ("[P9] 0.5 × G2j(G2 163열·설정 그대로, 손실만 발전소 오차 부호와 (mirror 묶음, ts) 오차 합 부호를 α = 0.5로 섞은 사용자 정의 목적함수, "
             "세트 시드 3개 중앙값) + 0.5 × CatBoost(cv3p3 저장 예측), 결합 뒤 DG")
    log_experiment([(f"cv3p9:P9:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"])
                    for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p9.py: 기준 P8+DG(cv3_p8 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 1단계 [P9-SCREEN] S1·fold3 ΔW {dws['S1']['fold3'] / M_:+.3f}M로 통과(문턱 < −0.3M), 2단계는 사용자 사전 승인. "
            f"참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, G2j 단독+DG ΔW G2 대비 " + "/".join(f"{jg[f]:+.3f}" for f in JUDGE)
            + ", 학생 대비 " + "/".join(f"{js[f]:+.3f}" for f in JUDGE) + ", 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items())
            + f", 분산 효과 평균 {spread_v:+.3f}M" + (f", {tm_txt}" if tm_txt else "") + ". "
            f"[P9-SUB]·[SUB-1106](A는 P8+DG 기준) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}, "
            f"제출 파일은 만들지 않음. 규칙 CLAUDE.md [P9-SCREEN]·[P9] 2026-11-07 00:20 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p9 행 {len(names)}개와 {MEMO} 추가", flush=True)


# ---------------------------------------------------------------- 실행
def run(a) -> None:
    if a.synthetic:
        res = synthetic_check()
        txt = f"===== [P9] 가중치 합성 시험 ⓪ {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====\n" + "\n".join(res) + "\n결과: 통과\n"
        print(txt, flush=True)
        with open(SYN_OUT, "a", encoding="utf-8") as fh:
            fh.write(txt + "\n")
        return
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
    res = synthetic_check()                          # 구현 첫 단계 시험을 학습 전에 다시 한다
    done("가중치 합성 시험 ⓪ 통과: " + " / ".join(x.split(":")[0] for x in res))
    F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
    stop = start_watchdog(check=power_ok, note=False)
    for alpha in (0.0, ALPHA):
        train_cell(cfg, F, gen_raw, smp, mirror, alpha, SCREEN_SET, SCREEN_FOLD, a.resume)
    done("1단계 학습")
    ok = screen_report(par, mirror, cap, smp, smp_df, log, False)
    done("1단계 선별 보고")
    if not ok:
        stop.set()
        print("\n1단계 미달 → P9를 닫는다. 기록은 --screen-report --log", flush=True)
        return
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if STAGE2_TEXT not in fh.read():
            stop.set()
            sys.exit("[중단] CLAUDE.md [P9]에 2단계 사전 승인 표시가 없음 → 2단계 학습 안 함")
    done("2단계 시작 조건: 1단계 통과, 사용자 사전 승인 표시 있음")
    for s, f in STAGE2_CELLS:
        train_cell(cfg, F, gen_raw, smp, mirror, ALPHA, s, f, a.resume)
    stop.set()
    del F
    gc.collect()
    done("2단계 학습")
    report2(par, mirror, cap, smp, smp_df, log, False)
    done("판정 v2 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="가중치 합성 시험 ⓪ (자료 없음)")
    ap.add_argument("--run", action="store_true", help="사전 확인 → 1단계 → (통과 + 사전 승인이면) 2단계 → 보고 (기록 없음)")
    ap.add_argument("--screen-report", action="store_true", help="저장본으로 선별 보고")
    ap.add_argument("--report-only", action="store_true", help="저장본으로 판정 v2 보고")
    ap.add_argument("--log", action="store_true", help="--screen-report·--report-only와 함께: experiment_log 기록")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="규칙 문구·고정값·버전만 확인 (학습 없음)")
    a = ap.parse_args()
    if sum([a.synthetic, a.run, a.screen_report, a.report_only, a.check_only]) != 1:
        ap.error("--synthetic, --run, --screen-report, --report-only, --check-only 중 하나만")
    if a.log and not (a.screen_report or a.report_only):
        ap.error("--log는 --screen-report·--report-only와 함께만")
    if a.check_only or a.synthetic:
        run(a)
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    print(f"\n===== cv3_p9 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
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
