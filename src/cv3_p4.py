"""[P4-SCREEN]·[P4] XGBoost 1단계 선별과 G2·CatBoost·XGBoost 1/3 결합. 규칙: CLAUDE.md [P4-SCREEN]·[P4] (2026-11-06 07:10 실행 전 고정, 커밋 df3c9ab).
설계·계산 순서: 그 커밋의 docs/PLAN_p4_20261106.md. 피처는 G2 163열 그대로이고 학습기만 XGBoost 3.4.1로 바꾼다. 기준은 P3+DG(cv3p3 저장 예측).

    python src/cv3_p4.py --screen --no-other-training            # 1단계: 사전 확인 → 시드 2024 → 재학습·재현성 → 시드 31337·1234 → 문턱 판정 (experiment_log 기록 없음)
    python src/cv3_p4.py --screen --no-other-training --resume   # 저장된 시드는 읽어서 쓰고 남은 시드만 학습 (사전 확인은 다시 함)
    python src/cv3_p4.py --screen-report                         # 저장된 예측으로 1단계 보고만
    python src/cv3_p4.py --screen-report --log                   # 1단계 보고 + experiment_log 기록 (memo:XGBoost P4 선별 판정)
    python src/cv3_p4.py --stage2 --approved --no-other-training # 2단계: 1단계 통과 뒤에만 (시작 승인은 2026-11-06 사용자 지시로 미리 받음). 사전 확인 → 남은 학습 → 보고
    python src/cv3_p4.py --report-only                           # 저장된 예측으로 2단계 보고만
    python src/cv3_p4.py --report-only --log                     # 2단계 보고 + experiment_log 기록 (cv3p4:P4:<세트>:<fold>, memo:XGBoost P4 판정)
    python src/cv3_p4.py --check-only                            # 규칙·권역 표·버전·설정만 확인 (학습 없음)
    python src/cv3_p4.py --screen-report --cand-tag E4csF1G2cb   # (시험용) 다른 저장 예측으로 보고 코드만 시험. 파일·로그를 쓰지 않는다

피처 생성 시각·원천 종류: 입력은 G2와 같다. 예보 열은 D-1 10·17시 발행, 태양 계산은 수식, 달력은 ts, G1·G2 열은 src/gfs_features.py(−665분), F1 열은 src/cv3_fx.py 머리말. 새 피처·새 외부 자료·다운로드는 없다.
학습은 pipeline.train_predict를 그대로 호출하고 그 안의 fit만 잠시 XGBoost로 바꾼다(cv3_p3와 같은 방식). 목표·가중치·학습 행·클립·야간 0은 같은 코드를 지난다. pipeline.py는 고치지 않는다.
설정: XGB_PARAMS·N_ROUNDS. 결과를 본 뒤 바꾸지 않는다. 진행 출력 콜백은 값에 영향이 없다 (selftest로 확인).
xgboost는 함수 안에서 불러온다. P4를 쓰지 않는 경로와 selftest가 xgboost 없이도 돌아가게 하기 위해서다 (requirements.txt에는 넣지 않았다).
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·권역 표 고정 확인, 다른 학습 없음, 버전(xgboost 3.4.1, requirements.txt 20개 = 설치 버전), 설정값(기본값 포함), 전원 연결, selftest 전체 일치,
  기준 P3+DG W = 로그 cv3p3 1원 이내(4칸 평균 129.914M), GFS manifest.csv SHA256 일치, E4 시드 42 fold1 재현, 결측 위치가 설계와 같음, 누출 검사,
  평가 구간 동적 검사(G2 설정, F1~F4). 경고(W1~W4)가 하나라도 있으면 보고하고 멈춘다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2xg_<세트>_<fold>.parquet·.json, cv3_seedpred_E4csF1G2xg_<세트>_<fold>_seed<시드>.parquet·.json,
  cv3_p4screen_first_2024.parquet·.json, cv3_p4screen_repeat_2024.parquet·.json,
  outputs/p4_fold_times.csv, outputs/p4_gain.csv, outputs/p4_screen.json, outputs/p4_status.txt, outputs/p4_availability_report.csv, outputs/p4_run.log. 제출 파일은 만들지 않는다.
"""
from __future__ import annotations
import argparse, datetime, gc, json, math, os, re, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from scoring import settle
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, bundle_w, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_p2 import dg_apply
import cv3_p3 as C3
from cv3_p3 import FEATS_SHA, N_G2, feats_sha, file_sha, g2_cfg_plan, meta_path, mid_mask, repro_result, rho_mid, stop_on_repro
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
TAG = "E4csF1G2xg"                    # XGBoost 단독 저장 예측
G2_TAG = "E4csF1G2"                   # cv3g2 저장 예측 (S)
CB_TAG = C3.TAG                       # cv3p3 CatBoost 저장 예측 (C) = "E4csF1G2cb"
RULE_KEY_SCREEN = "[P4-SCREEN] XGBoost 1단계 선별 (2026-11-06 07:10 실행 전 고정"
RULE_KEY = "[P4] XGBoost 결합 판정 (2026-11-06 07:10 실행 전 고정"
RULE_COMMIT = "df3c9ab"
MEMO_SCREEN = "memo:XGBoost P4 선별 판정"
MEMO = "memo:XGBoost P4 판정"
N_MODELS = 3                          # (S + C + X) ÷ 3. 가중치 1/3 고정 ([P4]). 결과를 본 뒤 바꾸지 않는다
SUB_A_MAX = -1.2                      # [P4-SUB] 제출 파일 생성 기준 (백만 원). 결과를 보기 전에 사용자가 정했다
THRESH_M = -1.2                       # [P4-SCREEN] 문턱 (백만 원). 경계는 통과로 보지 않는다
SCREEN_SET, SCREEN_FOLD, SCREEN_SEED = "S1", "fold3", 2024
MID_HOURS = C3.MID_HOURS
P3_LOGS = [f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE]
P3_MEAN_M = 129.914                   # 규칙의 "P3+DG 4칸 평균 W 129.914M" (로그에서 다시 계산해 확인한다)
PINS = {"xgboost": "3.4.1"}           # 그 밖의 패키지는 requirements.txt 20개 버전과 같아야 한다

XGB_PARAMS = dict(objective="reg:absoluteerror", tree_method="hist", max_depth=8, eta=0.06, subsample=0.8, colsample_bytree=0.8, nthread=8)   # [P4-SCREEN] 고정
N_ROUNDS = 600                        # [P4-SCREEN] 고정 (G2 N_ROUNDS와 같은 횟수)
PROGRESS_EVERY = 100                  # 진행 출력 간격 (값에 영향 없음)
# 지정하지 않고 기본값을 쓰는 항목까지, save_config()에서 읽은 실제 값이 규칙·설계와 같은지 확인한다
XGB_RESOLVED = dict(objective="reg:absoluteerror", booster="gbtree", tree_method="hist", max_depth=8, eta=0.06, subsample=0.8, colsample_bytree=0.8,
                    nthread=8, device="cpu", grow_policy="depthwise", alpha=0.0, gamma=0.0, min_child_weight=1.0, max_bin=256, max_leaves=0,
                    colsample_bylevel=1.0, colsample_bynode=1.0, max_delta_step=0.0, sampling_method="uniform", boost_from_average=1, n_rounds=N_ROUNDS,
                    **{"lambda": 1.0})

TIMES = f"{OUTD}/p4_fold_times.csv"
GAIN = f"{OUTD}/p4_gain.csv"
SCREEN_JSON = f"{OUTD}/p4_screen.json"
STATUS = f"{OUTD}/p4_status.txt"
AV_REPORT = f"{OUTD}/p4_availability_report.csv"
RUNLOG = f"{OUTD}/p4_run.log"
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


# ---------------------------------------------------------------- 경로
def first_path() -> str:
    return f"{P.PROC}/cv3_p4screen_first_{SCREEN_SEED}.parquet"


def repeat_path() -> str:
    return f"{P.PROC}/cv3_p4screen_repeat_{SCREEN_SEED}.parquet"


def seed_path(s: str, fold: str, seed: int) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}_seed{seed}.parquet"


# ---------------------------------------------------------------- 수식 (판정에 쓰는 값은 이 함수들로만 계산한다)
def expected_reduction(x: float, rho: float) -> float:
    """예상 감소율 = 1 − √((4 + x² + 4ρx) ÷ 9). P4 = 2/3 × P3 + 1/3 × X를 크기 1(P3)과 x(XGBoost), 상관 ρ인 오차 벡터로 본 L2 근사."""
    return 1.0 - math.sqrt((4.0 + x * x + 4.0 * rho * x) / 9.0)


def expected_dw(x: float, rho: float, w_mean_m: float = P3_MEAN_M) -> float:
    """예상 ΔW (백만 원)."""
    return -expected_reduction(x, rho) * w_mean_m


def rho_limit(x: float, w_mean_m: float = P3_MEAN_M) -> float:
    """문턱을 넘는 데 필요한 ρ의 상한 (설계 3장 표, 검산용)."""
    q = (1.0 + THRESH_M / w_mean_m) ** 2
    return (9.0 * q - 4.0 - x * x) / (4.0 * x)


def screen_pass(dw_m: float) -> bool:
    """예상 ΔW < −1.2M일 때만 통과. 경계는 통과로 보지 않는다."""
    return dw_m < THRESH_M


def blend3(S: np.ndarray, C: np.ndarray, X: np.ndarray) -> np.ndarray:
    """B = (S + C + X) ÷ 3. NaN이나 길이 차이는 코드 오류로 본다."""
    S, C, X = (np.asarray(v, dtype="float64") for v in (S, C, X))
    if not (S.shape == C.shape == X.shape) or np.isnan(S).any() or np.isnan(C).any() or np.isnan(X).any():
        raise ValueError(f"결합 입력 이상: 모양 {S.shape}, {C.shape}, {X.shape}, NaN {int(np.isnan(S).sum())}, {int(np.isnan(C).sum())}, {int(np.isnan(X).sum())}")
    return (S + C + X) / N_MODELS


def size_mid(fc: np.ndarray, base: np.ndarray, ts: pd.Series) -> float:
    """ts의 시 11~15 행의 |차이| 평균 ÷ 기준 평균."""
    m = mid_mask(ts)
    return float(np.abs(fc[m] - base[m]).mean() / base[m].mean())


def sub_gate(final: str, a_m: float) -> bool:
    """[P4-SUB] 제출 파일 생성 기준: 최종 판정이 리더보드 후보이고 A ≤ −1.2M (생성은 사용자 승인 뒤, 2026-11-06 무인 실행에서는 만들지 않음)."""
    return final == CAP_TIER and a_m <= SUB_A_MAX


def p3_mean_w(log: pd.DataFrame) -> float:
    """P3+DG 4칸 평균 W (백만 원, 로그). 규칙의 129.914M과 소수 셋째 자리까지 같아야 한다."""
    v = []
    for n in P3_LOGS:
        rows = log.loc[log.experiment == n, "val_W"]
        if rows.empty:
            sys.exit(f"[사전 확인 실패] 로그 행 없음 {n}")
        v.append(float(rows.iloc[-1]))
    m = float(np.mean(v)) / M_
    if round(m, 3) != P3_MEAN_M:
        sys.exit(f"[사전 확인 실패] P3+DG 4칸 평균 W {m:.3f}M ≠ 규칙 {P3_MEAN_M}M")
    return m


# ---------------------------------------------------------------- xgboost
def load_xgboost():
    try:
        import xgboost
    except ImportError as e:
        sys.exit(f"[사전 확인 실패] xgboost를 불러올 수 없음 ({e}). docs/PLAN_p4_20261106.md 4장의 버전을 설치한다")
    return xgboost


def rule_text() -> str:
    """XGB_PARAMS로 만든 규칙 문구. CLAUDE.md [P4-SCREEN]에 그대로 있어야 한다."""
    c, r = XGB_PARAMS, XGB_RESOLVED
    return (f"XGBoost {PINS['xgboost']} 설정: objective {c['objective']}, tree_method {c['tree_method']}, max_depth {c['max_depth']}, eta {c['eta']}, "
            f"n_rounds {N_ROUNDS}, subsample {c['subsample']}, colsample_bytree {c['colsample_bytree']}, nthread {c['nthread']}, seed는 시드 값, "
            f"나머지 기본값(grow_policy {r['grow_policy']}, lambda 1, alpha 0, gamma 0, min_child_weight 1, max_bin {r['max_bin']}). "
            "결측은 학습 행에 NaN이 있으면 분할마다 보낼 방향을 학습하고(LightGBM과 같음), 학습 행에 NaN이 없던 열은 정해 둔 기본 방향으로 보낸다(LightGBM은 0으로 바꿈).")


class XgbModel:
    """학습된 Booster와 예측. 예측은 float64로 바꿔 pipeline 경로에 돌려준다."""
    def __init__(self, booster):
        self.b = booster

    def predict(self, X) -> np.ndarray:
        xgb = load_xgboost()
        return np.asarray(self.b.predict(xgb.DMatrix(X, missing=np.nan, nthread=XGB_PARAMS["nthread"])), dtype="float64")


def progress_callback(every: int = PROGRESS_EVERY):
    """every회마다 경과 시간을 찍는다. 학습을 멈추지 않고 값에 영향이 없다."""
    xgb = load_xgboost()

    class Progress(xgb.callback.TrainingCallback):
        def __init__(self):
            self.t0 = time.time()

        def after_iteration(self, model, epoch, evals_log):
            if (epoch + 1) % every == 0:
                print(f"    {epoch + 1}회 {fmt(time.time() - self.t0)}", flush=True)
            return False
    return Progress()


def xgb_fit(X, y, w, seed: int, n_rounds: int | None = None, progress: bool = True) -> XgbModel:
    """XGBoost 학습. n_rounds는 selftest 전용이다 (실제 경로에서는 넘기지 않는다)."""
    xgb = load_xgboost()
    d = xgb.DMatrix(X, label=np.asarray(y, dtype="float64"), weight=None if w is None else np.asarray(w, dtype="float64"),
                    missing=np.nan, nthread=XGB_PARAMS["nthread"])
    cbs = [progress_callback()] if progress else []
    b = xgb.train({**XGB_PARAMS, "seed": seed}, d, num_boost_round=N_ROUNDS if n_rounds is None else n_rounds, callbacks=cbs)
    return XgbModel(b)


def model_params(m) -> dict:
    """학습된 모델의 실제 설정 (save_config). 값은 문자열이다."""
    b = m.b if isinstance(m, XgbModel) else m
    c = json.loads(b.save_config())["learner"]
    gb = c["gradient_booster"]
    tp = gb["tree_train_param"]
    out = {k: tp[k] for k in ("max_depth", "eta", "subsample", "colsample_bytree", "grow_policy", "lambda", "alpha", "gamma", "min_child_weight",
                              "max_bin", "max_leaves", "colsample_bylevel", "colsample_bynode", "max_delta_step", "sampling_method")}
    out.update(objective=c["objective"]["name"], booster=c["learner_train_param"]["booster"], tree_method=gb["gbtree_train_param"]["tree_method"],
               nthread=c["generic_param"]["nthread"], seed=c["generic_param"]["random_state"], device=c["generic_param"]["device"],
               boost_from_average=c["learner_model_param"]["boost_from_average"], base_score=c["learner_model_param"]["base_score"],
               n_rounds=int(b.num_boosted_rounds()))
    return out


def resolved_problems(got: dict, want: dict = XGB_RESOLVED) -> list[str]:
    """model_params 값이 설정과 다른 항목. 숫자는 float32로 저장되므로 허용 오차를 둔다."""
    bad = []
    for k, v in want.items():
        g = got.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            try:
                same = g is not None and abs(float(g) - float(v)) < 1e-6
            except (TypeError, ValueError):
                same = False
        else:
            same = str(g) == str(v)
        if not same:
            bad.append(f"{k}: {g} ≠ {v}")
    return bad


def check_versions(get=None, req_path: str | None = None) -> str:
    """xgboost 버전이 규칙과 같고, requirements.txt 20개가 설치 버전과 같아야 한다. 다르면 멈춘다."""
    if get is None:
        import importlib.metadata as md
        get = md.version
    with open(req_path or os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
        req = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
    want = {**req, **PINS}
    now = {}
    for k in want:
        try:
            now[k] = get(k)
        except Exception as e:                          # PackageNotFoundError 등
            now[k] = f"없음({type(e).__name__})"
    bad = {k: (now[k], v) for k, v in want.items() if now[k] != v}
    if bad or len(req) != 20 or "xgboost" in req:
        sys.exit(f"[사전 확인 실패] 패키지 버전이 규칙과 다름 (설치, 기대): {bad}, requirements.txt {len(req)}개")
    return f"xgboost {now['xgboost']}, requirements.txt 20개 = 설치 버전 (catboost {now['catboost']}, numpy {now['numpy']}, pandas {now['pandas']}, lightgbm {now['lightgbm']})"


def check_settings() -> str:
    """기본값으로 두는 항목까지 설정이 규칙과 같은지 작은 합성 데이터로 확인한다 (학습 2회)."""
    load_xgboost()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"]).astype("float32")
    y = X.a.to_numpy() + rng.normal(scale=0.1, size=200)
    m = xgb_fit(X, y, None, 1, n_rounds=2, progress=False)
    bad = resolved_problems(model_params(m), {**XGB_RESOLVED, "n_rounds": 2, "seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] XGBoost 설정이 규칙과 다름: {bad}")
    return ", ".join(f"{k}={v}" for k, v in XGB_RESOLVED.items())


def check_feature_names(feats: list[str]) -> None:
    """XGBoost가 163열 이름을 받아들이는지 (이름에 쓸 수 없는 문자가 있으면 학습 전에 멈춘다)."""
    xgb = load_xgboost()
    try:
        xgb.DMatrix(pd.DataFrame(np.zeros((2, len(feats)), dtype="float32"), columns=feats), missing=np.nan)
    except Exception as e:
        sys.exit(f"[사전 확인 실패] XGBoost가 피처 이름을 받지 않음: {type(e).__name__}: {e}")


def nan_cols(X: pd.DataFrame) -> set[str]:
    return set(X.columns[X.isna().to_numpy().any(axis=0)])


def train_predict_xgb(cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, fit_fn=None) -> tuple:
    """pipeline.train_predict를 그대로 호출하고 그 안의 fit만 바꾼다. 목표·가중치·학습 행·클립·야간 0·누출 검사는 같은 코드다.
    반환 (예측, 모델, 피처, {"fit": 초, "predict": 초, "nan_only_pred": [학습 행 NaN 0개, 예측 행 NaN 있는 열]}). fit_fn(X, y, w, seed)는 selftest 전용."""
    fit_fn = xgb_fit if fit_fn is None else fit_fn
    timer = {"fit": 0.0, "predict": 0.0}
    seen = {"train": set(), "pred": set()}

    class Timed:
        def __init__(self, m):
            self.m = m

        def predict(self, X):
            seen["pred"] = nan_cols(X)
            t0 = time.time()
            p = self.m.predict(X)
            timer["predict"] += time.time() - t0
            return p

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=None):
        if objective != "l1":
            raise ValueError(f"목적함수가 L1이 아님: {objective}")
        seen["train"] = nan_cols(X)
        t0 = time.time()
        m = fit_fn(X, y, w, seed)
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
    timer["nan_only_pred"] = sorted(seen["pred"] - seen["train"])
    return p, models[0].m, feats, timer


def run_seed(cfg: dict, seed: int, F: dict, gen_raw: pd.DataFrame, start, end, smp: pd.Series, fit_fn=None) -> tuple:
    """fold 하나, 시드 하나. cv3_p3.run_seed와 같은 행·같은 저장 형식(site_id, ts, energy, kwh_<시드>, 야간·미예측 행은 0)."""
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    day = PR[17][["site_id", "ts"]].copy()
    col = f"kwh_{seed}"
    p, m, feats, timer = train_predict_xgb(cfg, F, PR, tr_mask, smp, seed, fit_fn=fit_fn)
    day[col] = p
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = va.merge(day, on=["site_id", "ts"], how="left")
    va[[col]] = va[[col]].fillna(0.0)
    return va[["site_id", "ts", "energy", col]], m, feats, timer, int(tr_mask.sum())


def meta_now(feats: list[str]) -> dict:
    """재사용 판단에 쓰는 현재 값."""
    return {"xgboost": PINS["xgboost"], "params": dict(XGB_PARAMS), "n_rounds": N_ROUNDS, "n_feats": len(feats), "feats_sha": feats_sha(feats)}


def reuse_problems(saved: dict, now: dict) -> list[str]:
    """저장본의 설정이 현재와 다른 항목. 하나라도 있으면 재사용하지 않고 멈춘다."""
    return [f"{k}: 저장 {saved.get(k)} ≠ 현재 {v}" for k, v in now.items() if saved.get(k) != v]


def gain_table(model, feats: list[str]) -> pd.DataFrame:
    """XGBoost total_gain (쓰이지 않은 열은 0). 비중 합 100."""
    b = model.b if isinstance(model, XgbModel) else model
    if list(b.feature_names) != list(feats):
        raise ValueError("모델의 피처 이름이 입력과 다름")
    sc = b.get_score(importance_type="total_gain")
    g = np.array([float(sc.get(f, 0.0)) for f in feats])
    t = pd.DataFrame({"feature": feats, "gain": g, "share": g / g.sum() * 100})
    t["rank"] = t.gain.rank(ascending=False, method="min").astype(int)
    return t


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in (RULE_KEY_SCREEN, RULE_KEY):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md에 규칙이 없음: {key}")
    if rule_text() not in text:
        sys.exit(f"[사전 확인 실패] XGBoost 설정이 CLAUDE.md [P4-SCREEN] 문구와 다름: {rule_text()}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(g2_cfg_plan())
    if len(f) != N_G2 or feats_sha(f) != FEATS_SHA or N_MODELS != 3 or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]:
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 모델 수 {N_MODELS}, 시드 {SETS}")
    done(f"규칙·권역 표 확인: 피처 {len(f)}개, 가중치 1/{N_MODELS}, 시드 S1 {SETS['S1']}·S2 {SETS['S2']}, XGBoost 설정이 규칙 문구와 같음")
    done(f"버전: {check_versions()}")
    done(f"XGBoost 설정 확인 (기본값 포함): {check_settings()}")
    check_feature_names(f)
    done(f"XGBoost가 피처 이름 {len(f)}개를 받음")


def check_store() -> None:
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(t, s, f) for t in (G2_TAG, CB_TAG) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 G2·CatBoost 예측 없음: {miss}")
    Wp, Wg = {}, {}
    for s in RUN_SETS:
        for f in JUDGE:
            Wp[(s, f)] = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)[2]["W"]
            Wg[(s, f)] = bundle_w(s, f, G2_TAG, par, mirror, cap, smp, smp_df)[2]["W"]
    check_log(Wp, {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    check_log(Wg, {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "참고 G2+DG")
    done(f"기준 P3+DG W = 로그 cv3p3 4개 (1원 이내), 4칸 평균 {p3_mean_w(log):.3f}M, G2+DG W = 로그 cv3g2 4개")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임, 실측 프레임, cfg)를 돌려준다."""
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
    check_base(par, mirror, cap, smp, smp_df, log)
    check_store()

    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)                     # LGB_PARAMS 기본 시드 42
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    d = W - ref
    if abs(d) >= 0.5 or round(ref / M_, 6) != REPRO_REF_M:
        sys.exit(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {d:+,.3f}원)")
    done(f"E4 시드 42 fold1 재현: {W / M_:.6f}M, 로그와 차이 {d:+.3f}원 ({fmt(time.time() - tf)})")
    del va

    import train_final as TF                         # train_final이 check_availability를 불러오므로 함수 안에서
    from check_availability import availability
    import leakcheck as LC
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)                     # G1 열. 안에서 결측 위치가 설계와 같은지 확인
    cfg = add_g2_to_cfg(cfg, F, PR)                  # 권역 열. 안에서 결측 위치가 gfs_kt와 같은지 확인
    if len(P.feats_for(cfg)) != N_G2 or feats_sha(P.feats_for(cfg)) != FEATS_SHA:
        sys.exit("[사전 확인 실패] G2 피처 이름·순서가 다름")
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="P4 사전 확인")
    done(f"누출 검사 통과: 입력 {len(P.feats_for(cfg))}개, 외부 열 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")

    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (G2 설정)")
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음. 처리 방법은 사용자에게 묻는다")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음 (벌금 W 계산 전 보고, 처리 방법은 사용자에게 묻는다):", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과: 실패 없음, 경고 없음")
    del PR
    gc.collect()
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 학습
def train_seed(cfg, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, run_label: str, keep_gain: bool = False) -> float:
    """시드 하나 학습 → 예측·설정 저장. 저장 뒤 시간을 기록한다. 반환 학습+예측 초 (프레임 준비 제외)."""
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    _, start, end = next(x for x in FOLDS if x[0] == fold)
    tw, p0 = time.time(), power_str()
    print(f"  학습 시작: {s} {fold} 시드 {seed} ({run_label}) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    va, m, feats, timer, n = run_seed(cfg, seed, F, gen_raw, start, end, smp)
    resolved = model_params(m)
    bad = resolved_problems(resolved, {**XGB_RESOLVED, "seed": seed})
    if bad:
        sys.exit(f"[중단] 학습된 모델의 설정이 규칙과 다름: {bad}")
    va.to_parquet(path, index=False)
    t = timer["fit"] + timer["predict"]
    nan_only = timer["nan_only_pred"]
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump({**meta_now(feats), "seed": seed, "resolved": resolved, "t_sec": round(t, 1), "nan_only_pred": nan_only}, fh, ensure_ascii=False, indent=1, default=str)
    if keep_gain and not os.path.exists(GAIN):
        gain_table(m, feats).to_csv(GAIN, index=False, encoding="utf-8-sig")
    sec, p1 = time.time() - tw, power_str()
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": fold, "seed": seed, "run": run_label, "train_rows": n,
                       "fit_sec": round(timer["fit"], 1), "predict_sec": round(timer["predict"], 1), "t_sec": round(t, 1), "wall_sec": round(sec, 1),
                       "nan_only_pred": len(nan_only), "power_start": p0, "power_end": p1})
    done(f"{s} {fold} 시드 {seed} ({run_label}) 저장: 학습+예측 {fmt(t)} (학습 {fmt(timer['fit'])}, 예측 {fmt(timer['predict'])}), 전체 {fmt(sec)}, 학습 {n:,}행, "
         f"학습 NaN 없고 예측 NaN 있는 열 {len(nan_only)}개{(' ' + str(nan_only[:10])) if nan_only else ''}, 전원 {p0}→{p1}")
    del va, m
    gc.collect()
    return t


def assemble(s: str, f: str, paths: dict, now: dict) -> None:
    """시드별 저장본 → cv3g2와 같은 형식의 세트 파일과 설정 .json. 행이나 설정(now = meta_now 값)이 어긋나면 멈춘다."""
    keys = ["site_id", "ts", "energy"]
    out, metas = None, {}
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        if list(x.columns) != keys + [f"kwh_{sd}"]:
            sys.exit(f"[중단] 시드 저장본 열이 예상과 다름: {paths[sd]}")
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            metas[sd] = json.load(fh)
        if out is None:
            out = x
        else:
            if not out[keys].equals(x[keys]):
                sys.exit(f"[중단] 시드 저장본 행이 서로 다름: {paths[sd]}")
            out[f"kwh_{sd}"] = x[f"kwh_{sd}"].to_numpy()
    for sd, m in metas.items():
        bad = reuse_problems(m, now)
        if bad:
            sys.exit(f"[중단] 시드 {sd} 저장본 설정이 현재와 다름: {bad}")
    if os.path.exists(pred_path(TAG, s, f)):
        sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음): {pred_path(TAG, s, f)}")
    out.to_parquet(pred_path(TAG, s, f), index=False)
    with open(meta_path(pred_path(TAG, s, f)), "w", encoding="utf-8") as fh:
        json.dump({**now, "seeds": SETS[s], "resolved": {str(sd): m["resolved"] for sd, m in metas.items()},
                   "nan_only_pred": {str(sd): m.get("nan_only_pred") for sd, m in metas.items()}}, fh, ensure_ascii=False, indent=1, default=str)
    done(f"{s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def train_screen(cfg, F, gen_raw, smp, resume: bool) -> None:
    """1단계 학습 순서: 시드 2024 → 시드 2024 재학습과 재현성 → 시드 31337·1234 → 세트 파일. 시간 분기는 없다."""
    stop = start_watchdog(check=power_ok, note=False)
    s, f, sd = SCREEN_SET, SCREEN_FOLD, SCREEN_SEED
    if os.path.exists(first_path()) and resume:
        print(f"  시드 {sd} 첫 학습: 저장본 사용", flush=True)
    else:
        train_seed(cfg, F, gen_raw, smp, s, f, sd, first_path(), "first", keep_gain=True)
    if os.path.exists(repeat_path()) and resume:
        print(f"  시드 {sd} 재학습: 저장본 사용", flush=True)
    else:
        train_seed(cfg, F, gen_raw, smp, s, f, sd, repeat_path(), "repeat")
    state, detail = repro_result(first_path(), repeat_path(), f"kwh_{sd}")
    print(f"[재현성] {state}: {detail}", flush=True)
    if state != "같음":
        status(f"멈춤: 재현성 {state}")
    stop_on_repro(state, detail)
    done(f"재현성 확인: {state}")
    paths = {sd: first_path()}
    for other in SETS[s][1:]:
        p = seed_path(s, f, other)
        paths[other] = p
        if os.path.exists(p) and resume:
            print(f"  시드 {other}: 저장본 사용", flush=True)
            continue
        train_seed(cfg, F, gen_raw, smp, s, f, other, p, "screen")
    if not os.path.exists(pred_path(TAG, s, f)):
        assemble(s, f, paths, meta_now(P.feats_for(cfg)))
    stop.set()


def stage2_gate(path: str = SCREEN_JSON) -> dict:
    """1단계 통과 기록이 없으면 2단계를 시작하지 않는다."""
    if not os.path.exists(path):
        sys.exit(f"[중단] 1단계 기록 없음: {path}")
    with open(path, encoding="utf-8") as fh:
        j = json.load(fh)
    if j.get("passed") is not True or j.get("repro") != "같음":
        sys.exit(f"[중단] 1단계 문턱을 통과하지 못했거나 재현성이 확인되지 않음: 통과 {j.get('passed')}, 재현성 {j.get('repro')}")
    return j


def train_stage2(cfg, F, gen_raw, smp) -> None:
    """남은 칸만 학습한다. fold3·S1은 저장본과 설정이 현재와 같을 때만 재사용하고, 다르면 멈춘다."""
    feats = P.feats_for(cfg)
    stop = start_watchdog(check=power_ok, note=False)
    for s in RUN_SETS:
        for f in JUDGE:
            p = pred_path(TAG, s, f)
            if os.path.exists(p):
                with open(meta_path(p), encoding="utf-8") as fh:
                    bad = reuse_problems(json.load(fh), meta_now(feats))
                if bad:
                    sys.exit(f"[중단] 저장본 설정이 현재와 다름, 재사용하지 않고 멈춘다 (자동 재학습 안 함): {p} {bad}")
                print(f"  {s} {f}: 저장본 재사용 (설정 같음)", flush=True)
                continue
            paths = {}
            for sd in SETS[s]:
                q = seed_path(s, f, sd)
                paths[sd] = q
                if os.path.exists(q):
                    print(f"  {s} {f} 시드 {sd}: 저장본 사용", flush=True)
                    continue
                train_seed(cfg, F, gen_raw, smp, s, f, sd, q, "stage2")
            assemble(s, f, paths, meta_now(feats))
    stop.set()


# ---------------------------------------------------------------- 묶음 계산
def same_rows(*gs) -> None:
    g0 = gs[0]
    for g in gs[1:]:
        if not (g0[["group", "ts"]].equals(g[["group", "ts"]]) and np.array_equal(g0.actual, g.actual)):
            sys.exit("[중단] 묶음 행이나 실적이 서로 다름")


def bundle_w_p4(st: str, f: str, par: dict, mirror, cap, smp, smp_df, cand_tag: str = TAG) -> tuple:
    """(1) S·C·X 묶음 합 → (2) 1/3 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, {"S","C","X": DG 뒤 단독 예측})."""
    gs = bundles(st, f, mirror, cap, tag=G2_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CB_TAG)
    gx = bundles(st, f, mirror, cap, tag=cand_tag)
    same_rows(gs, gc_, gx)
    S, C, X = (g.forecast.to_numpy(dtype="float64") for g in (gs, gc_, gx))
    s_, tb, _ = par[f]
    t = years(gs.ts)
    fc = dg_apply(blend3(S, C, X), s_, t, tb)
    singles = {k: dg_apply(v, s_, t, tb) for k, v in (("S", S), ("C", C), ("X", X))}
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), singles


# ---------------------------------------------------------------- 1단계 보고
def screen_measure(gp, fp, rp, gx, fx, rx, w_mean_m: float) -> dict:
    same_rows(gp, gx)
    a = gp.actual.to_numpy(dtype="float64")
    x = rx["W"] / rp["W"]
    rho = rho_mid(fx, fp, a, gp.ts)
    red = expected_reduction(x, rho)
    dw = expected_dw(x, rho, w_mean_m)
    return {"W_xgb": float(rx["W"]), "W_p3": float(rp["W"]), "x": x, "rho": rho, "reduction": red, "expected_dw_m": dw, "threshold_m": THRESH_M,
            "passed": screen_pass(dw), "size_mid": size_mid(fx, fp, gp.ts), "w_mean_m": w_mean_m}


def screen_report(par, mirror, cap, smp, smp_df, log, write_log: bool, cand_tag: str = TAG) -> None:
    pd.set_option("display.width", 220)
    s, f, sd = SCREEN_SET, SCREEN_FOLD, SCREEN_SEED
    testing = cand_tag != TAG
    w_mean = p3_mean_w(log)
    state, detail = ("시험", "시험 실행") if testing else repro_result(first_path(), repeat_path(), f"kwh_{sd}")
    gp, fp, rp, _, _ = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
    check_log({(s, f): rp["W"]}, {(s, f): f"cv3p3:P3:{s}:{f}"}, log, "기준 P3+DG")
    gx, fx, rx, _ = bundle_w(s, f, cand_tag, par, mirror, cap, smp, smp_df)
    res = screen_measure(gp, fp, rp, gx, fx, rx, w_mean)
    gg, fg, rg, _ = bundle_w(s, f, G2_TAG, par, mirror, cap, smp, smp_df)
    gcb, fcb, rcb, _ = bundle_w(s, f, CB_TAG, par, mirror, cap, smp, smp_df)
    same_rows(gp, gg, gcb)
    a = gp.actual.to_numpy(dtype="float64")
    res.update(W_g2=float(rg["W"]), W_cb=float(rcb["W"]), rho_xg=rho_mid(fx, fg, a, gp.ts), rho_xc=rho_mid(fx, fcb, a, gp.ts), rho_gc=rho_mid(fg, fcb, a, gp.ts))

    print(f"\n=== [P4-SCREEN] 1단계 결과 (fold3·S1, 시드 3개" + (f", 시험: 후보 {cand_tag}" if testing else "") + ") ===")
    print(f"재현성: {state} ({detail})")
    print(f"W_xgb (XGBoost DG 뒤) = {res['W_xgb']:,.0f}원, W_P3 (P3 DG 뒤) = {res['W_p3']:,.0f}원, ΔW = {res['W_xgb'] - res['W_p3']:+,.0f}원")
    print(f"x = W_xgb ÷ W_P3 = {res['x']:.4f}")
    print(f"ρ (ts 11~15, XGBoost+DG 오차와 P3+DG 오차의 상관) = {res['rho']:.4f} (이 x에서 통과에 필요한 ρ < {rho_limit(res['x'], w_mean):.4f})")
    print(f"예상 감소율 = 1 − √((4 + x² + 4ρx) ÷ 9) = {res['reduction'] * 100:+.4f}%")
    print(f"예상 ΔW = −감소율 × {res['w_mean_m']:.3f}M = {res['expected_dw_m']:+.3f}M | 문턱 {THRESH_M}M (경계는 불통과) → {'통과' if res['passed'] else '불통과'}")
    print("\n--- 참고 (판정에 안 씀) ---")
    print(f"단독 W (DG 뒤, 같은 칸): G2 {res['W_g2']:,.0f}원, CatBoost {res['W_cb']:,.0f}원, XGBoost {res['W_xgb']:,.0f}원 | XGBoost − G2 {res['W_xgb'] - res['W_g2']:+,.0f}원")
    print(f"한낮 오차 상관: XGBoost·G2 {res['rho_xg']:.4f}, XGBoost·CatBoost {res['rho_xc']:.4f}, G2·CatBoost {res['rho_gc']:.4f}")
    print(f"ts 11~15 예측 차이 크기 |XGBoost − P3| 평균 ÷ P3+DG 평균 = {res['size_mid'] * 100:.3f}%")
    wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
    h = gp.ts.dt.hour.to_numpy()
    rows = []
    for lab, hrs in BANDS:
        m = np.isin(h, hrs)
        wx, wp = float((wt * np.abs(fx - a))[m].sum()), float((wt * np.abs(fp - a))[m].sum())
        rows.append({"시간대(ts 시)": lab, "XGBoost W (백만 원)": f"{wx / M_:.3f}", "P3 W (백만 원)": f"{wp / M_:.3f}", "ΔW": f"{(wx - wp) / M_:+.3f}"})
    print("시간대별 W:\n" + pd.DataFrame(rows).to_string(index=False))
    gain_txt = ""
    if os.path.exists(GAIN) and not testing:
        g = pd.read_csv(GAIN, encoding="utf-8-sig").sort_values("rank")
        gain_txt = "XGBoost total_gain 상위 10: " + ", ".join(f"{x.feature} {x.share:.2f}%" for x in g.head(10).itertuples())
        print(gain_txt)
    nan_txt = ""
    if os.path.exists(TIMES) and not testing:
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("학습 시간:\n" + t[["finished_at", "set", "fold", "seed", "run", "train_rows", "fit_sec", "predict_sec", "t_sec", "wall_sec", "nan_only_pred", "power_start", "power_end"]].to_string(index=False))
        nan_txt = f"학습 NaN 없고 예측 NaN 있는 열 {int(t.nan_only_pred.max())}개(최대)"
        res["t1_sec"] = float(t[(t.run == "first") & (t.seed == SCREEN_SEED)].t_sec.iloc[0])
        print(nan_txt)
    if testing:
        print("\n(시험 실행: 파일·로그를 쓰지 않음)")
        return
    out = {"repro": state, "repro_detail": detail, **res, "rule_commit": RULE_COMMIT}
    with open(SCREEN_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"\n{SCREEN_JSON} 저장")
    print("[P4-SCREEN] " + ("문턱 통과: 2단계로 간다 (시작 승인은 2026-11-06 사용자 지시로 미리 받음)" if res["passed"] else "문턱 불통과: P4를 닫고 기록만 남긴다. 설정을 바꿔 다시 시도하지 않는다"))
    if not write_log:
        print("(experiment_log 기록 안 함)")
        return
    if log.experiment.eq(MEMO_SCREEN).any():
        sys.exit(f"[중단] experiment_log에 {MEMO_SCREEN} 행이 이미 있음 → 추가 안 함")
    memo = (f"[P4-SCREEN] XGBoost 1단계 선별, src/cv3_p4.py: fold3·S1 시드 3개, 재현성 {state}. W_xgb {res['W_xgb']:,.0f}원, W_P3 {res['W_p3']:,.0f}원, x {res['x']:.4f}, ρ {res['rho']:.4f}, "
            f"예상 감소율 {res['reduction'] * 100:+.4f}%, 예상 ΔW {res['expected_dw_m']:+.3f}M, 문턱 {THRESH_M}M → {'통과' if res['passed'] else '불통과'}. "
            f"참고(판정에 안 씀) 단독 W G2 {res['W_g2']:,.0f}원·CatBoost {res['W_cb']:,.0f}원, 한낮 오차 상관 XGBoost·G2 {res['rho_xg']:.4f}, XGBoost·CatBoost {res['rho_xc']:.4f}, "
            f"한낮 예측 차이 크기 {res['size_mid'] * 100:.3f}%" + (f", T1 {res['t1_sec']:.1f}초" if "t1_sec" in res else "") + (f", {nan_txt}" if nan_txt else "") + (f", {gain_txt}" if gain_txt else "") + ". "
            f"규칙은 CLAUDE.md [P4-SCREEN] 2026-11-06 07:10 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO_SCREEN, memo, "NA", "NA", "NA", "NA")])
    print(f"experiment_log에 {MEMO_SCREEN} 추가")


# ---------------------------------------------------------------- 2단계 보고
def report(par, mirror, cap, smp, smp_df, log, write_log: bool, cand_tag: str = TAG) -> None:
    pd.set_option("display.width", 240)
    testing = cand_tag != TAG
    W, D, RES, BD, ONLY, CORR, SPREAD, XP = {}, {}, {}, {}, {}, {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            gb, fb, rb, db, _ = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc, sg = bundle_w_p4(s, f, par, mirror, cap, smp, smp_df, cand_tag)
            same_rows(gb, gc_)
            W[("base", s, f)], W[("cand", s, f)] = rb["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = db, dc
            RES[(s, f)] = rc
            wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
            a = gb.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a) - np.abs(fb - a))
            h = gb.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rb["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            ONLY[(s, f)] = {k: settle(gb[["group", "ts", "actual"]].assign(forecast=v), smp_df)["W"] for k, v in sg.items()}
            CORR[(s, f)] = {"G2·CatBoost": rho_mid(sg["S"], sg["C"], a, gb.ts), "G2·XGBoost": rho_mid(sg["S"], sg["X"], a, gb.ts),
                            "CatBoost·XGBoost": rho_mid(sg["C"], sg["X"], a, gb.ts)}
            XP[(s, f)] = rho_mid(sg["X"], fb, a, gb.ts)
            SPREAD[(s, f)] = float(np.mean(list(ONLY[(s, f)].values()))) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P3+DG W (원)": f"{rb['W']:,.0f}", "P4+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    check_log({(s, f): ONLY[(s, f)]["S"] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "단독 G2+DG")
    print(f"\n후보 XGBoost 저장 예측: {cand_tag} | 기준 P3+DG W = 로그 cv3p3 (1원 이내), 단독 G2+DG W = 로그 cv3g2 (1원 이내)")
    print("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()))
    print("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))

    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        print(f"  {s}: " + " / ".join(f"{dws[s][f] / M_:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M_:+.3f} 백만 원")
    print("  두 세트 평균: " + " / ".join(f"{dmean[f] / M_:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M_:+.3f} 백만 원")

    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    print("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 P3+DG) ===")
    print(f"A = {st['A']:+.3f} 백만 원")
    print(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P4-LB]를 따름). 차이 없음(유지)이나 기각이면 제출하지 않음")
    gate = sub_gate(final, st["A"])
    print(f"[P4-SUB] 제출 파일 생성 기준 (리더보드 후보 + A ≤ {SUB_A_MAX}M): " + ("충족 → 생성 여부는 사용자가 정함 (2026-11-06 무인 실행에서는 만들지 않음)" if gate else "불충족 → 제출 파일을 만들지 않음"))

    # 참고 출력 (판정에 안 씀)
    ref = {}
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    print(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    print(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M_:+.3f}"
        brows.append(row)
    print("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    nan_txt = ""
    if os.path.exists(TIMES) and not testing:
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("\n=== (참고) 학습 시간 ===\n" + t.to_string(index=False))
        print(f"학습+예측 합 {fmt(t.t_sec.sum())}, 전체 합 {fmt(t.wall_sec.sum())}")
        nan_txt = f"학습 NaN 없고 예측 NaN 있는 열 최대 {int(t.nan_only_pred.max())}개"
        print(nan_txt)
    print("\n=== (참고) 단독 모델 + DG, 4칸 ===")
    orows = [{"세트": s, "fold": f, "XGBoost+DG W (원)": f"{ONLY[(s, f)]['X']:,.0f}", "P3+DG W (원)": f"{W[('base', s, f)]:,.0f}",
              "XGBoost − P3 (원)": f"{ONLY[(s, f)]['X'] - W[('base', s, f)]:+,.0f}", "x": f"{ONLY[(s, f)]['X'] / W[('base', s, f)]:.4f}",
              "G2+DG W (원)": f"{ONLY[(s, f)]['S']:,.0f}", "XGBoost − G2 (원)": f"{ONLY[(s, f)]['X'] - ONLY[(s, f)]['S']:+,.0f}",
              "CatBoost+DG W (원)": f"{ONLY[(s, f)]['C']:,.0f}", "XGBoost·P3 한낮 상관": f"{XP[(s, f)]:.4f}",
              "분산 효과 (백만 원)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    print(pd.DataFrame(orows).to_string(index=False))
    only_p3 = {f: float(np.mean([ONLY[(s, f)]["X"] - W[("base", s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    only_g2 = {f: float(np.mean([ONLY[(s, f)]["X"] - ONLY[(s, f)]["S"] for s in RUN_SETS])) / M_ for f in JUDGE}
    print("XGBoost 단독+DG ΔW (두 세트 평균, 백만 원): P3+DG 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in only_p3.items()) + f" | 평균 {np.mean(list(only_p3.values())):+.3f}"
          + "; G2+DG 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in only_g2.items()) + f" | 평균 {np.mean(list(only_g2.values())):+.3f}")
    pairs = list(next(iter(CORR.values())).keys())
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in pairs}
    print("세 모델 쌍별 한낮 오차 상관 (각 DG 뒤): " + "; ".join(f"{k} " + ", ".join(f"{s} {f} {CORR[(s, f)][k]:.3f}" for f in JUDGE for s in RUN_SETS) + f" | 평균 {corr_m[k]:.3f}" for k in pairs))
    xp_m = float(np.mean(list(XP.values())))
    print("XGBoost+DG와 P3+DG 한낮 오차 상관: " + ", ".join(f"{s} {f} {XP[(s, f)]:.3f}" for f in JUDGE for s in RUN_SETS) + f" | 평균 {xp_m:.3f}")
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    print("분산 효과 (W_G2 + W_C + W_X) ÷ 3 − W_P4 (백만 원): " + ", ".join(f"{s} {f} {SPREAD[(s, f)] / M_:+.3f}" for f in JUDGE for s in RUN_SETS) + f" | 평균 {spread_v:+.3f}")
    screen_txt = ""
    if os.path.exists(SCREEN_JSON) and not testing:
        with open(SCREEN_JSON, encoding="utf-8") as fh:
            j = json.load(fh)
        screen_txt = f"1단계 예상 ΔW {j['expected_dw_m']:+.3f}M (x {j['x']:.4f}, ρ {j['rho']:.4f}), 실제 A {st['A']:+.3f}M"
        print(f"\n=== (참고) 1단계 예상과 실제 ===\n{screen_txt}")
    gain_txt = ""
    if os.path.exists(GAIN) and not testing:
        g = pd.read_csv(GAIN, encoding="utf-8-sig").sort_values("rank")
        gain_txt = "XGBoost total_gain 상위 10(fold3, S1 첫 시드): " + ", ".join(f"{x.feature} {x.share:.2f}%" for x in g.head(10).itertuples())
        print(f"\n=== (참고) 중요도 ===\n{gain_txt}")

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    if testing:
        sys.exit("[중단] 시험용 태그로는 로그를 쓰지 않음")
    names = [f"cv3p4:P4:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p4 또는 memo:XGBoost P4 판정 행이 이미 있음 → 추가 안 함")
    text0 = "[P4] (G2 발전소 합산 + CatBoost + XGBoost(G2 163열, 세트 시드 3개 중앙값)) ÷ 3, 결합 뒤 DG"
    log_experiment([(f"cv3p4:P4:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p4.py: 기준 P3+DG(cv3p3), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 S1 {ref['S1'] / M_:+.3f}M, S2 {ref['S2'] / M_:+.3f}M, 두 세트 평균 {ref_mean / M_:+.3f}M, "
            f"XGBoost 단독+DG ΔW P3+DG 대비 " + "/".join(f"{only_p3[f]:+.3f}" for f in JUDGE) + ", G2+DG 대비 " + "/".join(f"{only_g2[f]:+.3f}" for f in JUDGE)
            + ", 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + f", XGBoost·P3 {xp_m:.3f}, 분산 효과 평균 {spread_v:+.3f}M"
            + (f", {screen_txt}" if screen_txt else "") + (f", {nan_txt}" if nan_txt else "") + (f", {gain_txt}" if gain_txt else "") + ". "
            f"[P4-SUB] 제출 파일 생성 기준(리더보드 후보 + A ≤ {SUB_A_MAX}M) {'충족' if gate else '불충족'}, 2026-11-06 지시로 제출 파일은 만들지 않음. 가중치 1/3은 고정이다. "
            f"사전 확인 모두 통과, 동적 검사 실패·경고 없음. 규칙은 CLAUDE.md [P4] 2026-11-06 07:10 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p4 행 {len(names)}개와 {MEMO} 추가")


# ---------------------------------------------------------------- 실행
def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    if a.screen or a.stage2:
        if not a.no_other_training:
            sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
    if a.screen:
        exist = [p for p in (first_path(), repeat_path(), seed_path(SCREEN_SET, SCREEN_FOLD, 31337), seed_path(SCREEN_SET, SCREEN_FOLD, 1234), pred_path(TAG, SCREEN_SET, SCREEN_FOLD)) if os.path.exists(p)]
        if exist and not a.resume:
            sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train_screen(cfg, F, gen_raw, smp, a.resume)
        del F, gen_raw
        gc.collect()
        screen_report(par, mirror, cap, smp, smp_df, log, False)
        done("1단계 보고")
        return
    if a.screen_report:
        screen_report(par, mirror, cap, smp, smp_df, log, a.log, a.cand_tag)
        done("1단계 보고")
        return
    if a.stage2:
        if not a.approved:
            sys.exit("[중단] --approved 없음: 2단계 시작 승인 표시가 필요하다 (2026-11-06 사용자 지시로 미리 승인)")
        stage2_gate()
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train_stage2(cfg, F, gen_raw, smp)
        del F, gen_raw
        gc.collect()
    report(par, mirror, cap, smp, smp_df, log, a.log, a.cand_tag)
    done("2단계 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", action="store_true", help="1단계: 사전 확인 → 학습 → 문턱 판정")
    ap.add_argument("--screen-report", action="store_true", help="저장된 예측으로 1단계 보고만")
    ap.add_argument("--stage2", action="store_true", help="2단계: 1단계 통과 뒤에만")
    ap.add_argument("--approved", action="store_true", help="2단계 시작 승인 표시 (2026-11-06 사용자 지시로 미리 승인)")
    ap.add_argument("--report-only", action="store_true", help="저장된 예측으로 2단계 보고만")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 시드만 학습")
    ap.add_argument("--log", action="store_true", help="보고 뒤 experiment_log에 기록")
    ap.add_argument("--cand-tag", default=TAG, help="(시험용) 다른 저장 예측으로 보고 코드만 시험")
    ap.add_argument("--check-only", action="store_true", help="규칙·권역 표·버전·설정만 확인 (학습 없음)")
    a = ap.parse_args()
    if a.check_only:
        check_rule()
        check_store()
        print("검사 통과")
        return
    if a.cand_tag != TAG and (a.log or a.screen or a.stage2):
        sys.exit("시험용 태그로는 학습이나 --log를 쓸 수 없음")
    if not (a.screen or a.screen_report or a.stage2 or a.report_only):
        ap.error("--screen, --screen-report, --stage2, --report-only, --check-only 중 하나가 필요하다")
    real = a.cand_tag == TAG
    if real:                                         # 시험 실행은 실행 로그·상태 파일에 남기지 않는다
        sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
        status("시작 (" + ("1단계" if a.screen else "1단계 보고" if a.screen_report else "2단계" if a.stage2 else "2단계 보고") + (", 이어서" if a.resume else "") + ")")
    try:
        run(a)
    except SystemExit as e:
        if real and e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        if real:
            status(f"오류로 중단: {type(e).__name__}: {e}")
            with open(STATUS, "a", encoding="utf-8") as fh:
                fh.write(traceback.format_exc() + "\n")
        raise
    if real:
        status("완료")


if __name__ == "__main__":
    main()
