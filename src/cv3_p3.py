"""[P3-SCREEN]·[P3] CatBoost 1단계 선별과 G2 50:50 결합. 규칙: CLAUDE.md [P3-SCREEN]·[P3] (2026-11-05 19:56 실행 전 고정, 커밋 68e9389).
설계·계산 순서: 그 커밋의 docs/PLAN_p3_20261105.md. 피처는 G2 163열 그대로이고 학습기만 CatBoost 1.2.10으로 바꾼다. 기준은 G2+DG(cv3g2 저장 예측).

    python src/cv3_p3.py --screen --no-other-training            # 1단계: 사전 확인 → 시드 2024 → T1로 분기 → 재현성 → (3시드면 나머지 시드) → 문턱 판정 (experiment_log 기록 없음)
    python src/cv3_p3.py --screen --no-other-training --resume   # 저장된 시드는 읽어서 쓰고 남은 시드만 학습 (사전 확인은 다시 함)
    python src/cv3_p3.py --screen-report                         # 저장된 예측으로 1단계 보고만
    python src/cv3_p3.py --screen-report --log                   # 1단계 보고 + experiment_log 기록 (memo:CatBoost P3 선별 판정)
    python src/cv3_p3.py --stage2 --approved --no-other-training # 2단계: 1단계 통과와 사용자 승인 뒤에만. 사전 확인 → 남은 학습 → 보고
    python src/cv3_p3.py --report-only                           # 저장된 예측으로 2단계 보고만
    python src/cv3_p3.py --report-only --log                     # 2단계 보고 + experiment_log 기록 (cv3p3:P3:<세트>:<fold>, memo:CatBoost P3 판정)
    python src/cv3_p3.py --check-only                            # 규칙·권역 표·버전·설정만 확인 (학습 없음)
    python src/cv3_p3.py --screen-report --cand-tag E4csF1G5     # (시험용) 다른 저장 예측으로 보고 코드만 시험. 파일·로그를 쓰지 않는다

피처 생성 시각·원천 종류: 입력은 G2와 같다. 예보 열은 D-1 10·17시 발행, 태양 계산은 수식, 달력은 ts, G1·G2 열은 src/gfs_features.py(−665분), F1 열은 src/cv3_fx.py 머리말. 새 피처·새 외부 자료·다운로드는 없다.
학습은 pipeline.train_predict를 그대로 호출하고 그 안의 fit만 잠시 CatBoost로 바꾼다. 목표·가중치·학습 행·클립·야간 0은 같은 코드를 지난다. pipeline.py는 고치지 않는다.
설정: CB_PARAMS. 결과를 본 뒤 바꾸지 않는다. verbose는 진행 출력 간격일 뿐 값에 영향이 없다 (selftest로 확인).
catboost는 함수 안에서 불러온다. P3를 쓰지 않는 경로와 selftest가 catboost 없이도 돌아가게 하기 위해서다 (requirements.txt에는 2026-11-06부터 들어 있다).
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 사용자 확인으로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·권역 표 고정 확인, 다른 학습 없음, 버전(catboost 1.2.10, numpy 2.5.3, pandas 3.0.6, lightgbm 4.7.0), 설정값, 전원 연결, selftest 전체 일치, 기준 G2+DG W = 로그 1원 이내, GFS manifest.csv SHA256 일치,
  E4 시드 42 fold1 재현, 결측 위치가 설계와 같음, 누출 검사, 평가 구간 동적 검사(G2 설정, F1~F4). 경고(W1~W4)가 하나라도 있으면 보고하고 멈춘다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2cb_<세트>_<fold>.parquet·.json, cv3_seedpred_E4csF1G2cb_<세트>_<fold>_seed<시드>.parquet·.json, cv3_p3screen_first_2024.parquet·.json, cv3_p3screen_repeat_2024.parquet·.json,
  outputs/p3_fold_times.csv, outputs/p3_gain.csv, outputs/p3_screen.json, outputs/p3_status.txt, outputs/p3_availability_report.csv, outputs/p3_run.log. 제출 파일은 만들지 않는다.
"""
from __future__ import annotations
import argparse, datetime, gc, hashlib, json, math, os, re, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from scoring import settle
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, ensemble, fmt, load_saved, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, bundle_w, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_p2 import dg_apply
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_FEATS, G2_KINDS, G2_REGIONS, GFS_FEATS, GFS_KINDS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
TAG = "E4csF1G2cb"
BASE_TAG = "E4csF1G2"
RULE_KEY_SCREEN = "[P3-SCREEN] CatBoost 1단계 선별 (2026-11-05 19:56 실행 전 고정"
RULE_KEY = "[P3] CatBoost 결합 판정 (2026-11-05 19:56 실행 전 고정"
RULE_COMMIT = "68e9389"
MEMO_SCREEN = "memo:CatBoost P3 선별 판정"
MEMO = "memo:CatBoost P3 판정"
BLEND_WEIGHT = 0.5                   # 고정. 결과를 본 뒤 바꾸지 않는다 ([P3])
SUB_A_MAX = -1.2                     # [P3-SUB] 제출 파일 생성 기준 (백만 원). 결과를 보기 전에 사용자가 정했다
THRESH_M = -1.2                      # [P3-SCREEN] 문턱 (백만 원). 경계는 통과로 보지 않는다
T1_MAX_SEC = 40 * 60                 # [P3-SCREEN] 3시드 모드 상한. 40분 정각은 3시드
MODE3, MODE1 = "3시드", "1시드"
SCREEN_SET, SCREEN_FOLD, SCREEN_SEED = "S1", "fold3", 2024
N_G2 = 163
FEATS_SHA = "1223ec346516e30d495e4638a78602f9ebae3293f02e983460e8a9c06012684b"     # 입력 163열의 이름·순서 (P3 판정 저장본과 같음). 재현 경로가 저장본 대신 이 값과 비교한다
MID_HOURS = list(range(11, 16))
G2_LOGS = [f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE]
G2_MEAN_M = 131.899                  # 규칙의 "G2 4칸 평균 W 131.899M" (로그에서 다시 계산해 확인한다)
PINS = {"catboost": "1.2.10", "numpy": "2.5.3", "pandas": "3.0.6", "lightgbm": "4.7.0"}

CB_PARAMS = dict(loss_function="MAE", leaf_estimation_method="Exact", depth=8, iterations=1200, learning_rate=0.06,
                 bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8, thread_count=8, allow_writing_files=False)      # [P3-SCREEN] 고정
CB_VERBOSE = 100                     # 진행 출력 간격 (값에 영향 없음)
# 지정하지 않고 기본값을 쓰는 항목이 규칙·설계와 같은지 get_all_params로 확인한다
CB_RESOLVED = dict(CB_PARAMS, grow_policy="SymmetricTree", nan_mode="Min", l2_leaf_reg=3, border_count=254, task_type="CPU")
CB_RESOLVED.pop("allow_writing_files")

TIMES = f"{OUTD}/p3_fold_times.csv"
GAIN = f"{OUTD}/p3_gain.csv"
SCREEN_JSON = f"{OUTD}/p3_screen.json"
STATUS = f"{OUTD}/p3_status.txt"
AV_REPORT = f"{OUTD}/p3_availability_report.csv"
RUNLOG = f"{OUTD}/p3_run.log"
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
    return f"{P.PROC}/cv3_p3screen_first_{SCREEN_SEED}.parquet"


def repeat_path() -> str:
    return f"{P.PROC}/cv3_p3screen_repeat_{SCREEN_SEED}.parquet"


def seed_path(s: str, fold: str, seed: int) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}_seed{seed}.parquet"


def meta_path(parquet: str) -> str:
    return parquet[:-len(".parquet")] + ".json"


# ---------------------------------------------------------------- 수식 (판정에 쓰는 값은 이 함수들로만 계산한다)
def mode_of(t1_sec: float) -> str:
    """T1로만 정한다. 40분 정각은 3시드 모드."""
    return MODE3 if t1_sec <= T1_MAX_SEC else MODE1


def expected_reduction(x: float, rho: float) -> float:
    """예상 감소율 = 1 − √((1 + x² + 2ρx) ÷ 4). 두 오차를 크기 x와 1의 벡터로 본 L2 근사."""
    return 1.0 - math.sqrt((1.0 + x * x + 2.0 * rho * x) / 4.0)


def n_model_reduction(rho: float, n: int) -> float:
    """같은 크기 오차 n개를 상관 ρ로 평균했을 때의 감소율 (검산용). n = 2·x = 1이면 위 식과 같다."""
    return 1.0 - math.sqrt((1.0 + (n - 1) * rho) / n)


def expected_dw(x: float, rho: float, w_mean_m: float = G2_MEAN_M) -> float:
    """예상 ΔW (백만 원)."""
    return -expected_reduction(x, rho) * w_mean_m


def screen_pass(dw_m: float) -> bool:
    """예상 ΔW < −1.2M일 때만 통과. 경계는 통과로 보지 않는다."""
    return dw_m < THRESH_M


def blend(S: np.ndarray, C: np.ndarray) -> np.ndarray:
    """B = 0.5 × S + 0.5 × C. NaN이나 길이 차이는 코드 오류로 본다 (CatBoost 예측은 모든 행에 있다)."""
    S, C = np.asarray(S, dtype="float64"), np.asarray(C, dtype="float64")
    if S.shape != C.shape or np.isnan(S).any() or np.isnan(C).any():
        raise ValueError(f"결합 입력 이상: 모양 {S.shape}, {C.shape}, NaN {int(np.isnan(S).sum())}, {int(np.isnan(C).sum())}")
    return BLEND_WEIGHT * S + (1.0 - BLEND_WEIGHT) * C


def mid_mask(ts: pd.Series) -> np.ndarray:
    return np.isin(pd.DatetimeIndex(ts).hour.to_numpy(), MID_HOURS)


def rho_mid(fc_cb: np.ndarray, fc_g2: np.ndarray, actual: np.ndarray, ts: pd.Series) -> float:
    """ts의 시 11~15 행에서 두 예측 오차(예측 − 실적)의 피어슨 상관 (cv3_p1.pair_stats와 같은 정의)."""
    m = mid_mask(ts)
    return float(np.corrcoef((fc_cb - actual)[m], (fc_g2 - actual)[m])[0, 1])


def size_mid(fc_cb: np.ndarray, fc_g2: np.ndarray, ts: pd.Series) -> float:
    """ts의 시 11~15 행의 |차이| 평균 ÷ G2 평균 (cv3_p1.pair_stats와 같은 정의)."""
    m = mid_mask(ts)
    return float(np.abs(fc_cb[m] - fc_g2[m]).mean() / fc_g2[m].mean())


def sub_gate(final: str, a_m: float) -> bool:
    """[P3-SUB] 제출 파일 생성 기준: 최종 판정이 리더보드 후보이고 A ≤ −1.2M (사용자 승인은 별도)."""
    return final == CAP_TIER and a_m <= SUB_A_MAX


def gate_from_log(log: pd.DataFrame) -> tuple[bool, str]:
    """experiment_log의 P3 판정 기록으로 [P3-SUB] 생성 기준을 확인한다. 반환 (통과 여부, 설명). 기록이 없으면 통과 아님."""
    memo = log.loc[log.experiment == MEMO, "change"]
    if memo.empty:
        return False, f"{MEMO} 행 없음"
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    names = [(f"cv3p3:P3:{s}:{f}", f"cv3g2:G2:{s}:{f}") for s in RUN_SETS for f in JUDGE]
    miss = [n for pair in names for n in pair if n not in W.index]
    if miss:
        return False, f"로그 행 없음 {miss}"
    a_m = float(np.mean([W[c] - W[b] for c, b in names])) / M_
    m = re.search(r"최종 ([^.]+?)\.", str(memo.iloc[-1]))
    final = m.group(1) if m else "(판정 문구 없음)"
    return sub_gate(final, a_m), f"최종 {final}, A {a_m:+.3f}M, 기준: {CAP_TIER} + A ≤ {SUB_A_MAX}M"


def g2_mean_w(log: pd.DataFrame) -> float:
    """G2 4칸 평균 W (백만 원, 로그). 규칙의 131.899M과 소수 셋째 자리까지 같아야 한다."""
    v = []
    for n in G2_LOGS:
        rows = log.loc[log.experiment == n, "val_W"]
        if rows.empty:
            sys.exit(f"[사전 확인 실패] 로그 행 없음 {n}")
        v.append(float(rows.iloc[-1]))
    m = float(np.mean(v)) / M_
    if round(m, 3) != G2_MEAN_M:
        sys.exit(f"[사전 확인 실패] G2 4칸 평균 W {m:.3f}M ≠ 규칙 {G2_MEAN_M}M")
    return m


# ---------------------------------------------------------------- catboost
def load_catboost():
    try:
        import catboost
    except ImportError as e:
        sys.exit(f"[사전 확인 실패] catboost를 불러올 수 없음 ({e}). docs/REPRODUCE.md 1장 둘째 표의 버전을 설치한다")
    return catboost


def rule_text() -> str:
    """CB_PARAMS로 만든 규칙 문구. CLAUDE.md [P3-SCREEN]에 그대로 있어야 한다."""
    c = CB_PARAMS
    return (f"CatBoost {PINS['catboost']} 설정: loss_function {c['loss_function']}, leaf_estimation_method {c['leaf_estimation_method']}, "
            f"grow_policy {CB_RESOLVED['grow_policy']}(기본), depth {c['depth']}, iterations {c['iterations']}, learning_rate {c['learning_rate']}, "
            f"bootstrap_type {c['bootstrap_type']}·subsample {c['subsample']}, rsm {c['rsm']}, nan_mode {CB_RESOLVED['nan_mode']}(기본, LightGBM과 결측 처리가 다름), "
            f"thread_count {c['thread_count']}, random_seed는 시드 값, allow_writing_files {c['allow_writing_files']}, 나머지 기본값.")


def model_params(m) -> dict:
    """학습된 모델의 실제 설정. get_all_params에는 thread_count가 없어 따로 읽는다."""
    return {**m.get_all_params(), "thread_count": m.get_param("thread_count")}


def resolved_problems(all_params: dict, want: dict = CB_RESOLVED) -> list[str]:
    """model_params 값이 설정과 다른 항목. 실수값은 float32로 저장되므로 허용 오차를 둔다."""
    bad = []
    for k, v in want.items():
        got = all_params.get(k)
        same = (isinstance(v, float) and got is not None and abs(float(got) - v) < 1e-6) or got == v
        if not same:
            bad.append(f"{k}: {got} ≠ {v}")
    return bad


def check_versions(get=None) -> str:
    """고정한 버전과 다르면 멈춘다."""
    if get is None:
        import importlib.metadata as md
        get = md.version
    now = {k: get(k) for k in PINS}
    bad = {k: v for k, v in now.items() if v != PINS[k]}
    if bad:
        sys.exit(f"[사전 확인 실패] 패키지 버전이 규칙과 다름: {bad}, 규칙 {PINS}")
    return ", ".join(f"{k} {v}" for k, v in now.items())


def check_settings() -> str:
    """기본값으로 두는 항목까지 설정이 규칙과 같은지 작은 합성 데이터로 확인한다 (학습 2회)."""
    cb = load_catboost()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"]).astype("float32")
    y = X.a.to_numpy() + rng.normal(scale=0.1, size=200)
    m = cb.CatBoostRegressor(**{**CB_PARAMS, "iterations": 2, "random_seed": 1, "verbose": False}).fit(X, y)
    bad = resolved_problems(model_params(m), {**CB_RESOLVED, "iterations": 2})
    if bad:
        sys.exit(f"[사전 확인 실패] CatBoost 설정이 규칙과 다름: {bad}")
    return ", ".join(f"{k}={v}" for k, v in CB_RESOLVED.items())


def cb_fit(X, y, w, seed: int, iterations: int | None = None, thread_count: int | None = None):
    """CatBoost 학습. iterations는 selftest 전용, thread_count는 [P3-THREAD] 점검 전용이다 (실제 경로에서는 넘기지 않는다)."""
    cb = load_catboost()
    over = {k: v for k, v in (("iterations", iterations), ("thread_count", thread_count)) if v is not None}
    m = cb.CatBoostRegressor(**{**CB_PARAMS, **over, "random_seed": seed, "verbose": CB_VERBOSE})
    m.fit(X, np.asarray(y, dtype="float64"), sample_weight=w)
    return m


def train_predict_cb(cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, fit_fn=None) -> tuple:
    """pipeline.train_predict를 그대로 호출하고 그 안의 fit만 바꾼다. 목표·가중치·학습 행·클립·야간 0·누출 검사는 같은 코드다.
    반환 (예측, 모델, 피처, {"fit": 초, "predict": 초}). fit_fn(X, y, w, seed)는 selftest 전용."""
    fit_fn = cb_fit if fit_fn is None else fit_fn
    timer = {"fit": 0.0, "predict": 0.0}

    class Timed:
        def __init__(self, m):
            self.m = m

        def predict(self, X):
            t0 = time.time()
            p = self.m.predict(X)
            timer["predict"] += time.time() - t0
            return p

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=None):
        if objective != "l1":
            raise ValueError(f"목적함수가 L1이 아님: {objective}")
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
    return p, models[0].m, feats, timer


def run_seed(cfg: dict, seed: int, F: dict, gen_raw: pd.DataFrame, start, end, smp: pd.Series, fit_fn=None) -> tuple:
    """fold 하나, 시드 하나. cv3_seedsets.run_fold와 같은 행·같은 저장 형식(site_id, ts, energy, kwh_<시드>, 야간·미예측 행은 0)."""
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    day = PR[17][["site_id", "ts"]].copy()
    col = f"kwh_{seed}"
    p, m, feats, timer = train_predict_cb(cfg, F, PR, tr_mask, smp, seed, fit_fn=fit_fn)
    day[col] = p
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = va.merge(day, on=["site_id", "ts"], how="left")
    va[[col]] = va[[col]].fillna(0.0)
    return va[["site_id", "ts", "energy", col]], m, feats, timer, int(tr_mask.sum())


def feats_sha(feats: list[str]) -> str:
    return hashlib.sha256("\n".join(feats).encode("utf-8")).hexdigest()


def meta_now(feats: list[str]) -> dict:
    """재사용 판단에 쓰는 현재 값."""
    return {"catboost": PINS["catboost"], "params": dict(CB_PARAMS), "n_feats": len(feats), "feats_sha": feats_sha(feats)}


def reuse_problems(saved: dict, now: dict) -> list[str]:
    """저장본의 설정이 현재와 다른 항목. 하나라도 있으면 재사용하지 않고 멈춘다."""
    return [f"{k}: 저장 {saved.get(k)} ≠ 현재 {v}" for k, v in now.items() if saved.get(k) != v]


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repro_result(a: str, b: str, col: str) -> tuple[str, str]:
    """두 저장 예측 비교. 반환 ("같음"|"값 다름"|"파일만 다름", 설명)."""
    x, y = pd.read_parquet(a, columns=[col]), pd.read_parquet(b, columns=[col])
    xb, yb = x[col].to_numpy(dtype="float64").tobytes(), y[col].to_numpy(dtype="float64").tobytes()
    sa, sb = file_sha(a), file_sha(b)
    vals = f"값 배열 SHA256 {hashlib.sha256(xb).hexdigest()[:16]} / {hashlib.sha256(yb).hexdigest()[:16]}"
    files = f"파일 SHA256 {sa[:16]} / {sb[:16]}"
    if xb != yb:
        n = int((x[col].to_numpy(dtype="float64") != y[col].to_numpy(dtype="float64")).sum())
        return "값 다름", f"{vals}, {files}, 다른 행 {n:,}개"
    if sa != sb:
        return "파일만 다름", f"{vals}, {files}"
    return "같음", f"{vals}, {files}"


def stop_on_repro(state: str, detail: str) -> None:
    if state == "같음":
        return
    if state == "파일만 다름":
        sys.exit(f"[멈춤] 재현성: 값 배열은 같고 파일만 다름. 사용자에게 묻는다. {detail}")
    sys.exit(f"[멈춤] 재현성: 같은 설정 2회 학습의 값이 다름. 학습을 더 하지 않고 보고한다. {detail}")


def gain_table(model, feats: list[str]) -> pd.DataFrame:
    """CatBoost 기본 중요도(PredictionValuesChange, 합 100)."""
    if list(model.feature_names_) != list(feats):
        raise ValueError("모델의 피처 이름이 입력과 다름")
    g = np.asarray(model.get_feature_importance(), dtype="float64")
    t = pd.DataFrame({"feature": feats, "gain": g, "share": g / g.sum() * 100})
    t["rank"] = t.gain.rank(ascending=False, method="min").astype(int)
    return t


def bundle_seed(raw: pd.DataFrame, col: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """시드 하나의 저장 예측 → 묶음 합 × DG. 형식은 cv3_fx.bundle_w와 같다 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W)."""
    x = raw[["site_id", "ts", "energy"]].assign(kwh=raw[col].to_numpy(dtype="float64"))
    x = x.assign(group=x.site_id.map(mirror), cap=x.site_id.map(cap))
    g = x.groupby(["group", "ts"], as_index=False).agg(actual=("energy", "sum"), forecast=("kwh", "sum"), cap=("cap", "sum"))
    g["d"] = P.target_date(g.ts).to_numpy()
    g["hour"] = g.ts.dt.hour
    s_, tb, _ = par[f]
    fc = dg_apply(g.forecast.to_numpy(dtype="float64"), s_, years(g.ts), tb)
    return g, fc, settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(g, fc, smp)


# ---------------------------------------------------------------- 사전 확인
def g2_cfg_plan() -> dict:
    base = fx_make_cfg({f: -420 for f in FX_FEATS})
    return {**base, "extra": list(base["extra"]) + GFS_FEATS + G2_FEATS, "extra_src": {**base["extra_src"], **{k: GFS_SRC_MIN for k in GFS_FEATS + G2_FEATS}},
            "extra_kind": {**base["extra_kind"], **GFS_KINDS, **G2_KINDS}}


def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in (RULE_KEY_SCREEN, RULE_KEY):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md에 규칙이 없음: {key}")
    if rule_text() not in text:
        sys.exit(f"[사전 확인 실패] CatBoost 설정이 CLAUDE.md [P3-SCREEN] 문구와 다름: {rule_text()}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    check_core()


def check_core() -> None:
    """git·CLAUDE.md·저장본 없이 되는 확인. run_all 재현 경로(make_p3_submission --repro)도 이것을 쓴다."""
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(g2_cfg_plan())
    if len(f) != N_G2 or feats_sha(f) != FEATS_SHA or BLEND_WEIGHT != 0.5 or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]:
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 비율 {BLEND_WEIGHT}, 시드 {SETS}")
    done(f"규칙·권역 표 확인: 피처 {len(f)}개, 비율 {BLEND_WEIGHT}, 시드 S1 {SETS['S1']}·S2 {SETS['S2']}, CatBoost 설정이 규칙 문구와 같음")
    done(f"버전: {check_versions()}")
    done(f"CatBoost 설정 확인 (기본값 포함): {check_settings()}")


def check_store() -> None:
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(BASE_TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(BASE_TAG, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 G2 예측 없음: {miss}")
    W, names = {}, {}
    for s in RUN_SETS:
        for f in JUDGE:
            W[(s, f)] = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)[2]["W"]
            names[(s, f)] = f"cv3g2:G2:{s}:{f}"
    check_log(W, names, log, "기준 G2+DG")
    # 1시드 모드 코드가 bundle_w와 같은 값을 내는지: 세트 중앙값을 시드 하나처럼 넣어 본다
    raw = ensemble(load_saved(BASE_TAG, SCREEN_SET, SCREEN_FOLD), SETS[SCREEN_SET])
    w1 = bundle_seed(raw, "kwh", SCREEN_FOLD, par, mirror, cap, smp, smp_df)[2]["W"]
    if abs(w1 - W[(SCREEN_SET, SCREEN_FOLD)]) >= 1.0:
        sys.exit(f"[사전 확인 실패] bundle_seed가 bundle_w와 다름 (차이 {w1 - W[(SCREEN_SET, SCREEN_FOLD)]:+,.3f}원)")
    done(f"기준 G2+DG W = 로그 cv3g2 4개 (1원 이내), 4칸 평균 {g2_mean_w(log):.3f}M, 시드 하나 계산 코드도 같은 값")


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
    if len(P.feats_for(cfg)) != N_G2:
        sys.exit("[사전 확인 실패] G2 피처 수가 다름")
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="P3 사전 확인")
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
    """시드 하나 학습 → 예측·설정 저장. 저장 뒤 시간을 기록한다. 반환 T(학습+예측 초, 프레임 준비 제외)."""
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    _, start, end = next(x for x in FOLDS if x[0] == fold)
    tw, p0 = time.time(), power_str()
    print(f"  학습 시작: {s} {fold} 시드 {seed} ({run_label}) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    va, m, feats, timer, n = run_seed(cfg, seed, F, gen_raw, start, end, smp)
    resolved = model_params(m)
    bad = resolved_problems(resolved, {**CB_RESOLVED, "random_seed": seed})
    if bad:
        sys.exit(f"[중단] 학습된 모델의 설정이 규칙과 다름: {bad}")
    va.to_parquet(path, index=False)
    t = timer["fit"] + timer["predict"]
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump({**meta_now(feats), "seed": seed, "resolved": resolved, "t_sec": round(t, 1)}, fh, ensure_ascii=False, indent=1, default=str)
    if keep_gain and not os.path.exists(GAIN):
        gain_table(m, feats).to_csv(GAIN, index=False, encoding="utf-8-sig")
    sec, p1 = time.time() - tw, power_str()
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": fold, "seed": seed, "run": run_label, "train_rows": n,
                       "fit_sec": round(timer["fit"], 1), "predict_sec": round(timer["predict"], 1), "t_sec": round(t, 1), "wall_sec": round(sec, 1),
                       "power_start": p0, "power_end": p1})
    done(f"{s} {fold} 시드 {seed} ({run_label}) 저장: 학습+예측 {fmt(t)} (학습 {fmt(timer['fit'])}, 예측 {fmt(timer['predict'])}), 전체 {fmt(sec)}, 학습 {n:,}행, 전원 {p0}→{p1}")
    del va, m
    gc.collect()
    return t


def t1_from_times() -> float:
    """저장된 첫 학습의 T1. 재개할 때 분기를 그대로 잇기 위해 파일에서 읽는다."""
    t = pd.read_csv(TIMES, encoding="utf-8-sig")
    x = t[(t.run == "first") & (t.seed == SCREEN_SEED)]
    if len(x) != 1:
        sys.exit(f"[중단] {TIMES}에 시드 {SCREEN_SEED} 첫 학습 시간이 {len(x)}행 있음")
    return float(x.t_sec.iloc[0])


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
    out.to_parquet(pred_path(TAG, s, f), index=False)
    with open(meta_path(pred_path(TAG, s, f)), "w", encoding="utf-8") as fh:
        json.dump({**now, "seeds": SETS[s], "resolved": {str(sd): m["resolved"] for sd, m in metas.items()}}, fh, ensure_ascii=False, indent=1, default=str)
    done(f"{s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def train_screen(cfg, F, gen_raw, smp, resume: bool) -> None:
    """1단계 학습 순서: 시드 2024 → T1로 분기 → 시드 2024 재학습과 재현성 → (3시드면) 나머지 시드. 결과값을 보지 않고 시간만으로 정한다."""
    stop = start_watchdog(check=power_ok, note=False)
    s, f, sd = SCREEN_SET, SCREEN_FOLD, SCREEN_SEED
    if os.path.exists(first_path()) and resume:
        t1 = t1_from_times()
        print(f"  시드 {sd} 첫 학습: 저장본 사용", flush=True)
    else:
        t1 = train_seed(cfg, F, gen_raw, smp, s, f, sd, first_path(), "first", keep_gain=True)
    mode = mode_of(t1)
    print(f"\n[T1] {t1:.1f}초 ({fmt(t1)}), 기준 {T1_MAX_SEC}초 → {mode} 모드 (시간으로만 분기)\n", flush=True)
    status(f"T1 {t1:.1f}초 → {mode} 모드")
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
    if mode == MODE3:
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
    """남은 칸만 학습한다. 3시드 모드였다면 fold3·S1은 저장본과 설정이 현재와 같을 때만 재사용하고, 다르면 멈춘다. 1시드 모드의 학습은 세트 파일이 없어 재사용되지 않는다."""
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


# ---------------------------------------------------------------- 1단계 보고
def screen_measure(gb, fb, rb, gc_, fc, rc, w_mean_m: float) -> dict:
    if not (gb[["group", "ts"]].equals(gc_[["group", "ts"]]) and np.array_equal(gb.actual, gc_.actual)):
        sys.exit("[중단] CatBoost·G2 묶음 행이 다름")
    a = gb.actual.to_numpy(dtype="float64")
    x = rc["W"] / rb["W"]
    rho = rho_mid(fc, fb, a, gb.ts)
    red = expected_reduction(x, rho)
    dw = expected_dw(x, rho, w_mean_m)
    return {"W_cb": float(rc["W"]), "W_g2": float(rb["W"]), "x": x, "rho": rho, "reduction": red, "expected_dw_m": dw, "threshold_m": THRESH_M, "passed": screen_pass(dw),
            "size_mid": size_mid(fc, fb, gb.ts), "w_mean_m": w_mean_m}


def screen_report(par, mirror, cap, smp, smp_df, log, write_log: bool, cand_tag: str = TAG, test_mode: str | None = None) -> None:
    pd.set_option("display.width", 220)
    s, f, sd = SCREEN_SET, SCREEN_FOLD, SCREEN_SEED
    testing = cand_tag != TAG
    w_mean = g2_mean_w(log)
    if testing:
        mode, t1 = test_mode or MODE3, float("nan")
    else:
        t1 = t1_from_times()
        mode = mode_of(t1)
    state, detail = ("시험", "시험 실행") if testing else repro_result(first_path(), repeat_path(), f"kwh_{sd}")
    if mode == MODE3:
        gb, fb, rb, _ = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)
        gc_, fc, rc, _ = bundle_w(s, f, cand_tag, par, mirror, cap, smp, smp_df)
        check_log({(s, f): rb["W"]}, {(s, f): f"cv3g2:G2:{s}:{f}"}, log, "기준 G2+DG")
    else:
        rawb = load_saved(BASE_TAG, s, f)
        rawc = load_saved(cand_tag, s, f) if testing else pd.read_parquet(first_path())
        gb, fb, rb, _ = bundle_seed(rawb, f"kwh_{sd}", f, par, mirror, cap, smp, smp_df)
        gc_, fc, rc, _ = bundle_seed(rawc, f"kwh_{sd}", f, par, mirror, cap, smp, smp_df)
    res = screen_measure(gb, fb, rb, gc_, fc, rc, w_mean)

    print(f"\n=== [P3-SCREEN] 1단계 결과 ({mode} 모드, fold3·S1" + (f", 시험: 후보 {cand_tag}" if testing else "") + ") ===")
    print(f"T1 = {t1:.1f}초 ({fmt(t1) if t1 == t1 else 'NA'}), 기준 {T1_MAX_SEC}초")
    print(f"재현성: {state} ({detail})")
    print(f"W_cb (CatBoost DG 뒤) = {res['W_cb']:,.0f}원, W_G2 (G2 DG 뒤) = {res['W_g2']:,.0f}원, ΔW = {res['W_cb'] - res['W_g2']:+,.0f}원")
    print(f"x = W_cb ÷ W_G2 = {res['x']:.4f}")
    print(f"ρ (ts 11~15 오차 상관) = {res['rho']:.4f}")
    print(f"예상 감소율 = 1 − √((1 + x² + 2ρx) ÷ 4) = {res['reduction'] * 100:+.4f}%")
    print(f"예상 ΔW = −감소율 × {res['w_mean_m']:.3f}M = {res['expected_dw_m']:+.3f}M | 문턱 {THRESH_M}M (경계는 불통과) → {'통과' if res['passed'] else '불통과'}")
    if mode == MODE1:
        print("주의: 1시드 모드는 두 예측 모두 시드 잡음을 가져 ρ가 낙관적(낮게)으로 나올 수 있다.")
    print("\n--- 참고 (판정에 안 씀) ---")
    print(f"ts 11~15 예측 차이 크기 |차이| 평균 ÷ G2+DG 평균 = {res['size_mid'] * 100:.3f}%")
    wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
    a = gb.actual.to_numpy(dtype="float64")
    h = gb.ts.dt.hour.to_numpy()
    rows = []
    for lab, hrs in BANDS:
        m = np.isin(h, hrs)
        wc, wb = float((wt * np.abs(fc - a))[m].sum()), float((wt * np.abs(fb - a))[m].sum())
        rows.append({"시간대(ts 시)": lab, "CatBoost W (백만 원)": f"{wc / M_:.3f}", "G2 W (백만 원)": f"{wb / M_:.3f}", "ΔW": f"{(wc - wb) / M_:+.3f}"})
    print("시간대별 W:\n" + pd.DataFrame(rows).to_string(index=False))
    gain_txt = ""
    if os.path.exists(GAIN) and not testing:
        g = pd.read_csv(GAIN, encoding="utf-8-sig").sort_values("rank")
        gain_txt = "CatBoost 중요도 상위 10: " + ", ".join(f"{x.feature} {x.share:.2f}%" for x in g.head(10).itertuples())
        print(gain_txt)
    p1, p2 = n_model_reduction(0.991, 4), expected_reduction(1.108, 0.90)
    print(f"식 검산: P1(4모델, ρ 0.991) 예상 {-p1 * w_mean:+.2f}M, 실제 −0.446M | P2(2모델, ρ 0.90, x 1.108) 예상 {-p2 * w_mean:+.2f}M, 실제 +1.786M")
    if os.path.exists(TIMES) and not testing:
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("학습 시간:\n" + t[["finished_at", "seed", "run", "train_rows", "fit_sec", "predict_sec", "t_sec", "wall_sec", "power_start", "power_end"]].to_string(index=False))
    if testing:
        print("\n(시험 실행: 파일·로그를 쓰지 않음)")
        return
    out = {"mode": mode, "t1_sec": t1, "repro": state, "repro_detail": detail, **res, "rule_commit": RULE_COMMIT}
    with open(SCREEN_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"\n{SCREEN_JSON} 저장")
    if not res["passed"]:
        print("[P3-SCREEN] 문턱 불통과: P3를 닫고 기록만 남긴다. 설정을 바꿔 다시 시도하지 않는다")
    else:
        print("[P3-SCREEN] 문턱 통과: 2단계는 사용자 승인 뒤에만 시작한다")
    if not write_log:
        print("(experiment_log 기록 안 함)")
        return
    if log.experiment.eq(MEMO_SCREEN).any():
        sys.exit(f"[중단] experiment_log에 {MEMO_SCREEN} 행이 이미 있음 → 추가 안 함")
    memo = (f"[P3-SCREEN] CatBoost 1단계 선별, src/cv3_p3.py: fold3·S1, {mode} 모드(T1 {t1:.1f}초), 재현성 {state}. W_cb {res['W_cb']:,.0f}원, W_G2 {res['W_g2']:,.0f}원, x {res['x']:.4f}, ρ {res['rho']:.4f}, "
            f"예상 감소율 {res['reduction'] * 100:+.4f}%, 예상 ΔW {res['expected_dw_m']:+.3f}M, 문턱 {THRESH_M}M → {'통과' if res['passed'] else '불통과'}. "
            f"참고(판정에 안 씀) 한낮 예측 차이 크기 {res['size_mid'] * 100:.3f}%" + (f", {gain_txt}" if gain_txt else "") + ". "
            f"규칙은 CLAUDE.md [P3-SCREEN] 2026-11-05 19:56 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO_SCREEN, memo, "NA", "NA", "NA", "NA")])
    print(f"experiment_log에 {MEMO_SCREEN} 추가")


# ---------------------------------------------------------------- 2단계 보고
def bundle_w_p3(st: str, f: str, par: dict, mirror, cap, smp, smp_df, cand_tag: str = TAG) -> tuple:
    """(1) S·C 묶음 합 → (2) 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, C 묶음 합). 앞 넷의 형식은 cv3_fx.bundle_w와 같다."""
    gs = bundles(st, f, mirror, cap, tag=BASE_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=cand_tag)
    if not (gs[["group", "ts"]].equals(gc_[["group", "ts"]]) and np.array_equal(gs.actual, gc_.actual)):
        sys.exit("[중단] G2·CatBoost 묶음 행이 다름")
    C = gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(blend(gs.forecast.to_numpy(dtype="float64"), C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), C


def report(par, mirror, cap, smp, smp_df, log, write_log: bool, cand_tag: str = TAG) -> None:
    pd.set_option("display.width", 220)
    testing = cand_tag != TAG
    W, D, RES, BD, ONLY, CORR, SPREAD = {}, {}, {}, {}, {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            gb, fb, rb, db = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc, C = bundle_w_p3(s, f, par, mirror, cap, smp, smp_df, cand_tag)
            if not (gb[["group", "ts"]].equals(gc_[["group", "ts"]]) and np.array_equal(gb.actual, gc_.actual)):
                sys.exit("[중단] 후보·기준 묶음 행이 다름")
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
            s_, tb, _ = par[f]
            fo = dg_apply(C, s_, years(gb.ts), tb)
            ONLY[(s, f)] = settle(gb[["group", "ts", "actual"]].assign(forecast=fo), smp_df)["W"]
            CORR[(s, f)] = rho_mid(fo, fb, a, gb.ts)
            SPREAD[(s, f)] = 0.5 * (rb["W"] + ONLY[(s, f)]) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 G2+DG W (원)": f"{rb['W']:,.0f}", "P3+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 G2+DG")
    print(f"\n후보 CatBoost 저장 예측: {cand_tag} | 기준 G2+DG W = 로그 cv3g2 (1원 이내)")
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
    print("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 G2+DG) ===")
    print(f"A = {st['A']:+.3f} 백만 원")
    print(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P3-LB]를 따름). 차이 없음(유지)이나 기각이면 제출하지 않음")
    gate = sub_gate(final, st["A"])
    print(f"[P3-SUB] 제출 파일 생성 기준 (리더보드 후보 + A ≤ {SUB_A_MAX}M): " + ("충족 → 생성 여부는 사용자 승인" if gate else "불충족 → 제출 파일을 만들지 않음"))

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
    if os.path.exists(TIMES) and not testing:
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("\n=== (참고) 학습 시간 ===\n" + t.to_string(index=False))
        print(f"학습+예측 합 {fmt(t.t_sec.sum())}, 전체 합 {fmt(t.wall_sec.sum())}")
    print("\n=== (참고) CatBoost 단독 + DG, 4칸 ===")
    orows = [{"세트": s, "fold": f, "CatBoost+DG W (원)": f"{ONLY[(s, f)]:,.0f}", "G2+DG W (원)": f"{W[('base', s, f)]:,.0f}",
              "ΔW (원)": f"{ONLY[(s, f)] - W[('base', s, f)]:+,.0f}", "ΔW ÷ 기준 %": f"{(ONLY[(s, f)] - W[('base', s, f)]) / W[('base', s, f)] * 100:+.3f}",
              "x": f"{ONLY[(s, f)] / W[('base', s, f)]:.4f}", "한낮 오차 상관": f"{CORR[(s, f)]:.4f}", "분산 효과 (백만 원)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    print(pd.DataFrame(orows).to_string(index=False))
    only = {f: float(np.mean([ONLY[(s, f)] - W[("base", s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    print("G2+DG 대비 ΔW (두 세트 평균, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in only.items()) + f" | 평균 {np.mean(list(only.values())):+.3f}")
    corr_v = float(np.mean(list(CORR.values())))
    print("ts 11~15 S 오차와 C 오차의 상관: " + ", ".join(f"{s} {f} {CORR[(s, f)]:.3f}" for f in JUDGE for s in RUN_SETS) + f" | 평균 {corr_v:.3f}")
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    print("분산 효과 0.5 × (W_S + W_C) − W_B (백만 원): " + ", ".join(f"{s} {f} {SPREAD[(s, f)] / M_:+.3f}" for f in JUDGE for s in RUN_SETS) + f" | 평균 {spread_v:+.3f}")
    screen_txt = ""
    if os.path.exists(SCREEN_JSON) and not testing:
        with open(SCREEN_JSON, encoding="utf-8") as fh:
            j = json.load(fh)
        screen_txt = f"1단계 예상 ΔW {j['expected_dw_m']:+.3f}M (x {j['x']:.4f}, ρ {j['rho']:.4f}, {j['mode']} 모드), 실제 A {st['A']:+.3f}M"
        print(f"\n=== (참고) 1단계 예상과 실제 ===\n{screen_txt}")
    gain_txt = ""
    if os.path.exists(GAIN) and not testing:
        g = pd.read_csv(GAIN, encoding="utf-8-sig").sort_values("rank")
        gain_txt = "CatBoost 중요도 상위 10(fold3, S1 첫 시드): " + ", ".join(f"{x.feature} {x.share:.2f}%" for x in g.head(10).itertuples())
        print(f"\n=== (참고) 중요도 ===\n{gain_txt}")

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    if testing:
        sys.exit("[중단] 시험용 태그로는 로그를 쓰지 않음")
    names = [f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p3 또는 memo:CatBoost P3 판정 행이 이미 있음 → 추가 안 함")
    text0 = "[P3] 0.5 × G2 발전소 합산 + 0.5 × CatBoost(G2 163열, 세트 시드 3개 중앙값), 결합 뒤 DG"
    log_experiment([(f"cv3p3:P3:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p3.py: 기준 G2+DG(cv3g2), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 S1 {ref['S1'] / M_:+.3f}M, S2 {ref['S2'] / M_:+.3f}M, 두 세트 평균 {ref_mean / M_:+.3f}M, "
            f"CatBoost 단독+DG ΔW " + "/".join(f"{only[f]:+.3f}" for f in JUDGE) + f", S·C 오차 상관 평균 {corr_v:.3f}, 분산 효과 평균 {spread_v:+.3f}M" + (f", {screen_txt}" if screen_txt else "") + (f", {gain_txt}" if gain_txt else "") + ". "
            f"[P3-SUB] 제출 파일 생성 기준(리더보드 후보 + A ≤ {SUB_A_MAX}M) {'충족' if gate else '불충족'}. 비율 50:50은 고정이다. 사전 확인 모두 통과, 동적 검사 실패·경고 없음. "
            f"규칙은 CLAUDE.md [P3] 2026-11-05 19:56 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p3 행 {len(names)}개와 {MEMO} 추가")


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
        screen_report(par, mirror, cap, smp, smp_df, log, a.log, a.cand_tag, a.test_mode)
        done("1단계 보고")
        return
    if a.stage2:
        if not a.approved:
            sys.exit("[중단] --approved 없음: 2단계는 1단계 보고 뒤 사용자 승인을 받아 시작한다")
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
    ap.add_argument("--stage2", action="store_true", help="2단계: 1단계 통과와 사용자 승인 뒤에만")
    ap.add_argument("--approved", action="store_true", help="1단계 보고 뒤 사용자가 2단계 시작을 승인했다는 표시")
    ap.add_argument("--report-only", action="store_true", help="저장된 예측으로 2단계 보고만")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 시드만 학습")
    ap.add_argument("--log", action="store_true", help="보고 뒤 experiment_log에 기록")
    ap.add_argument("--cand-tag", default=TAG, help="(시험용) 다른 저장 예측으로 보고 코드만 시험")
    ap.add_argument("--test-mode", default=None, choices=[MODE3, MODE1], help="(시험용) --cand-tag와 함께 1단계 비교 단위 지정")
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
