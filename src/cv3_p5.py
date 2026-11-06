"""[P5-SELECT]·[P5] P3의 CatBoost 설정 조정: fold1에서 설정 하나를 고르고 fold2·3에서 판정한다.
규칙: CLAUDE.md [P5-SELECT]·[P5] (2026-11-06 11:55 실행 전 고정, 커밋 57d0a8b). 설계·계산 순서: 그 커밋의 docs/PLAN_p5_20261106.md.
피처는 G2 163열 그대로이고, P3의 50:50 결합에서 CatBoost 설정만 바꾼다. 기준은 P3+DG(cv3p3 저장 예측).

    python src/cv3_p5.py --select --no-other-training             # 1단계: 사전 확인 → G2 fold1 → fold1 CatBoost 7설정 × 시드 3개 → 선택·문턱 (experiment_log 기록 없음)
    python src/cv3_p5.py --select --no-other-training --resume    # 저장된 시드는 읽어서 쓰고 남은 시드만 학습 (사전 확인은 다시 함)
    python src/cv3_p5.py --select-report                          # 저장된 예측으로 1단계 보고만
    python src/cv3_p5.py --select-report --log                    # 1단계 보고 + experiment_log 기록 (memo:CatBoost 설정 P5 선택)
    python src/cv3_p5.py --stage2 --approved --no-other-training  # 2단계: 1단계 통과 뒤에만 (시작 승인은 2026-11-06 사용자 지시로 미리 받음)
    python src/cv3_p5.py --report-only                            # 저장된 예측으로 2단계 보고만
    python src/cv3_p5.py --report-only --log                      # 2단계 보고 + experiment_log 기록 (cv3p5:P5:<세트>:<fold>, memo:CatBoost 설정 P5 판정)
    python src/cv3_p5.py --check-only                             # 규칙·권역 표·버전·설정만 확인 (학습 없음)

피처 생성 시각·원천 종류: 입력은 G2와 같다. 예보 열은 D-1 10·17시 발행, 태양 계산은 수식, 달력은 ts, G1·G2 열은 src/gfs_features.py(−665분), F1 열은 src/cv3_fx.py 머리말. 새 피처·새 외부 자료·다운로드는 없다.
학습은 cv3_p3.run_seed(pipeline.train_predict를 그대로 부르고 fit만 바꾸는 경로)에 설정별 fit 함수를 넘긴다. cv3_p3.py·pipeline.py는 고치지 않는다.
G2 fold1 예측은 cv3_g2와 같은 cv3_seedsets.run_fold 경로(LightGBM)로 만든다.
설정: CONFIGS. 결과를 본 뒤 바꾸지 않는다. 설정·문턱·시드를 바꾸는 명령줄 인자는 없다. catboost는 함수 안에서 불러온다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·권역 표 고정 확인, 버전(catboost 1.2.10, numpy 2.5.3, pandas 3.0.6, lightgbm 4.7.0, requirements.txt 20개 = 설치 버전), 7개 설정값(기본값 포함), 전원 연결, selftest 전체 일치,
  기준 P3+DG W = 로그 cv3p3 1원 이내(4칸 평균 129.914M), GFS manifest.csv SHA256 일치, E4 시드 42 fold1 재현, 결측 위치가 설계와 같음, 누출 검사,
  평가 구간 동적 검사(G2 설정, F1~F4, 경고 W1~W4가 있으면 멈춤), G2 경로 확인(S1·fold2·시드 2024 재학습 = cv3g2 저장본, 최대 차이 1e-6 kWh).
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2cb5<설정>_<세트>_<fold>.parquet·.json, 시드별 ..._seed<시드>.parquet·.json,
  cv3_seedpred_E4csF1G2_S1_fold1.parquet·.json (없을 때만), outputs/p5_fold1.csv, p5_select.json, p5_fold_times.csv, p5_gain.csv, p5_status.txt, p5_run.log,
  p5_availability_report.csv. 제출 파일은 만들지 않는다.
"""
from __future__ import annotations
import argparse, datetime, gc, json, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, load_saved, pred_path, run_fold
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_p2 import dg_apply
import cv3_p3 as C3
from cv3_p3 import FEATS_SHA, N_G2, feats_sha, g2_cfg_plan, meta_path, rho_mid
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
G2_TAG = "E4csF1G2"                   # cv3g2 저장 예측 (S)
P3_CB_TAG = C3.TAG                    # cv3p3 CatBoost 저장 예측 = "E4csF1G2cb"
TAG_PREFIX = "E4csF1G2cb5"            # P5 CatBoost 저장 예측 = TAG_PREFIX + 설정 이름
RULE_KEY_SELECT = "[P5-SELECT] CatBoost 설정 fold1 선택 (2026-11-06 11:55 실행 전 고정"
RULE_KEY = "[P5] CatBoost 설정 조정 결합 판정 (2026-11-06 11:55 실행 전 고정"
RULE_COMMIT = "57d0a8b"
MEMO_SELECT = "memo:CatBoost 설정 P5 선택"
MEMO = "memo:CatBoost 설정 P5 판정"
SEL_SET, SEL_FOLD = "S1", "fold1"     # 1단계 칸 (고르는 fold)
MARGIN_M = 1.0                        # [P5-SELECT] 문턱: 고른 설정 W ≤ P3 설정 W − 1.0M (경계는 통과). 결과 전에 사용자가 정함
TIE_WON = 1.0                         # 1원 이내 동률 → depth 작은 쪽, 그다음 l2_leaf_reg 작은 쪽
SUB_A_MAX = -1.2                      # [P5-SUB] 제출 파일 생성 기준 (백만 원)
P3_LOGS = [f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE]
P3_MEAN_M = 129.914
G2_CHECK_SEED, G2_CHECK_TOL = 2024, 1e-6

DEPTHS, L2S, ITERS, LR = (6, 8, 10), (3, 10), 2000, 0.04       # [P5-SELECT] 고정
BASE = "p3"
CONFIGS = {BASE: dict(C3.CB_PARAMS)}                            # 비교 기준: 현재 P3 설정 (l2_leaf_reg는 기본값 3)
for _d in DEPTHS:
    for _l in L2S:
        CONFIGS[f"d{_d}l{_l}"] = {**C3.CB_PARAMS, "depth": _d, "l2_leaf_reg": _l, "iterations": ITERS, "learning_rate": LR}
CANDS = [n for n in CONFIGS if n != BASE]
ORDER = [BASE] + CANDS                # 1단계 학습 순서

TIMES = f"{OUTD}/p5_fold_times.csv"
GAIN = f"{OUTD}/p5_gain.csv"
SELECT_JSON = f"{OUTD}/p5_select.json"
FOLD1_CSV = f"{OUTD}/p5_fold1.csv"
STATUS = f"{OUTD}/p5_status.txt"
AV_REPORT = f"{OUTD}/p5_availability_report.csv"
RUNLOG = f"{OUTD}/p5_run.log"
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


# ---------------------------------------------------------------- 이름·경로
def tag_of(name: str) -> str:
    if name not in CONFIGS:
        raise KeyError(f"설정 없음: {name}")
    return f"{TAG_PREFIX}{name}"


def seed_path(name: str, s: str, fold: str, seed: int) -> str:
    return f"{P.PROC}/cv3_seedpred_{tag_of(name)}_{s}_{fold}_seed{seed}.parquet"


# ---------------------------------------------------------------- 선택·판정 수식 (판정에 쓰는 값은 이 함수들로만 계산한다)
def choose(wb: dict) -> str:
    """후보 6개 중 결합 W가 가장 낮은 설정. 1원 이내 동률이면 depth가 작은 쪽, 그다음 l2_leaf_reg가 작은 쪽. 기준 설정(p3)은 고르지 않는다."""
    if set(wb) != set(CONFIGS):
        raise ValueError(f"설정 구성이 다름: {sorted(wb)}")
    best = min(wb[n] for n in CANDS)
    tied = [n for n in CANDS if wb[n] <= best + TIE_WON]
    return min(tied, key=lambda n: (CONFIGS[n]["depth"], CONFIGS[n]["l2_leaf_reg"]))


def gate(w_chosen: float, w_base: float) -> bool:
    """고른 설정의 W가 P3 설정의 W보다 1.0M 이상 낮을 때만 통과 (경계는 통과)."""
    return w_chosen <= w_base - MARGIN_M * M_


def blend_w(gs: pd.DataFrame, gc_: pd.DataFrame, smp_df: pd.DataFrame) -> dict:
    """fold1: B = 0.5 × S + 0.5 × C (DG 없음). 반환 {"W_blend", "W_cb", "W_g2", "rho_mid"}. 행·실적이 다르거나 음수면 멈춘다."""
    same_rows(gs, gc_)
    S, C = gs.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    B = C3.blend(S, C)
    if (B < 0).any():
        sys.exit("[중단] 결합 예측에 음수가 있음")
    base = gs[["group", "ts", "actual"]]
    a = gs.actual.to_numpy(dtype="float64")
    return {"W_blend": settle(base.assign(forecast=B), smp_df)["W"], "W_cb": settle(base.assign(forecast=C), smp_df)["W"],
            "W_g2": settle(base.assign(forecast=S), smp_df)["W"], "rho_mid": rho_mid(C, S, a, gs.ts)}


def sub_gate(final: str, a_m: float) -> bool:
    """[P5-SUB] 제출 파일 생성 기준: 최종 판정이 리더보드 후보이고 A ≤ −1.2M (생성은 사용자 승인 뒤, 이번 실행에서는 만들지 않음)."""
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


def same_rows(*gs) -> None:
    g0 = gs[0]
    for g in gs[1:]:
        if not (g0[["group", "ts"]].equals(g[["group", "ts"]]) and np.array_equal(g0.actual, g.actual)):
            sys.exit("[중단] 묶음 행이나 실적이 서로 다름")


# ---------------------------------------------------------------- catboost 설정
def rule_text() -> str:
    """CONFIGS로 만든 규칙 문구. CLAUDE.md [P5-SELECT]에 그대로 있어야 한다."""
    c, r = C3.CB_PARAMS, C3.CB_RESOLVED
    return (f"CatBoost {C3.PINS['catboost']} 후보 설정 {len(CANDS)}개: depth {{{', '.join(map(str, DEPTHS))}}} × l2_leaf_reg {{{', '.join(map(str, L2S))}}}, "
            f"iterations {ITERS}, learning_rate {LR}. 나머지는 P3와 같다(loss_function {c['loss_function']}, leaf_estimation_method {c['leaf_estimation_method']}, "
            f"grow_policy {r['grow_policy']}(기본), bootstrap_type {c['bootstrap_type']}·subsample {c['subsample']}, rsm {c['rsm']}, nan_mode {r['nan_mode']}(기본), "
            f"border_count {r['border_count']}(기본), thread_count {c['thread_count']}, random_seed는 시드 값, allow_writing_files {c['allow_writing_files']}, 나머지 기본값). "
            f"비교 기준은 현재 P3 설정(depth {c['depth']}, l2_leaf_reg {r['l2_leaf_reg']}(기본), iterations {c['iterations']}, learning_rate {c['learning_rate']})이다.")


def resolved_want(name: str) -> dict:
    """학습된 모델에서 읽어야 할 설정 (기본값으로 두는 항목 포함)."""
    return {**C3.CB_RESOLVED, **{k: v for k, v in CONFIGS[name].items() if k != "allow_writing_files"}}


def make_fit(name: str, iterations: int | None = None):
    """설정 name의 CatBoost fit 함수 (X, y, w, seed) → 모델. iterations는 selftest 전용이다 (실제 경로에서는 넘기지 않는다)."""
    params = CONFIGS[name]

    def fit(X, y, w, seed: int):
        cb = C3.load_catboost()
        over = {"iterations": iterations} if iterations is not None else {}
        m = cb.CatBoostRegressor(**{**params, **over, "random_seed": seed, "verbose": C3.CB_VERBOSE})
        m.fit(X, np.asarray(y, dtype="float64"), sample_weight=w)
        return m
    return fit


def check_versions(get=None, req_path: str | None = None) -> str:
    """catboost·numpy·pandas·lightgbm 버전이 P3와 같고, requirements.txt 20개가 설치 버전과 같아야 한다. 다르면 멈춘다."""
    if get is None:
        import importlib.metadata as md
        get = md.version
    with open(req_path or os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
        req = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
    want = {**req, **C3.PINS}
    now = {}
    for k in want:
        try:
            now[k] = get(k)
        except Exception as e:                          # PackageNotFoundError 등
            now[k] = f"없음({type(e).__name__})"
    bad = {k: (now[k], v) for k, v in want.items() if now[k] != v}
    if bad or len(req) != 20 or req.get("catboost") != C3.PINS["catboost"]:
        sys.exit(f"[사전 확인 실패] 패키지 버전이 규칙과 다름 (설치, 기대): {bad}, requirements.txt {len(req)}개")
    return "requirements.txt 20개 = 설치 버전 (" + ", ".join(f"{k} {now[k]}" for k in C3.PINS) + ")"


def check_settings() -> str:
    """7개 설정 모두 기본값으로 두는 항목까지 규칙과 같은지 작은 합성 데이터로 확인한다 (설정마다 2회 학습)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"]).astype("float32")
    y = X.a.to_numpy() + rng.normal(scale=0.1, size=200)
    for name in ORDER:
        m = make_fit(name, iterations=2)(X, y, None, 1)
        bad = C3.resolved_problems(C3.model_params(m), {**resolved_want(name), "iterations": 2, "random_seed": 1})
        if bad:
            sys.exit(f"[사전 확인 실패] CatBoost 설정 {name}이 규칙과 다름: {bad}")
    return f"{len(ORDER)}개 설정 (" + ", ".join(f"{n}: depth {CONFIGS[n]['depth']}, l2 {resolved_want(n)['l2_leaf_reg']}, {CONFIGS[n]['iterations']}회, {CONFIGS[n]['learning_rate']}" for n in ORDER) + ")"


def meta_now(name: str, feats: list[str]) -> dict:
    """재사용 판단에 쓰는 현재 값."""
    return {"catboost": C3.PINS["catboost"], "config": name, "params": dict(CONFIGS[name]), "n_feats": len(feats), "feats_sha": feats_sha(feats)}


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in (RULE_KEY_SELECT, RULE_KEY):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md에 규칙이 없음: {key}")
    if rule_text() not in text:
        sys.exit(f"[사전 확인 실패] CatBoost 설정이 CLAUDE.md [P5-SELECT] 문구와 다름: {rule_text()}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(g2_cfg_plan())
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]
            or len(CANDS) != 6 or C3.BLEND_WEIGHT != 0.5 or fold_of(SEL_FOLD)[1] != pd.Timestamp("2022-06-01 01:00", tz="Asia/Seoul")):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 후보 {len(CANDS)}개, 비율 {C3.BLEND_WEIGHT}, 시드 {SETS}")
    done(f"규칙·권역 표 확인: 피처 {len(f)}개, 비율 50:50, 후보 {len(CANDS)}개 + 기준 p3, 시드 S1 {SETS['S1']}·S2 {SETS['S2']}, 설정이 규칙 문구와 같음")
    done(f"버전: {check_versions()}")
    done(f"CatBoost 설정 확인 (기본값 포함): {check_settings()}")


def check_store() -> None:
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(t, s, f) for t in (G2_TAG, P3_CB_TAG) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 G2·CatBoost 예측 없음: {miss}")
    Wp = {(s, f): C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)[2]["W"] for s in RUN_SETS for f in JUDGE}
    check_log(Wp, {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    done(f"기준 P3+DG W = 로그 cv3p3 4개 (1원 이내), 4칸 평균 {p3_mean_w(log):.3f}M")


def compare_g2(va: pd.DataFrame, saved: pd.DataFrame, seed: int, where: str) -> float:
    """다시 학습한 G2 시드 열과 저장본의 같은 열. 행이 다르거나 최대 차이가 1e-6 kWh를 넘으면 멈춘다."""
    keys = ["site_id", "ts", "energy"]
    a, b = va[keys].reset_index(drop=True), saved[keys].reset_index(drop=True)
    if not (np.array_equal(a.site_id.to_numpy(), b.site_id.to_numpy()) and np.array_equal(a.ts.to_numpy(), b.ts.to_numpy())
            and np.array_equal(a.energy.to_numpy(dtype="float64"), b.energy.to_numpy(dtype="float64"))):
        sys.exit(f"[사전 확인 실패] G2 경로 확인 ({where}): 행이 저장본과 다름")
    d = float(np.abs(va[f"kwh_{seed}"].to_numpy(dtype="float64") - saved[f"kwh_{seed}"].to_numpy(dtype="float64")).max())
    if not d <= G2_CHECK_TOL:
        sys.exit(f"[사전 확인 실패] G2 경로 확인 ({where}): 시드 {seed} 최대 차이 {d:.3e} kWh > {G2_CHECK_TOL}")
    return d


def g2_path_check(cfg, F, gen_raw, smp) -> None:
    """이 실행의 G2 설정이 cv3g2와 같은지: S1·fold2·시드 2024를 다시 학습해 저장본 kwh_2024와 비교한다."""
    t0 = time.time()
    _, start, end = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, start, end, smp)
    d = compare_g2(va, load_saved(G2_TAG, "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t0)})")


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
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="P5 사전 확인")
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
    g2_path_check(cfg, F, gen_raw, smp)
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 학습
def log_time(row: dict) -> None:
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", **row})


def train_seed(cfg, F, gen_raw, smp, name: str, s: str, fold: str, seed: int, path: str, stage: str, keep_gain: bool = False) -> float:
    """설정 name, 시드 하나 학습 → 예측·설정 저장. 저장 뒤 시간을 기록한다. 반환 학습+예측 초 (프레임 준비 제외)."""
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    _, start, end = fold_of(fold)
    tw, p0 = time.time(), power_str()
    print(f"  학습 시작: {name} {s} {fold} 시드 {seed} ({stage}) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    va, m, feats, timer, n = C3.run_seed(cfg, seed, F, gen_raw, start, end, smp, fit_fn=make_fit(name))
    resolved = C3.model_params(m)
    bad = C3.resolved_problems(resolved, {**resolved_want(name), "random_seed": seed})
    if bad:
        sys.exit(f"[중단] 학습된 모델의 설정이 규칙과 다름 ({name}): {bad}")
    va.to_parquet(path, index=False)
    t = timer["fit"] + timer["predict"]
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump({**meta_now(name, feats), "seed": seed, "resolved": resolved, "t_sec": round(t, 1)}, fh, ensure_ascii=False, indent=1, default=str)
    if keep_gain and not os.path.exists(GAIN):
        C3.gain_table(m, feats).to_csv(GAIN, index=False, encoding="utf-8-sig")
    sec, p1 = time.time() - tw, power_str()
    log_time({"stage": stage, "config": name, "set": s, "fold": fold, "seed": seed, "train_rows": n, "fit_sec": round(timer["fit"], 1),
              "predict_sec": round(timer["predict"], 1), "t_sec": round(t, 1), "wall_sec": round(sec, 1), "power_start": p0, "power_end": p1})
    done(f"{name} {s} {fold} 시드 {seed} ({stage}) 저장: 학습+예측 {fmt(t)}, 전체 {fmt(sec)}, 학습 {n:,}행, 전원 {p0}→{p1}")
    del va, m
    gc.collect()
    return t


def assemble(name: str, s: str, f: str, paths: dict, now: dict) -> None:
    """시드별 저장본 → cv3g2와 같은 형식의 세트 파일과 설정 .json. 행이나 설정이 어긋나면 멈춘다."""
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
        bad = C3.reuse_problems(m, now)
        if bad:
            sys.exit(f"[중단] 시드 {sd} 저장본 설정이 현재와 다름: {bad}")
    p = pred_path(tag_of(name), s, f)
    if os.path.exists(p):
        sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음): {p}")
    out.to_parquet(p, index=False)
    with open(meta_path(p), "w", encoding="utf-8") as fh:
        json.dump({**now, "seeds": SETS[s], "resolved": {str(sd): m["resolved"] for sd, m in metas.items()}}, fh, ensure_ascii=False, indent=1, default=str)
    done(f"{name} {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(name: str, s: str, f: str, feats: list[str] | None = None) -> None:
    """세트 파일의 설정 .json이 현재 설정과 같아야 한다 (보고·재사용 전에)."""
    p = pred_path(tag_of(name), s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    now = meta_now(name, feats) if feats is not None else {k: v for k, v in meta_now(name, []).items() if k not in ("n_feats", "feats_sha")}
    if feats is None and (saved.get("n_feats") != N_G2 or saved.get("feats_sha") != FEATS_SHA):
        sys.exit(f"[중단] 세트 파일 피처가 G2와 다름: {p}")
    bad = C3.reuse_problems(saved, now)
    if bad:
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p} {bad}")


def g2_fold1(cfg, F, gen_raw, smp) -> None:
    """G2 fold1·S1 예측. 없으면 G2 설정(run_fold, LightGBM)으로 시드 3개를 학습해 저장한다. 있으면 시드 2024를 다시 학습해 같은지 본다."""
    p = pred_path(G2_TAG, SEL_SET, SEL_FOLD)
    _, start, end = fold_of(SEL_FOLD)
    tw, p0 = time.time(), power_str()
    if os.path.exists(p):
        va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, start, end, smp)
        d = compare_g2(va, load_saved(G2_TAG, SEL_SET, SEL_FOLD), G2_CHECK_SEED, "S1 fold1 저장본")
        done(f"G2 fold1 저장본 사용: 시드 {G2_CHECK_SEED} 재학습과 최대 차이 {d:.1e} kWh ({fmt(time.time() - tw)})")
        return
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    print(f"  학습 시작: G2 {SEL_SET} {SEL_FOLD} 시드 {SETS[SEL_SET]} (LightGBM) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    va = run_fold(cfg, SETS[SEL_SET], F, gen_raw, start, end, smp)
    va.to_parquet(p, index=False)
    feats = P.feats_for(cfg)
    with open(meta_path(p), "w", encoding="utf-8") as fh:
        json.dump({"model": "G2 (cv3_seedsets.run_fold, LightGBM)", "seeds": SETS[SEL_SET], "n_feats": len(feats), "feats_sha": feats_sha(feats),
                   "made_by": "src/cv3_p5.py", "rule_commit": RULE_COMMIT}, fh, ensure_ascii=False, indent=1)
    sec, p1 = time.time() - tw, power_str()
    log_time({"stage": "select", "config": "G2", "set": SEL_SET, "fold": SEL_FOLD, "seed": "+".join(map(str, SETS[SEL_SET])), "train_rows": "",
              "fit_sec": "", "predict_sec": "", "t_sec": round(sec, 1), "wall_sec": round(sec, 1), "power_start": p0, "power_end": p1})
    done(f"G2 {SEL_SET} {SEL_FOLD} 시드 3개 학습·저장 {fmt(sec)}, 전원 {p0}→{p1}")


def train_configs(cfg, F, gen_raw, smp, names: list[str], cells: list[tuple], stage: str, resume: bool, gain_cell: tuple | None = None) -> None:
    """설정 names × 칸 cells(세트, fold)의 시드 3개를 학습하고 세트 파일을 만든다. 저장본은 resume일 때만 읽어서 쓴다."""
    feats = P.feats_for(cfg)
    for name in names:
        for s, f in cells:
            if os.path.exists(pred_path(tag_of(name), s, f)):
                if not resume:
                    sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(tag_of(name), s, f)}")
                set_meta_ok(name, s, f, feats)
                print(f"  {name} {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
                continue
            paths = {}
            for sd in SETS[s]:
                q = seed_path(name, s, f, sd)
                paths[sd] = q
                if os.path.exists(q):
                    if not resume:
                        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
                    print(f"  {name} {s} {f} 시드 {sd}: 저장본 사용", flush=True)
                    continue
                train_seed(cfg, F, gen_raw, smp, name, s, f, sd, q, stage, keep_gain=(gain_cell == (s, f) and sd == SETS[s][0]))
            assemble(name, s, f, paths, meta_now(name, feats))


def train_select(cfg, F, gen_raw, smp, resume: bool) -> None:
    """1단계 학습: G2 fold1 → CatBoost 7설정(p3 먼저) × fold1·S1 × 시드 3개."""
    stop = start_watchdog(check=power_ok, note=False)
    g2_fold1(cfg, F, gen_raw, smp)
    train_configs(cfg, F, gen_raw, smp, ORDER, [(SEL_SET, SEL_FOLD)], "select", resume)
    stop.set()


def stage2_gate(path: str = SELECT_JSON) -> str:
    """1단계 통과 기록이 없으면 2단계를 시작하지 않는다. 반환 고른 설정 이름."""
    if not os.path.exists(path):
        sys.exit(f"[중단] 1단계 기록 없음: {path}")
    with open(path, encoding="utf-8") as fh:
        j = json.load(fh)
    name = j.get("chosen")
    if j.get("passed") is not True or name not in CANDS:
        sys.exit(f"[중단] 1단계 문턱을 통과하지 못했거나 고른 설정이 후보가 아님: 통과 {j.get('passed')}, 설정 {name}")
    if j.get("params") != CONFIGS[name]:
        sys.exit(f"[중단] 1단계 기록의 설정이 현재 코드와 다름: {j.get('params')} vs {CONFIGS[name]}")
    return name


def train_stage2(cfg, F, gen_raw, smp, name: str, resume: bool) -> None:
    stop = start_watchdog(check=power_ok, note=False)
    cells = [(s, f) for s in RUN_SETS for f in JUDGE]
    train_configs(cfg, F, gen_raw, smp, [name], cells, "stage2", resume, gain_cell=("S1", "fold3"))
    stop.set()


# ---------------------------------------------------------------- 1단계 보고
def select_measure(mirror, cap, smp_df) -> tuple[pd.DataFrame, dict]:
    """설정별 fold1 W. 반환 (표, {설정: 값})."""
    gs = bundles(SEL_SET, SEL_FOLD, mirror, cap, tag=G2_TAG)
    out = {}
    for name in ORDER:
        set_meta_ok(name, SEL_SET, SEL_FOLD)
        gc_ = bundles(SEL_SET, SEL_FOLD, mirror, cap, tag=tag_of(name))
        out[name] = blend_w(gs, gc_, smp_df)
    rows = []
    for name in ORDER:
        c, v = CONFIGS[name], out[name]
        rows.append({"설정": name, "depth": c["depth"], "l2_leaf_reg": c.get("l2_leaf_reg", 3), "iterations": c["iterations"], "learning_rate": c["learning_rate"],
                     "결합 W (원)": v["W_blend"], "결합 − P3 설정 (원)": v["W_blend"] - out[BASE]["W_blend"], "CatBoost 단독 W (원)": v["W_cb"],
                     "G2 단독 W (원)": v["W_g2"], "결합 − G2 (원)": v["W_blend"] - v["W_g2"], "한낮 오차 상관 (CatBoost·G2)": v["rho_mid"]})
    return pd.DataFrame(rows), out


def select_report(mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    t, out = select_measure(mirror, cap, smp_df)
    wb = {n: out[n]["W_blend"] for n in ORDER}
    chosen = choose(wb)
    passed = gate(wb[chosen], wb[BASE])
    margin = (wb[BASE] - wb[chosen]) / M_
    t["고름"] = np.where(t["설정"] == chosen, "◀", "")
    t.to_csv(FOLD1_CSV, index=False, encoding="utf-8-sig")
    print(f"\n=== [P5-SELECT] fold1·S1 (시드 {SETS[SEL_SET]}), 0.5 × G2 + 0.5 × CatBoost, DG 없음 ===")
    print(t.to_string(index=False, float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))
    print(f"\n고른 설정: {chosen} (결합 W {wb[chosen]:,.0f}원), P3 설정 결합 W {wb[BASE]:,.0f}원, 차이 {margin:+.3f}M (문턱: P3 설정보다 {MARGIN_M}M 이상 낮음, 경계는 통과)")
    print("[P5-SELECT] " + ("문턱 통과: 2단계로 간다 (시작 승인은 2026-11-06 사용자 지시로 미리 받음)" if passed else "문턱 미달: P5를 닫고 기록만 남긴다. 설정을 바꿔 다시 시도하지 않는다"))
    tt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        tm = tm[tm.stage == "select"]
        g = tm[tm.config != "G2"].groupby("config", sort=False).t_sec.agg(["mean", "sum"])
        tt = "학습+예측 시간(시드 평균): " + ", ".join(f"{n} {fmt(g.loc[n, 'mean'])}" for n in ORDER if n in g.index)
        print("\n(참고) " + tt + f" | 1단계 전체 {fmt(tm.wall_sec.astype(float).sum())}")
    res = {"chosen": chosen, "params": CONFIGS[chosen], "passed": bool(passed), "W_chosen": wb[chosen], "W_base": wb[BASE], "margin_m": margin,
           "threshold_m": MARGIN_M, "W_g2": out[BASE]["W_g2"], "configs": {n: {**out[n], "params": CONFIGS[n]} for n in ORDER}, "rule_commit": RULE_COMMIT}
    with open(SELECT_JSON, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
    print(f"\n{SELECT_JSON}, {FOLD1_CSV} 저장")
    if not write_log:
        print("(experiment_log 기록 안 함)")
        return
    if log.experiment.eq(MEMO_SELECT).any():
        sys.exit(f"[중단] experiment_log에 {MEMO_SELECT} 행이 이미 있음 → 추가 안 함")
    memo = (f"[P5-SELECT] CatBoost 설정 fold1 선택, src/cv3_p5.py: fold1·S1 시드 3개, 0.5 × G2 + 0.5 × CatBoost(DG 없음) W. "
            + ", ".join(f"{n} {wb[n] / M_:.3f}M" for n in ORDER) + f" (G2 단독 {out[BASE]['W_g2'] / M_:.3f}M). 고른 설정 {chosen}, P3 설정 대비 {-margin:+.3f}M, "
            f"문턱 −{MARGIN_M}M → {'통과' if passed else '미달 → P5 닫음'}. 참고(선택에 안 씀) CatBoost 단독 " + ", ".join(f"{n} {out[n]['W_cb'] / M_:.3f}M" for n in ORDER)
            + ", 한낮 오차 상관 " + ", ".join(f"{n} {out[n]['rho_mid']:.3f}" for n in ORDER) + (f", {tt}" if tt else "") + ". "
            f"규칙은 CLAUDE.md [P5-SELECT] 2026-11-06 11:55 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO_SELECT, memo, "NA", "NA", "NA", "NA")])
    print(f"experiment_log에 {MEMO_SELECT} 추가")


# ---------------------------------------------------------------- 2단계 보고
def bundle_w_p5(st: str, f: str, par: dict, mirror, cap, smp, smp_df, name: str) -> tuple:
    """(1) S·C' 묶음 합 → (2) 50:50 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, C' 묶음 합)."""
    gs = bundles(st, f, mirror, cap, tag=G2_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=tag_of(name))
    same_rows(gs, gc_)
    C = gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(gs.forecast.to_numpy(dtype="float64"), C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), C


def report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    name = stage2_gate()
    W, D, RES, BD, NEW, OLD, G2W, CORR, SPREAD = {}, {}, {}, {}, {}, {}, {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            set_meta_ok(name, s, f)
            gb, fb, rb, db, Cold = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc, Cnew = bundle_w_p5(s, f, par, mirror, cap, smp, smp_df, name)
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
            s_, tb, _ = par[f]
            t = years(gb.ts)
            base = gb[["group", "ts", "actual"]]
            fn, fo, fs = dg_apply(Cnew, s_, t, tb), dg_apply(Cold, s_, t, tb), dg_apply(gb.forecast.to_numpy(dtype="float64"), s_, t, tb)
            NEW[(s, f)], OLD[(s, f)], G2W[(s, f)] = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fn, fo, fs))
            CORR[(s, f)] = {"새 CatBoost·G2": rho_mid(fn, fs, a, gb.ts), "P3 CatBoost·G2": rho_mid(fo, fs, a, gb.ts), "새·P3 CatBoost": rho_mid(fn, fo, a, gb.ts)}
            SPREAD[(s, f)] = 0.5 * (G2W[(s, f)] + NEW[(s, f)]) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P3+DG W (원)": f"{rb['W']:,.0f}", "P5+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    check_log({(s, f): G2W[(s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "단독 G2+DG")
    print(f"\n후보: 0.5 × G2 + 0.5 × CatBoost 설정 {name} {CONFIGS[name]} (저장 예측 {tag_of(name)}) | 기준 P3+DG W = 로그 cv3p3 (1원 이내)")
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
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P5-LB]를 따름). 차이 없음(유지)이나 기각이면 제출하지 않음")
    sg = sub_gate(final, st["A"])
    print(f"[P5-SUB] 제출 파일 생성 기준 (리더보드 후보 + A ≤ {SUB_A_MAX}M): " + ("충족 → 생성 여부는 사용자가 정함 (이번 실행에서는 만들지 않음)" if sg else "불충족 → 제출 파일을 만들지 않음"))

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
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        t2 = tm[tm.stage == "stage2"]
        print("\n=== (참고) 학습 시간 (2단계) ===\n" + t2.to_string(index=False))
        print(f"2단계 학습+예측 합 {fmt(t2.t_sec.astype(float).sum())}, 전체 합 {fmt(t2.wall_sec.astype(float).sum())}")
    print("\n=== (참고) 단독 CatBoost + DG, 4칸 ===")
    orows = [{"세트": s, "fold": f, "새 CatBoost+DG W": f"{NEW[(s, f)]:,.0f}", "P3 CatBoost+DG W": f"{OLD[(s, f)]:,.0f}", "새 − P3 CatBoost": f"{NEW[(s, f)] - OLD[(s, f)]:+,.0f}",
              "G2+DG W": f"{G2W[(s, f)]:,.0f}", "새 CatBoost − G2": f"{NEW[(s, f)] - G2W[(s, f)]:+,.0f}",
              "한낮 상관 새·G2": f"{CORR[(s, f)]['새 CatBoost·G2']:.4f}", "한낮 상관 P3·G2": f"{CORR[(s, f)]['P3 CatBoost·G2']:.4f}",
              "한낮 상관 새·P3": f"{CORR[(s, f)]['새·P3 CatBoost']:.4f}", "분산 효과 (백만 원)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    print(pd.DataFrame(orows).to_string(index=False))
    new_old = {f: float(np.mean([NEW[(s, f)] - OLD[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    new_g2 = {f: float(np.mean([NEW[(s, f)] - G2W[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    print("새 CatBoost 단독+DG ΔW (두 세트 평균, 백만 원): P3 CatBoost 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in new_old.items())
          + f" | 평균 {np.mean(list(new_old.values())):+.3f}; G2 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in new_g2.items()) + f" | 평균 {np.mean(list(new_g2.values())):+.3f}")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    print("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    print(f"분산 효과 0.5 × (W_G2 + W_새CatBoost) − W_P5 평균 {spread_v:+.3f}M")
    dir_txt = ""
    if os.path.exists(SELECT_JSON):
        with open(SELECT_JSON, encoding="utf-8") as fh:
            j = json.load(fh)
        c1 = j["configs"]
        f1_cb = (c1[name]["W_cb"] - c1[BASE]["W_cb"]) / M_
        f1_bl = (c1[name]["W_blend"] - c1[BASE]["W_blend"]) / M_
        dir_txt = (f"fold1(S1, DG 없음) 새 − P3 설정: CatBoost 단독 {f1_cb:+.3f}M, 결합 {f1_bl:+.3f}M → fold2·3(두 세트 평균, DG 뒤) CatBoost 단독 "
                   + "/".join(f"{new_old[f]:+.3f}" for f in JUDGE) + "M, 결합(P5 − P3) " + "/".join(f"{dmean[f] / M_:+.3f}" for f in JUDGE) + "M")
        print(f"\n=== (참고) fold1 선택과 fold2·3 방향 ===\n{dir_txt}")
    gain_txt = ""
    if os.path.exists(GAIN):
        g = pd.read_csv(GAIN, encoding="utf-8-sig").sort_values("rank")
        gain_txt = "새 CatBoost 중요도 상위 10(fold3, S1 첫 시드): " + ", ".join(f"{x.feature} {x.share:.2f}%" for x in g.head(10).itertuples())
        print(f"\n=== (참고) 중요도 ===\n{gain_txt}")

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    names = [f"cv3p5:P5:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p5 또는 memo:CatBoost 설정 P5 판정 행이 이미 있음 → 추가 안 함")
    text0 = f"[P5] 0.5 × G2 발전소 합산 + 0.5 × CatBoost 설정 {name}(depth {CONFIGS[name]['depth']}, l2_leaf_reg {CONFIGS[name]['l2_leaf_reg']}, {ITERS}회, {LR}, G2 163열, 세트 시드 3개 중앙값), 결합 뒤 DG"
    log_experiment([(f"cv3p5:P5:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p5.py: 기준 P3+DG(cv3p3), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 S1 {ref['S1'] / M_:+.3f}M, S2 {ref['S2'] / M_:+.3f}M, 두 세트 평균 {ref_mean / M_:+.3f}M, "
            f"새 CatBoost 단독+DG ΔW P3 CatBoost 대비 " + "/".join(f"{new_old[f]:+.3f}" for f in JUDGE) + ", G2 대비 " + "/".join(f"{new_g2[f]:+.3f}" for f in JUDGE)
            + ", 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + f", 분산 효과 평균 {spread_v:+.3f}M"
            + (f", {dir_txt}" if dir_txt else "") + (f", {gain_txt}" if gain_txt else "") + ". "
            f"[P5-SUB] 제출 파일 생성 기준(리더보드 후보 + A ≤ {SUB_A_MAX}M) {'충족' if sg else '불충족'}, 제출 파일은 만들지 않음(생성은 사용자 승인 뒤). 비율 50:50은 고정이다. "
            f"사전 확인 모두 통과, 동적 검사 실패·경고 없음. 규칙은 CLAUDE.md [P5] 2026-11-06 11:55 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p5 행 {len(names)}개와 {MEMO} 추가")


# ---------------------------------------------------------------- 실행
def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    if (a.select or a.stage2) and not a.no_other_training:
        sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
    if a.select:
        exist = [seed_path(n, SEL_SET, SEL_FOLD, sd) for n in ORDER for sd in SETS[SEL_SET] if os.path.exists(seed_path(n, SEL_SET, SEL_FOLD, sd))]
        if exist and not a.resume:
            sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
        par = dg_params(sites, cap)
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train_select(cfg, F, gen_raw, smp, a.resume)
        del F, gen_raw
        gc.collect()
        select_report(mirror, cap, smp, smp_df, log, False)
        done("1단계 보고")
        return
    if a.select_report:
        select_report(mirror, cap, smp, smp_df, log, a.log)
        done("1단계 보고")
        return
    par = dg_params(sites, cap)
    if a.stage2:
        if not a.approved:
            sys.exit("[중단] --approved 없음: 2단계 시작 승인 표시가 필요하다 (2026-11-06 사용자 지시로 미리 승인)")
        name = stage2_gate()
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train_stage2(cfg, F, gen_raw, smp, name, a.resume)
        del F, gen_raw
        gc.collect()
    report(par, mirror, cap, smp, smp_df, log, a.log)
    done("2단계 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="1단계: 사전 확인 → fold1 학습 → 선택·문턱")
    ap.add_argument("--select-report", action="store_true", help="저장된 예측으로 1단계 보고만")
    ap.add_argument("--stage2", action="store_true", help="2단계: 1단계 통과 뒤에만")
    ap.add_argument("--approved", action="store_true", help="2단계 시작 승인 표시 (2026-11-06 사용자 지시로 미리 승인)")
    ap.add_argument("--report-only", action="store_true", help="저장된 예측으로 2단계 보고만")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 시드만 학습")
    ap.add_argument("--log", action="store_true", help="보고 뒤 experiment_log에 기록")
    ap.add_argument("--check-only", action="store_true", help="규칙·권역 표·버전·설정만 확인 (학습 없음)")
    a = ap.parse_args()
    if a.check_only:
        check_rule()
        check_store()
        print("검사 통과")
        return
    if not (a.select or a.select_report or a.stage2 or a.report_only):
        ap.error("--select, --select-report, --stage2, --report-only, --check-only 중 하나가 필요하다")
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    status("시작 (" + ("1단계" if a.select else "1단계 보고" if a.select_report else "2단계" if a.stage2 else "2단계 보고") + (", 이어서" if a.resume else "") + ")")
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
