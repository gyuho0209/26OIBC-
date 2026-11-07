"""[P13] 학습량: 학생 LightGBM 600 → 1800라운드, CatBoost 1200 → 2400회. P13 = 0.5 × 학생m + 0.5 × CatBoostm + DG, 기준 P8+DG.
규칙: CLAUDE.md [P13]·[P13-SUB]·[P13-LB] (2026-11-07 17:15 실행 전 고정, 커밋 5fd3540). 설계·계산 순서: 그 커밋의 docs/PLAN_p13_20261107.md.
진단 D1(cb7ebfb)과 P12 결과(864b6ae)를 본 뒤의 설계다.

    python src/cv3_p13.py --run --no-other-training           # 사전 확인 → 4칸 학습(학생m 12회, CatBoostm 12회, 학습마다 절단 시점 대조) → 판정 v2 보고 (기록 없음)
    python src/cv3_p13.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p13.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p13:P13:<세트>:<fold>, memo:학습량 P13 판정)
    python src/cv3_p13.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)

피처 생성 시각·원천 종류: G2 163열 그대로다(예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  새 피처·외부 자료·패키지·다운로드는 없다. 평가 구간 실적·SMP는 읽지 않는다.
학습: pipeline.train_predict 안의 fit만 hook으로 바꾼다(pipeline.py는 고치지 않는다). 첫 호출에서 모델을 한 번 학습하고, 같은 모델로
  끝 시점(1800라운드·2400회)과 절단 시점(600라운드·1200회)을 예측한다(num_iteration·ntree_end). 목표·가중치·학습 행·클립·야간 0은 같은 코드다.
  학생m: LightGBM pipeline.LGB_PARAMS, cfg "n_rounds" 1800. 학습 정답 = 저장된 교사 OOF(cv3_p8.run_teacher 저장본 경로, 교사는 다시 학습하지 않는다).
  CatBoostm: cv3_p3.CB_PARAMS에서 iterations만 2400.
절단 시점 대조: 600라운드·1200회 시점 예측이 P8 저장본(학생 E4csF1G2ds, CatBoost E4csF1G2cb)의 같은 시드 예측과 1e-6 kWh 이내가 아니면 멈춘다.
라운드·반복 수·비율·시드를 바꾸는 명령줄 인자는 없다. 제출 파일은 이 스크립트가 만들지 않는다(src/make_p13_submission.py).
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_{E4csF1G2dsm,E4csF1G2cbm}_<세트>_<fold>[_seed<시드>].parquet·.json,
  outputs/p13_fold_times.csv, p13_report.txt, p13_status.txt, p13_run.log, p13_availability_report.csv.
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
import cv3_p9 as Q9
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
ST_TAG = Q8.TAG                       # P8 학생 저장 예측 "E4csF1G2ds" (절단 시점 대조·참고 비교)
CB_TAG = C3.TAG                       # P3 CatBoost 저장 예측 "E4csF1G2cb" (절단 시점 대조·참고 비교)
STM_TAG, CBM_TAG = "E4csF1G2dsm", "E4csF1G2cbm"
LGB_ROUNDS, LGB_REF = 1800, 600       # [P13] 학생 라운드 (P8 600)
CB_ITERS, CB_REF = 2400, 1200         # [P13] CatBoost 반복 수 (P3 1200)
TRUNC_TOL = 1e-6                      # kWh
RULE_KEY = "[P13] 학습량 결합 판정 (2026-11-07 17:15 실행 전 고정"
RULE_COMMIT = "5fd3540"
CHANGE_TEXT = "변경은 하나다: 학생 LightGBM 600 → 1800라운드, CatBoost 1200 → 2400회"
BLEND_TEXT = "P13 = 0.5 × 학생m + 0.5 × CatBoostm, 그 뒤 DG"
TRUNC_TEXT = "같은 모델의 600라운드(학생m)·1200회(CatBoostm) 시점 예측(num_iteration·ntree_end)이 P8 저장본의 같은 시드 예측(학생 E4csF1G2ds, CatBoost E4csF1G2cb)과 최대 차이 1e-6 kWh 이내여야 한다"
SUB_APPROVAL = "(→ 2026-11-07 사용자 사전 승인: 판정이 생성 조건을 충족하면 승인 없이 제출 파일을 만들고 [P13-SUB] 점검까지 한다"
CELLS = [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")]
P8_MEAN_M = 129.459
G2_CHECK_SEED = 2024
MEMO = "memo:학습량 P13 판정"
MODEL_NAME = {STM_TAG: "학생m", CBM_TAG: "CatBoostm"}
REF_TAG = {STM_TAG: ST_TAG, CBM_TAG: CB_TAG}

TIMES = f"{OUTD}/p13_fold_times.csv"
REPORT_OUT = f"{OUTD}/p13_report.txt"
STATUS = f"{OUTD}/p13_status.txt"
AV_REPORT = f"{OUTD}/p13_availability_report.csv"
RUNLOG = f"{OUTD}/p13_run.log"
LAST = ["시작 전"]
Y0_SHA = [None]                       # 학습 프레임 원래 정답 y의 해시 (학생 정답 교체 뒤 되돌렸는지 확인)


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


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------- 학습 (한 번 학습 → 끝 시점·절단 시점 예측)
class AtPoint:
    """학습한 모델 하나를 시점 k까지만 써서 예측한다 (LightGBM num_iteration, CatBoost ntree_end)."""
    def __init__(self, m, kind: str, k: int):
        self.m, self.kind, self.k = m, kind, k

    def predict(self, X):
        if self.kind == "lgb":
            return self.m.predict(X, num_iteration=self.k)
        return self.m.predict(X, ntree_end=self.k)


def cb_fit_m(X, y, w, seed: int, iterations: int = CB_ITERS):
    """CatBoostm: cv3_p3.CB_PARAMS에서 iterations만 바꾼다. iterations 인자는 selftest 전용이다 (실제 경로에서는 넘기지 않는다)."""
    cb = C3.load_catboost()
    m = cb.CatBoostRegressor(**{**C3.CB_PARAMS, "iterations": iterations, "random_seed": seed, "verbose": C3.CB_VERBOSE})
    m.fit(X, np.asarray(y, dtype="float64"), sample_weight=w)
    return m


def train_two(kind: str, cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int,
              total: int | None = None, ref: int | None = None) -> tuple:
    """pipeline.train_predict 안의 fit만 바꿔 한 번 학습하고, 같은 모델로 끝 시점·절단 시점을 예측한다.
    반환 (끝 시점 예측, 절단 시점 예측, 모델, 피처, 학습 초). total·ref는 selftest 전용이다 (기본 = 규칙 값)."""
    total = (LGB_ROUNDS if kind == "lgb" else CB_ITERS) if total is None else total
    ref = (LGB_REF if kind == "lgb" else CB_REF) if ref is None else ref
    if kind == "lgb" and cfg.get("n_rounds") != total:
        raise ValueError(f"학생m cfg의 n_rounds {cfg.get('n_rounds')} ≠ {total}")
    cache, state = {}, {"k": total}
    orig = P.fit

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=None):
        if objective != "l1" or params != {"seed": seed}:
            raise ValueError(f"설정이 P8 경로와 다름: objective={objective}, params={params}")
        if "m" not in cache:
            t0 = time.time()
            if kind == "lgb":
                if n_rounds != total:
                    raise ValueError(f"LightGBM 라운드 {n_rounds} ≠ {total}")
                m = orig(X, y, w, objective=objective, params=params, n_rounds=n_rounds)
                if m.current_iteration() != total:
                    raise ValueError(f"LightGBM 반복 수 {m.current_iteration()} ≠ {total}")
            else:
                m = cb_fit_m(X, y, w, seed, iterations=total)
                if m.tree_count_ != total:
                    raise ValueError(f"CatBoost 나무 {m.tree_count_} ≠ {total}")
            cache.update(m=m, t=time.time() - t0, shape=X.shape)
        elif X.shape != cache["shape"]:
            raise ValueError("두 번째 호출의 학습 행이 첫 호출과 다름")
        return AtPoint(cache["m"], kind, state["k"])

    P.fit = hook
    try:
        p_full, _, feats = P.train_predict({**cfg, "params": {"seed": seed}}, TR, PR, tr_mask, smp, return_models=True)
        state["k"] = ref
        p_ref = P.train_predict({**cfg, "params": {"seed": seed}}, TR, PR, tr_mask, smp)
    finally:
        P.fit = orig
    return np.asarray(p_full, dtype="float64"), np.asarray(p_ref, dtype="float64"), cache["m"], feats, cache["t"]


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in (RULE_KEY, CHANGE_TEXT, BLEND_TEXT, TRUNC_TEXT, SUB_APPROVAL):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(C3.g2_cfg_plan())
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777] or C3.BLEND_WEIGHT != 0.5
            or (LGB_ROUNDS, LGB_REF, CB_ITERS, CB_REF) != (1800, 600, 2400, 1200) or P.N_ROUNDS != LGB_REF or C3.CB_PARAMS["iterations"] != CB_REF):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 시드 {SETS}, 라운드 {LGB_ROUNDS}/{P.N_ROUNDS}, 반복 {CB_ITERS}/{C3.CB_PARAMS['iterations']}")
    done(f"규칙 확인: 피처 {len(f)}개(G2 해시), 학생 {P.N_ROUNDS} → {LGB_ROUNDS}라운드, CatBoost {C3.CB_PARAMS['iterations']} → {CB_ITERS}회, 비율 0.5·0.5, "
         f"절단 시점 대조 {LGB_REF}·{CB_REF} (허용 {TRUNC_TOL:.0e} kWh)")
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
    Q9.check_p8_base(par, mirror, cap, smp, smp_df, log)     # P8+DG 4칸 = 로그 cv3p8, 교사 OOF·학생·CatBoost 저장본 존재·설정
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
    if len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA or "teacher_obs" in cfg or "n_rounds" in cfg:
        sys.exit("[사전 확인 실패] G2 피처 이름·순서가 다르거나 교사 플래그·라운드 키가 있음")
    Q8.student_cfg(cfg)
    Q8.frames_clean(F)
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2, 실측 열 없음")
    P.check_no_leak(feats, cfg, F, PR, where="P13 사전 확인")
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
    base = {"model": MODEL_NAME[tag], "n_feats": N_G2, "feats_sha": FEATS_SHA, "rule_commit": RULE_COMMIT}
    if tag == CBM_TAG:
        base.update({"catboost": C3.PINS["catboost"], "params": {**C3.CB_PARAMS, "iterations": CB_ITERS}, "trunc_ref": CB_REF})
    else:
        base.update({"lightgbm": "pipeline.LGB_PARAMS", "n_rounds": LGB_ROUNDS, "trunc_ref": LGB_REF})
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


def train_seed(tag: str, cfg, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, now: dict) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    check_y(F, tag == STM_TAG)
    _, start, end = fold_of(fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    kind = "lgb" if tag == STM_TAG else "cb"
    c = {**cfg, "n_rounds": LGB_ROUNDS} if kind == "lgb" else cfg
    tw, p0 = time.time(), power_str()
    print(f"  학습 시작: {MODEL_NAME[tag]} {s} {fold} 시드 {seed} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    p_full, p_ref, m, feats, t_fit = train_two(kind, c, F, PR, tr_mask, smp, seed)
    if feats_sha(feats) != FEATS_SHA:
        sys.exit("[중단] 학습 피처가 G2와 다름")
    if kind == "cb":
        bad = C3.resolved_problems(C3.model_params(m), {**C3.CB_RESOLVED, "iterations": CB_ITERS, "random_seed": seed})
        if bad:
            sys.exit(f"[중단] CatBoostm 설정이 규칙과 다름: {bad}")
    del m
    col = f"kwh_{seed}"
    day = PR[17][["site_id", "ts"]].copy()
    vg = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = vg.merge(day.assign(**{col: p_full}), on=["site_id", "ts"], how="left")
    vr = vg.merge(day.assign(**{col: p_ref}), on=["site_id", "ts"], how="left")
    va[[col]], vr[[col]] = va[[col]].fillna(0.0), vr[[col]].fillna(0.0)
    va = va[["site_id", "ts", "energy", col]]
    saved = load_saved(REF_TAG[tag], s, fold)
    if not (va.site_id.equals(saved.site_id) and va.ts.equals(saved.ts)):
        sys.exit("[중단] P8 저장본과 행(site_id, ts)이 다름")
    d = float(np.abs(vr[col].to_numpy(dtype="float64") - saved[col].to_numpy(dtype="float64")).max())
    ref = LGB_REF if kind == "lgb" else CB_REF
    if not d <= TRUNC_TOL:
        sys.exit(f"[중단] 절단 시점 대조 실패: {MODEL_NAME[tag]} {s} {fold} 시드 {seed}의 {ref} 시점 예측과 {REF_TAG[tag]} 저장본 최대 차이 {d:.3e} kWh")
    t = time.time() - tw
    meta = make_seed_meta(now, {"seed": seed, "t_sec": round(t, 1), "fit_sec": round(t_fit, 1), "train_rows": int(tr_mask.sum()),
                                "trunc_diff_kwh": d, "trunc_ok": True, "power": f"{p0} → {power_str()}"})
    va.to_parquet(path, index=False)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME[tag], "set": s, "fold": fold, "seed": seed,
                       "train_rows": int(tr_mask.sum()), "fit_sec": round(t_fit, 1), "t_sec": round(t, 1), "trunc_diff_kwh": d,
                       "power_start": p0, "power_end": power_str()})
    done(f"{MODEL_NAME[tag]} {s} {fold} 시드 {seed} 저장: 학습+예측 {fmt(t)} (학습 {fmt(t_fit)}), 학습 {int(tr_mask.sum()):,}행, "
         f"{ref} 시점 = {REF_TAG[tag]} 저장본 (최대 차이 {d:.1e} kWh)")
    del va, vr, PR
    gc.collect()


def assemble(tag: str, s: str, f: str, paths: dict, now: dict) -> None:
    keys = ["site_id", "ts", "energy"]
    out = None
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            m = json.load(fh)
        if list(x.columns) != keys + [f"kwh_{sd}"] or {k: m.get(k) for k in now} != now or m.get("trunc_ok") is not True:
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
    if tag == STM_TAG:
        with open(meta_path(Q8.teacher_path(s, f)), encoding="utf-8") as fh:
            tm = json.load(fh)
        if saved.get("teacher_y_sha") != tm.get("y_teacher_sha") or saved.get("teacher_seed") != Q8.teacher_seed(s):
            sys.exit(f"[중단] 학생m 세트 파일의 교사 OOF가 저장본과 다름: {p}")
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
            continue
        train_seed(tag, cfg, F, gen_raw, smp, s, f, sd, q, now)
    assemble(tag, s, f, paths, now)


def train_student_cell(cfg, F, gen_raw, sites, smp, s: str, f: str, resume: bool) -> None:
    """학생m 한 칸: 저장된 교사 OOF(교사는 다시 학습하지 않음)로 정답을 바꾸고 → 시드 3개 → 세트 파일 → 정답을 되돌린다."""
    if os.path.exists(pred_path(STM_TAG, s, f)) and resume:
        set_meta_ok(STM_TAG, s, f)
        print(f"  학생m {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    if not os.path.exists(Q8.teacher_path(s, f)):
        sys.exit(f"[중단] 저장된 교사 OOF 없음 → 교사를 다시 학습하지 않고 멈춤: {Q8.teacher_path(s, f)}")
    check_y(F, False)
    m, yT, tmeta = Q8.run_teacher(cfg, F, sites, smp, s, f, resume=True)
    now = now_meta(STM_TAG, {"teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": tmeta["seed"]})
    y0 = Q8.set_student_y(F, m, yT)
    try:
        _, start, _ = fold_of(f)
        tr = ((F[17].ts < start) & ~F[17].exclude).to_numpy()
        if not np.array_equal(F[17].y.to_numpy(dtype="float32")[tr], yT[(~F[17].exclude.to_numpy())[m]]):
            sys.exit("[중단] 학생m 학습 행의 y가 교사 OOF와 다름")
        done(f"학생m 정답 교체: {s} {f} 학습 {int(tr.sum()):,}행의 y ← 저장된 교사 OOF ŷ_T (교사 시드 {tmeta['seed']}, 다시 학습하지 않음)")
        train_cell(STM_TAG, cfg, F, gen_raw, smp, s, f, resume, now)
    finally:
        F[17]["y"] = y0
    check_y(F, False)


# ---------------------------------------------------------------- 판정 보고
def bundle_w_p13(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) Sm·Cm 묶음 합 → (2) 50:50 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, Sm, Cm)."""
    gs = bundles(st, f, mirror, cap, tag=STM_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CBM_TAG)
    Q5.same_rows(gs, gc_)
    S, C = gs.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(S, C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C


def gate_from_log(log: pd.DataFrame, remaining: int | None = None) -> tuple[bool, str]:
    """[P13-SUB]·[SUB-1106] 생성 조건을 experiment_log로 확인한다: memo:학습량 P13 판정의 판정 등급·가드 위반 문구 + 로그 4칸으로 다시 계산한 A(P13 − P8).
    반환 (충족 여부, 설명). 기록이 없으면 충족 아님. remaining은 selftest에서만 넘긴다(기본은 submission_log로 센다)."""
    memo = log.loc[log.experiment == MEMO, "change"]
    if memo.empty:
        return False, f"{MEMO} 행 없음"
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    names = [(f"cv3p13:P13:{s}:{f}", f"cv3p8:P8:{s}:{f}") for s in RUN_SETS for f in JUDGE]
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
    return sub_gate(raw, bad, a_m, rem), (f"판정 {raw}, 가드 위반 {g.group(1)}, A {a_m:+.3f}M (로그 4칸, P13 − P8), 남은 제출 {rem}회 → 기준 "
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
            set_meta_ok(STM_TAG, s, f)
            set_meta_ok(CBM_TAG, s, f)
            Q8.set_meta_ok(s, f)
            gp, fp, rp, dp, S8, C8 = Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
            gm, fc, rc, dc, Sm, Cm = bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
            Q5.same_rows(gp, gm)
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
            fSm, fCm, fS8, fC8 = (dg_apply(v, s_, t, tb) for v in (Sm, Cm, S8, C8))
            wSm, wCm, wS8, wC8 = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fSm, fCm, fS8, fC8))
            SOLO[(s, f)] = {"학생m": wSm, "CatBoostm": wCm, "학생": wS8, "CatBoost": wC8}
            CORR[(s, f)] = {"학생m·CatBoostm": rho_mid(fSm, fCm, a_, gp.ts), "학생·CatBoost(P8)": rho_mid(fS8, fC8, a_, gp.ts),
                            "학생m·학생": rho_mid(fSm, fS8, a_, gp.ts), "CatBoostm·CatBoost": rho_mid(fCm, fC8, a_, gp.ts)}
            SPREAD[(s, f)] = 0.5 * (wSm + wCm) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P8+DG W (원)": f"{rp['W']:,.0f}", "P13+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rp['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rp['W']) / rp['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3p8:P8:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P8+DG")
    out(f"===== [P13] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: 0.5 × 학생m {STM_TAG}({LGB_ROUNDS}라운드) + 0.5 × CatBoostm {CBM_TAG}({CB_ITERS}회), 그 뒤 DG | 기준 P8+DG W = 로그 cv3p8 (1원 이내)")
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
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P13-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P13-SUB]·[SUB-1106] (A는 로컬 기준 P8+DG) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
        f"기각 아님 {raw != '기각'}, A {st['A']:+.3f}M → " + ("생성 조건 충족 → 사용자 사전 승인으로 제출 파일 생성·[P13-SUB] 점검 (제출은 안 함)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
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
    orows = [{"세트": s, "fold": f, "학생m − 학생 (M)": f"{(SOLO[(s, f)]['학생m'] - SOLO[(s, f)]['학생']) / M_:+.3f}",
              "CatBoostm − CatBoost (M)": f"{(SOLO[(s, f)]['CatBoostm'] - SOLO[(s, f)]['CatBoost']) / M_:+.3f}",
              **{f"한낮 상관 {k}": f"{v:.4f}" for k, v in CORR[(s, f)].items()}, "분산 효과 (M)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    out("\n=== (참고) 단독 + DG의 P8 쪽 단독 대비 ΔW, 한낮 오차 상관, 분산 효과 (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    solo_m = {k: float(np.mean([SOLO[c][k + "m"] - SOLO[c][k] for c in SOLO])) / M_ for k in ("학생", "CatBoost")}
    out("단독+DG ΔW 4칸 평균: 학생m − 학생 " + f"{solo_m['학생']:+.3f}M, CatBoostm − CatBoost {solo_m['CatBoost']:+.3f}M")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    out(f"분산 효과 0.5 × (W_Sm + W_Cm) − W_P13 평균 {spread_v:+.3f}M (P8 +2.853M)")
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간·절단 시점 대조 ===\n" + tm.to_string(index=False))
        tm_txt = "학습+예측 합 " + ", ".join(f"{k} {fmt(v)}" for k, v in tm.groupby("model", sort=False).t_sec.sum().items())
        out(tm_txt + f", 절단 시점 대조 최대 차이 {pd.to_numeric(tm.trunc_diff_kwh).max():.1e} kWh")
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p13:P13:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p13 또는 memo:학습량 P13 판정 행이 이미 있음 → 추가 안 함")
    text0 = (f"[P13] 0.5 × 학생m + 0.5 × CatBoostm, 결합 뒤 DG. P8에서 학생 LightGBM 600 → {LGB_ROUNDS}라운드, CatBoost 1200 → {CB_ITERS}회만 바꿈"
             "(G2 163열, 학생 정답 = 저장된 교사 OOF, 세트 시드 3개 중앙값)")
    log_experiment([(f"cv3p13:P13:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"])
                    for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p13.py: 기준 P8+DG(cv3_p8 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, 단독+DG 4칸 평균 학생m − 학생 {solo_m['학생']:+.3f}M·CatBoostm − CatBoost {solo_m['CatBoost']:+.3f}M, "
            "한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + f", 분산 효과 평균 {spread_v:+.3f}M" + (f", {tm_txt}" if tm_txt else "")
            + f", 절단 시점 대조(600·1200 = P8 저장본) 24회 모두 1e-6 kWh 이내. "
            f"[P13-SUB]·[SUB-1106](A는 로컬 기준 P8+DG) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}"
            + (" → 사용자 사전 승인으로 제출 파일 생성·점검(제출은 안 함)" if sg else ", 제출 파일 없음")
            + f". 진단 D1(cb7ebfb)·P12 결과를 본 뒤의 설계. 규칙 CLAUDE.md [P13] 2026-11-07 17:15 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p13 행 {len(names)}개와 {MEMO} 추가", flush=True)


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
        train_cell(CBM_TAG, cfg, F, gen_raw, smp, s, f, a.resume, now_meta(CBM_TAG))
    stop.set()
    del F
    gc.collect()
    done(f"4칸 학습 (학생m 12회, CatBoostm 12회)")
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
    print(f"\n===== cv3_p13 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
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
