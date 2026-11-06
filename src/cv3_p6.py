"""[P6] G2 목표를 GFS 청천 비율로 정규화한 G2t + CatBoost(P3 저장 예측) 50:50 결합, 그 뒤 DG.
규칙: CLAUDE.md [P6]·[P6-SUB]·[P6-LB] (2026-11-06 15:00 실행 전 고정, 커밋 68a7727). 설계·계산 순서: 그 커밋의 docs/PLAN_p6_20261106.md.
G2t = G2와 같은 163열·가중치 구조·LightGBM 설정·학습 행·mirror·시드에서 목표만 cfg "target": "cskt"(pipeline.cskt_denom)로 바꾼 모델.
기준은 P3+DG(cv3p3 저장 예측). CatBoost는 학습하지 않고 cv3p3 저장 예측 E4csF1G2cb를 그대로 쓴다.

    python src/cv3_p6.py --train --no-other-training             # 사전 확인 → G2t 12회 학습 (experiment_log 기록 없음)
    python src/cv3_p6.py --train --no-other-training --resume    # 저장된 시드는 읽어서 쓰고 남은 시드만 학습 (사전 확인은 다시 함)
    python src/cv3_p6.py --report-only                           # 저장된 예측으로 판정 보고만
    python src/cv3_p6.py --report-only --log                     # 판정 보고 + experiment_log 기록 (cv3p6:P6:<세트>:<fold>, memo:G2t 목표 정규화 P6 판정)
    python src/cv3_p6.py --check-only                            # 규칙·권역 표·버전·설정만 확인 (학습 없음)

피처 생성 시각·원천 종류: 입력은 G2와 같다. 예보 열은 D-1 10·17시 발행, 태양 계산은 수식, 달력은 ts, G1·G2 열은 src/gfs_features.py(−665분),
F1 열은 src/cv3_fx.py 머리말. 목표 분모의 ghi_cs는 태양 위치 수식, gfs_kt는 −665분(입력 열이라 누출 검사 범위 안). 새 피처·새 외부 자료·다운로드는 없다.
목표·비율·시드를 바꾸는 명령줄 인자는 없다. 제출 파일은 만들지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·목표 문구·권역 표 고정 확인, 버전(catboost 1.2.10, numpy 2.5.3, pandas 3.0.6, lightgbm 4.7.0, requirements.txt 20개 = 설치 버전), P3 CatBoost 설정(기본값 포함),
  전원 연결, selftest 전체 일치, 기준 P3+DG W = 로그 cv3p3 1원 이내(4칸 평균 129.914M), GFS manifest.csv SHA256 일치, E4 시드 42 fold1 재현,
  결측 위치가 설계와 같음, 누출 검사, 평가 구간 동적 검사(G2t 설정, F1~F4, 경고 W1~W4가 있으면 멈춤),
  G2 경로 확인(S1·fold2·시드 2024 재학습 = cv3g2 저장본, 최대 차이 1e-6 kWh. pipeline.py에 목표를 더한 뒤 cs 경로가 그대로인지 확인),
  목표 확인(학습 프레임에서 gfs_kt NaN 행의 d' = cs 분모, d' 유한·0.05 이상).
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2kt_<세트>_<fold>.parquet·.json, 시드별 ..._seed<시드>.parquet·.json,
  outputs/p6_fold_times.csv, p6_target_stats.csv, p6_status.txt, p6_run.log, p6_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, json, os, re, subprocess, sys, time, traceback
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
from cv3_p3 import FEATS_SHA, N_G2, feats_sha, meta_path, rho_mid
import cv3_p5 as Q5
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
import gfs_features as GF
from gfs_features import G2_REGIONS, G2_FEATS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
G2_TAG = "E4csF1G2"                   # cv3g2 저장 예측 (G2, cs 목표)
CB_TAG = C3.TAG                       # cv3p3 CatBoost 저장 예측 = "E4csF1G2cb" (새 학습 없음)
TAG = "E4csF1G2kt"                    # G2t 저장 예측
TARGET = "cskt"                       # pipeline.TARGET_DENOM 키
RULE_KEY = "[P6] G2 목표 GFS 정규화 결합 판정 (2026-11-06 15:00 실행 전 고정"
RULE_COMMIT = "68a7727"
TARGET_TEXT = ("목표: d' = max(ghi_cs ÷ 1000 × kt, 0.05), kt = gfs_kt(NaN이면 1), r' = clip(y ÷ d', 0, 3), 학습 가중치 = G2 가중치 × d', "
               "예측 = clip(r̂' × d', 0, 1.2) × 설비용량, 태양고도 ≤ 0이면 0.")
MEMO = "memo:G2t 목표 정규화 P6 판정"
P3_LOGS = [f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE]
P3_MEAN_M = 129.914
G2_CHECK_SEED, G2_CHECK_TOL = 2024, 1e-6
N_SUBMIT = 20                         # 리더보드 제출 총 횟수
SUB_RULE = ((7, -0.3), (5, -0.6), (3, -1.2))     # [SUB-1106] 남은 횟수 하한 → A 기준 (백만 원). 2회 이하는 새 후보에 쓰지 않음
SUB_KEEP = 2                          # 마지막 날 몫
SUB_LOG = f"{OUTD}/submission_log.csv"

TIMES = f"{OUTD}/p6_fold_times.csv"
TSTATS = f"{OUTD}/p6_target_stats.csv"
STATUS = f"{OUTD}/p6_status.txt"
AV_REPORT = f"{OUTD}/p6_availability_report.csv"
RUNLOG = f"{OUTD}/p6_run.log"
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


def seed_path(s: str, fold: str, seed: int) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}_seed{seed}.parquet"


def g2t_cfg(cfg: dict) -> dict:
    """G2 cfg → G2t cfg. 목표만 바뀐다."""
    if cfg.get("target") != "cs":
        raise ValueError(f"G2 cfg의 목표가 cs가 아님: {cfg.get('target')}")
    return {**cfg, "target": TARGET}


def meta_now(feats: list[str]) -> dict:
    """재사용 판단에 쓰는 현재 값."""
    return {"model": "G2t (cv3_seedsets.run_fold, LightGBM)", "target": TARGET, "cs_floor": P.CS_FLOOR, "ratio_max": P.CS_RATIO_MAX,
            "n_feats": len(feats), "feats_sha": feats_sha(feats)}


# ---------------------------------------------------------------- 판정·제출 수식 (판정에 쓰는 값은 이 함수들로만 계산한다)
def sub_threshold(remaining: int) -> float | None:
    """[SUB-1106] 판정 시점 남은 제출 횟수 → A 기준(백만 원). 남은 횟수가 2회 이하면 None(새 후보에 쓰지 않음)."""
    if remaining <= SUB_KEEP:
        return None
    for lo, thr in SUB_RULE:
        if remaining >= lo:
            return thr
    raise AssertionError(remaining)


def sub_gate(raw: str, guard_bad: list, a_m: float, remaining: int) -> bool:
    """[P6-SUB]·[SUB-1106] 제출 파일 생성 조건: 기각이 아님 + 가드 위반 없음 + A ≤ 0 + A ≤ 남은 횟수별 기준. 생성은 사용자 승인 뒤."""
    thr = sub_threshold(remaining)
    return thr is not None and raw != "기각" and not guard_bad and a_m <= 0 and a_m <= thr


def remaining_submissions(path: str = SUB_LOG) -> int:
    """submission_log.csv의 '제출 완료' 행에 적힌 회차(#n/20)로 남은 횟수를 센다. 회차가 1~n으로 이어지지 않으면 멈춘다."""
    lg = pd.read_csv(path, encoding="utf-8")
    done_ = lg[lg.check.astype(str).str.startswith("제출 완료")]
    nums = sorted(int(m.group(1)) for x in done_.method.astype(str) if (m := re.search(r"리더보드 제출 #(\d+)/20", x)))
    if nums != list(range(1, len(nums) + 1)) or len(nums) != len(done_):
        sys.exit(f"[중단] submission_log.csv의 제출 회차가 이어지지 않음: {nums}")
    return N_SUBMIT - len(nums)


def p3_mean_w(log: pd.DataFrame) -> float:
    return Q5.p3_mean_w(log)


def same_rows(*gs) -> None:
    Q5.same_rows(*gs)


def nan_masks(ts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(kt NaN 날, kt NaN 행). 날 = 그 대상일 ts 6~20의 gfs_kt가 모두 NaN(실행 없음), 행 = gfs_kt가 NaN인 시각 (gfs_features 설계 기준)."""
    t = pd.DatetimeIndex(ts)
    day, _, _ = GF.time_index(t)
    return ~GF.has_run(day), GF.expected_nan(t)["gfs_kt"]


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    if RULE_KEY not in text:
        sys.exit(f"[사전 확인 실패] CLAUDE.md에 규칙이 없음: {RULE_KEY}")
    if TARGET_TEXT not in text:
        sys.exit(f"[사전 확인 실패] 목표 정의가 CLAUDE.md [P6] 문구와 다름: {TARGET_TEXT}")
    if (P.CS_FLOOR, P.CS_RATIO_MAX) != (0.05, 3.0) or P.TARGET_DENOM.get(TARGET) is not P.cskt_denom or P.TARGET_DENOM.get("cs") is not P.cs_denom:
        sys.exit("[사전 확인 실패] pipeline 목표 상수·분모 함수가 규칙과 다름")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(C3.g2_cfg_plan())
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]
            or C3.BLEND_WEIGHT != 0.5 or "gfs_kt" not in f or "ghi_cs" not in f):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 비율 {C3.BLEND_WEIGHT}, 시드 {SETS}")
    done(f"규칙·권역 표 확인: 피처 {len(f)}개(ghi_cs·gfs_kt 포함), 비율 50:50, 시드 S1 {SETS['S1']}·S2 {SETS['S2']}, 목표 정의가 규칙 문구와 같음")
    done(f"버전: {Q5.check_versions()}")
    m = Q5.make_fit("p3", iterations=2)(pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=list("abc")).astype("float32"),
                                        np.random.default_rng(1).normal(size=200), None, 1)
    bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("p3"), "iterations": 2, "random_seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] P3 CatBoost 설정이 규칙과 다름: {bad}")
    done("P3 CatBoost 설정 확인 (기본값 포함, 저장 예측을 만든 설정)")


def check_store() -> None:
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(t, s, f) for t in (G2_TAG, CB_TAG) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 G2·CatBoost 예측 없음: {miss}")
    Wp = {(s, f): C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)[2]["W"] for s in RUN_SETS for f in JUDGE}
    check_log(Wp, {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    done(f"기준 P3+DG W = 로그 cv3p3 4개 (1원 이내), 4칸 평균 {p3_mean_w(log):.3f}M")


def target_stats(F: dict, fold: str) -> dict:
    """fold 학습 행(ts < 시작, exclude 아님, 태양고도 > 0)의 목표 통계. 학습 프레임 F[17] 기준(both 프레임도 ghi_cs·gfs_kt는 round 17 값)."""
    _, start, _ = fold_of(fold)
    x = F[17][((F[17].ts < start) & ~F[17].exclude).to_numpy()]
    d1, d0 = P.cskt_denom(x), P.cs_denom(x)
    y = x.y.to_numpy(dtype="float64")
    nan = x.gfs_kt.isna().to_numpy()
    floor1 = d1 <= P.CS_FLOOR
    return {"fold": fold, "train_rows": len(x), "kt_nan_pct": round(nan.mean() * 100, 3), "kt_mean": round(float(np.nanmean(x.gfs_kt.to_numpy(dtype="float64"))), 4),
            "d_floor_pct": round(floor1.mean() * 100, 3), "d_floor_only_pct": round((floor1 & (d0 > P.CS_FLOOR)).mean() * 100, 3),
            "cs_floor_pct": round((d0 <= P.CS_FLOOR).mean() * 100, 3),
            "r_clip3_pct": round((y / d1 > P.CS_RATIO_MAX).mean() * 100, 3), "cs_r_clip3_pct": round((y / d0 > P.CS_RATIO_MAX).mean() * 100, 3),
            "d_ratio_median": round(float(np.median(d1 / d0)), 4)}


def target_check(F: dict) -> None:
    """학습 프레임 전체에서: gfs_kt NaN 행의 d'가 cs 분모와 비트 단위로 같고, d'가 유한하며 0.05 이상. 그리고 fold별 목표 통계를 남긴다."""
    x = F[17]
    d1, d0 = P.cskt_denom(x), P.cs_denom(x)
    nan = x.gfs_kt.isna().to_numpy()
    if not (np.isfinite(d1).all() and (d1 >= P.CS_FLOOR).all()):
        sys.exit("[사전 확인 실패] 목표 분모 d'에 유한하지 않거나 0.05 미만인 값이 있음")
    if not np.array_equal(d1[nan], d0[nan]):
        sys.exit("[사전 확인 실패] gfs_kt NaN 행의 d'가 cs 분모와 다름")
    if not np.array_equal(nan, GF.expected_nan(x.ts)["gfs_kt"]):
        sys.exit("[사전 확인 실패] 학습 프레임 gfs_kt 결측 위치가 설계와 다름")
    rows = [target_stats(F, f) for f in JUDGE]
    if not os.path.exists(TSTATS):
        pd.DataFrame(rows).to_csv(TSTATS, index=False, encoding="utf-8-sig")
    done(f"목표 확인: 학습 프레임 {len(x):,}행, gfs_kt NaN {int(nan.sum()):,}행의 d' = cs 분모, d' 유한·≥ 0.05 | "
         + "; ".join(f"{r['fold']} 학습 {r['train_rows']:,}행 kt NaN {r['kt_nan_pct']}%, d' 하한 {r['d_floor_pct']}%(cs {r['cs_floor_pct']}%), "
                     f"r' 3 자르기 {r['r_clip3_pct']}%(cs {r['cs_r_clip3_pct']}%)" for r in rows))


def g2_path_check(cfg, F, gen_raw, smp) -> None:
    """G2(cs 목표) 경로가 pipeline 수정 뒤에도 cv3g2와 같은지: S1·fold2·시드 2024를 다시 학습해 저장본 kwh_2024와 비교한다."""
    t0 = time.time()
    _, start, end = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, start, end, smp)
    d = Q5.compare_g2(va, load_saved(G2_TAG, "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t0)})")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임, 실측 프레임, G2 cfg)를 돌려준다."""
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
    cfg_t = g2t_cfg(cfg)
    if P.feats_for(cfg_t) != P.feats_for(cfg):
        sys.exit("[사전 확인 실패] G2t 피처가 G2와 다름")
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}")
    P.check_no_leak(P.feats_for(cfg_t), cfg_t, F, PR, where="P6 사전 확인")
    done(f"누출 검사 통과: 입력 {len(P.feats_for(cfg_t))}개(목표 분모 ghi_cs·gfs_kt 포함), 외부 열 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")
    if not np.array_equal(PR[17].gfs_kt.isna().to_numpy(), GF.expected_nan(PR[17].ts)["gfs_kt"]):
        sys.exit("[사전 확인 실패] 평가 프레임 gfs_kt 결측 위치가 설계와 다름")

    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg_t, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (G2t 설정)")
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
    target_check(F)
    g2_path_check(cfg, F, gen_raw, smp)
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 학습
def log_time(row: dict) -> None:
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", **row})


def train_seed(cfg_t, F, gen_raw, smp, s: str, fold: str, seed: int, path: str) -> float:
    """G2t 시드 하나 학습 → 예측·설정 저장. 반환 학습+예측 초 (프레임 준비 제외)."""
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    _, start, end = fold_of(fold)
    tw, p0 = time.time(), power_str()
    n = int(((F[17].ts < start) & ~F[17].exclude).sum())
    print(f"  학습 시작: G2t {s} {fold} 시드 {seed} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    va = run_fold(cfg_t, [seed], F, gen_raw, start, end, smp)
    va = va[["site_id", "ts", "energy", f"kwh_{seed}"]]
    va.to_parquet(path, index=False)
    t = time.time() - tw
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump({**meta_now(P.feats_for(cfg_t)), "seed": seed, "t_sec": round(t, 1), "rule_commit": RULE_COMMIT}, fh, ensure_ascii=False, indent=1)
    p1 = power_str()
    log_time({"set": s, "fold": fold, "seed": seed, "train_rows": n, "t_sec": round(t, 1), "power_start": p0, "power_end": p1})
    done(f"G2t {s} {fold} 시드 {seed} 저장: 학습+예측 {fmt(t)}, 학습 {n:,}행, 전원 {p0}→{p1}")
    del va
    gc.collect()
    return t


def assemble(s: str, f: str, paths: dict, now: dict) -> None:
    """시드별 저장본 → cv3g2와 같은 형식의 세트 파일과 설정 .json. 행이나 설정이 어긋나면 멈춘다."""
    keys = ["site_id", "ts", "energy"]
    out = None
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        if list(x.columns) != keys + [f"kwh_{sd}"]:
            sys.exit(f"[중단] 시드 저장본 열이 예상과 다름: {paths[sd]}")
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            m = json.load(fh)
        if {k: m.get(k) for k in now} != now:
            sys.exit(f"[중단] 시드 {sd} 저장본 설정이 현재와 다름: {m}")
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
        json.dump({**now, "seeds": SETS[s], "rule_commit": RULE_COMMIT}, fh, ensure_ascii=False, indent=1)
    done(f"G2t {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(s: str, f: str) -> None:
    """세트 파일의 설정 .json이 현재 목표·피처와 같아야 한다 (보고·재사용 전에)."""
    p = pred_path(TAG, s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    want = {k: v for k, v in meta_now([]).items() if k not in ("n_feats", "feats_sha")}
    if {k: saved.get(k) for k in want} != want or saved.get("n_feats") != N_G2 or saved.get("feats_sha") != FEATS_SHA or saved.get("seeds") != SETS[s]:
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")


def train_all(cfg, F, gen_raw, smp, resume: bool) -> None:
    """G2t 12회: 세트 S1·S2 × fold2·3 × 시드 3개. 저장본은 resume일 때만 읽어서 쓴다."""
    cfg_t = g2t_cfg(cfg)
    now = meta_now(P.feats_for(cfg_t))
    stop = start_watchdog(check=power_ok, note=False)
    for s in RUN_SETS:
        for f in JUDGE:
            if os.path.exists(pred_path(TAG, s, f)):
                if not resume:
                    sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(TAG, s, f)}")
                set_meta_ok(s, f)
                print(f"  G2t {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
                continue
            paths = {}
            for sd in SETS[s]:
                q = seed_path(s, f, sd)
                paths[sd] = q
                if os.path.exists(q):
                    if not resume:
                        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
                    print(f"  G2t {s} {f} 시드 {sd}: 저장본 사용", flush=True)
                    continue
                train_seed(cfg_t, F, gen_raw, smp, s, f, sd, q)
            assemble(s, f, paths, now)
    stop.set()


# ---------------------------------------------------------------- 판정 보고
def bundle_w_p6(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) G·C 묶음 합 → (2) 50:50 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, G 묶음 합, C 묶음 합)."""
    gt = bundles(st, f, mirror, cap, tag=TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CB_TAG)
    same_rows(gt, gc_)
    G, C = gt.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(G, C), s_, years(gt.ts), tb)
    return gt, fc, settle(gt[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gt, fc, smp), G, C


def report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    W, D, RES, BD, GTW, G2W, CORR, SPREAD, NAND, NANR = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            set_meta_ok(s, f)
            gb, fb, rb, db, Cold = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
            gt, fc, rc, dc, G, C = bundle_w_p6(s, f, par, mirror, cap, smp, smp_df)
            same_rows(gb, gt)
            if not np.array_equal(C, Cold):
                sys.exit("[중단] P6의 CatBoost 묶음 합이 P3와 다름")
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
            nd, nr = nan_masks(gb.ts)
            NAND[(s, f)] = (float(dw[nd].sum()), int(pd.DatetimeIndex(gb.ts[nd] - pd.Timedelta(hours=1)).normalize().nunique()))
            NANR[(s, f)] = float(dw[nr].sum())
            s_, tb, _ = par[f]
            t = years(gb.ts)
            base = gb[["group", "ts", "actual"]]
            fgt, fcb, fg2 = dg_apply(G, s_, t, tb), dg_apply(C, s_, t, tb), dg_apply(gb.forecast.to_numpy(dtype="float64"), s_, t, tb)
            GTW[(s, f)], G2W[(s, f)] = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fgt, fg2))
            WCB = settle(base.assign(forecast=fcb), smp_df)["W"]
            CORR[(s, f)] = {"G2t·CatBoost": rho_mid(fgt, fcb, a, gb.ts), "G2·CatBoost": rho_mid(fg2, fcb, a, gb.ts), "G2t·G2": rho_mid(fgt, fg2, a, gb.ts)}
            SPREAD[(s, f)] = 0.5 * (GTW[(s, f)] + WCB) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P3+DG W (원)": f"{rb['W']:,.0f}", "P6+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    check_log({(s, f): G2W[(s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "단독 G2+DG")
    print(f"\n후보: 0.5 × G2t(목표 {TARGET}, 저장 예측 {TAG}) + 0.5 × CatBoost(저장 예측 {CB_TAG}), 그 뒤 DG | 기준 P3+DG W = 로그 cv3p3 (1원 이내)")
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
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P6-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    print(f"[P6-SUB]·[SUB-1106] 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, 기각 아님 {raw != '기각'}, "
          f"A {st['A']:+.3f}M → " + ("생성 조건 충족 → 생성 여부는 사용자가 정함 (이번 실행에서는 만들지 않음)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))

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
    print("\n=== (참고) kt NaN 날·행의 ΔW ===")
    nrows = [{"세트": s, "fold": f, "NaN 날 수": NAND[(s, f)][1], "NaN 날 ΔW (원)": f"{NAND[(s, f)][0]:+,.0f}",
              "fold ΔW 대비 %": (f"{NAND[(s, f)][0] / dws[s][f] * 100:+.2f}" if dws[s][f] else "NA"), "NaN 행 ΔW (원)": f"{NANR[(s, f)]:+,.0f}"}
             for f in JUDGE for s in RUN_SETS]
    print(pd.DataFrame(nrows).to_string(index=False))
    nan_days_total = sum(v[1] for v in NAND.values())
    print("\n=== (참고) 단독 G2t + DG, 4칸 ===")
    orows = [{"세트": s, "fold": f, "G2t+DG W": f"{GTW[(s, f)]:,.0f}", "G2+DG W": f"{G2W[(s, f)]:,.0f}", "G2t − G2": f"{GTW[(s, f)] - G2W[(s, f)]:+,.0f}",
              "한낮 상관 G2t·CatBoost": f"{CORR[(s, f)]['G2t·CatBoost']:.4f}", "한낮 상관 G2·CatBoost": f"{CORR[(s, f)]['G2·CatBoost']:.4f}",
              "한낮 상관 G2t·G2": f"{CORR[(s, f)]['G2t·G2']:.4f}", "분산 효과 (백만 원)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    print(pd.DataFrame(orows).to_string(index=False))
    gt_g2 = {f: float(np.mean([GTW[(s, f)] - G2W[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    print("G2t 단독+DG ΔW (두 세트 평균, G2+DG 대비, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in gt_g2.items()) + f" | 평균 {np.mean(list(gt_g2.values())):+.3f}")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    print("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + " (P3 판정 때 G2·CatBoost 0.960)")
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    print(f"분산 효과 0.5 × (W_G2t + W_CatBoost) − W_P6 평균 {spread_v:+.3f}M (P3 때 +1.562M)")
    ts_txt = ""
    if os.path.exists(TSTATS):
        tsd = pd.read_csv(TSTATS, encoding="utf-8-sig")
        print("\n=== (참고) 학습 목표 통계 (학습 행, 태양고도 > 0, %) ===\n" + tsd.to_string(index=False))
        ts_txt = "; ".join(f"{r.fold} kt NaN {r.kt_nan_pct}%, d' 하한 {r.d_floor_pct}%(cs {r.cs_floor_pct}%), r' 3 자르기 {r.r_clip3_pct}%(cs {r.cs_r_clip3_pct}%)"
                           for r in tsd.itertuples())
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("\n=== (참고) 학습 시간 ===\n" + tm.to_string(index=False))
        tm_txt = f"학습+예측 합 {fmt(tm.t_sec.astype(float).sum())}"
        print(tm_txt)

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    names = [f"cv3p6:P6:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p6 또는 memo:G2t 목표 정규화 P6 판정 행이 이미 있음 → 추가 안 함")
    text0 = ("[P6] 0.5 × G2t(G2 163열에서 목표만 d' = max(ghi_cs/1000 × gfs_kt, 0.05)로 바꾼 LightGBM, 세트 시드 3개 중앙값) "
             "+ 0.5 × CatBoost(cv3p3 저장 예측), 결합 뒤 DG")
    log_experiment([(f"cv3p6:P6:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p6.py: 기준 P3+DG(cv3p3), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 S1 {ref['S1'] / M_:+.3f}M, S2 {ref['S2'] / M_:+.3f}M, 두 세트 평균 {ref_mean / M_:+.3f}M, "
            f"G2t 단독+DG ΔW G2 대비 " + "/".join(f"{gt_g2[f]:+.3f}" for f in JUDGE) + ", 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items())
            + f", 분산 효과 평균 {spread_v:+.3f}M, kt NaN 날 {nan_days_total}일(4칸 합)"
            + (f", 목표 통계 {ts_txt}" if ts_txt else "") + (f", {tm_txt}" if tm_txt else "") + ". "
            f"[P6-SUB]·[SUB-1106] 판정 시점 남은 제출 {rem}회 → 기준 {('없음(새 후보에 안 씀)' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}, "
            f"제출 파일은 만들지 않음(생성은 사용자 승인 뒤). 비율 50:50·목표 정의는 고정이다. "
            f"사전 확인 모두 통과, 동적 검사 실패·경고 없음. 규칙은 CLAUDE.md [P6] 2026-11-06 15:00 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p6 행 {len(names)}개와 {MEMO} 추가")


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
        check_store()
        print(f"남은 제출 {remaining_submissions()}회 → [SUB-1106] A 기준 {sub_threshold(remaining_submissions())}M")
        return
    par = dg_params(sites, cap)
    if a.train:
        if not a.no_other_training:
            sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        exist = [seed_path(s, f, sd) for s in RUN_SETS for f in JUDGE for sd in SETS[s] if os.path.exists(seed_path(s, f, sd))]
        if exist and not a.resume:
            sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train_all(cfg, F, gen_raw, smp, a.resume)
        del F, gen_raw
        gc.collect()
        done("학습")
    report(par, mirror, cap, smp, smp_df, log, a.log and not a.train)
    done("판정 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="사전 확인 → G2t 12회 학습 → 보고 (기록 없음)")
    ap.add_argument("--report-only", action="store_true", help="저장된 예측으로 판정 보고만")
    ap.add_argument("--log", action="store_true", help="--report-only와 함께: experiment_log 기록")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 시드만 학습")
    ap.add_argument("--check-only", action="store_true", help="규칙·권역 표·버전·설정만 확인 (학습 없음)")
    a = ap.parse_args()
    if sum([a.train, a.report_only, a.check_only]) != 1:
        ap.error("--train, --report-only, --check-only 중 하나만")
    if a.check_only:
        run(a)
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    print(f"\n===== cv3_p6 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
    status("시작 (" + ("학습" if a.train else "보고") + (", 이어서" if a.resume else "") + (", 기록" if a.log else "") + ")")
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
