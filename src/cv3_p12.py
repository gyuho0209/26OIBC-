"""[P12] B 운량 round 17 지연 5열(wb_cloud_lag1~5). 1단계 G2b 대리 시험 → 2단계 0.5 × 학생b + 0.5 × CatBoostb + DG, 기준 P8+DG.
규칙: CLAUDE.md [P12-SCREEN]·[P12]·[P12-SUB]·[P12-LB] (2026-11-07 16:30 실행 전 고정, 커밋 95e594d). 설계·계산 순서: 그 커밋의 docs/PLAN_p12_20261107.md.
진단 D1~D3(cb7ebfb)·D2 후속(250d636)을 본 뒤의 설계다.

    python src/cv3_p12.py --run --no-other-training           # 사전 확인 → 1단계 G2b 6회 → 선별 보고 → 통과 + 사전 승인 표시면 2단계 24회 → 판정 v2 보고 (기록 없음)
    python src/cv3_p12.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p12.py --screen-report [--log]             # 저장본으로 선별 보고 (--log: 1단계에서 닫을 때 experiment_log memo)
    python src/cv3_p12.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p12:P12:<세트>:<fold>, memo:B 운량 지연 P12 판정)
    python src/cv3_p12.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)

피처 생성 시각·원천 종류:
  wb_cloud_lagk (k = 1~5) : 발전소 wb_station의 B 예보 round 17 wb_cloud(ts − k시간). round 17 = 대상일 D−1 17:00 발행 → 원천 시각 −420분,
                            원천 종류 forecast_B (기존 B round 17 열과 같다). (ts − k)의 대상일((ts − k − 1시간)의 날짜)이 행의 대상일과 다르면 NaN이라
                            모든 값이 그 대상일의 같은 발행분이다. round 17 칸이 비면 NaN이고 round 10·다른 관측소·다른 발행분으로 채우지 않는다.
                            재료는 data/processed/forecast_wb_{train,test}.parquet의 round 17 행(모델 입력과 같은 정리본).
  나머지 163열은 G2와 같다(예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  평가 구간 실적·SMP는 읽지 않는다. 새 외부 자료·패키지·다운로드는 없다.
학습: G2b·학생b는 pipeline.train_predict(cv3_seedsets.run_fold와 같은 호출, LightGBM), CatBoostb는 cv3_p3.run_seed(fit hook). pipeline.py는 고치지 않는다.
  학생b의 학습 정답은 저장된 교사 OOF(data/processed/p8_teacher_oof_<세트>_<fold>.parquet)를 그대로 쓴다(cv3_p8.run_teacher의 저장본 경로, 교사는 다시 학습하지 않는다).
지연 범위·열·비율·시드·문턱을 바꾸는 명령줄 인자는 없다. 제출 파일은 만들지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_{E4csF1G2b,E4csF1G2dsb,E4csF1G2cbb}_<세트>_<fold>[_seed<시드>].parquet·.json,
  outputs/p12_fold_times.csv, p12_screen.txt, p12_report.txt, p12_status.txt, p12_run.log, p12_availability_report.csv.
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
                    Tee, append_csv, attach_fx, bundle_w, dg_params, make_cfg as fx_make_cfg, start_watchdog)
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
G2_TAG = "E4csF1G2"                   # cv3g2 저장 예측 (1단계 기준)
CB_TAG = C3.TAG                       # cv3p3 CatBoost 저장 예측 "E4csF1G2cb" (기준 P8의 CatBoost 몫, 참고 비교)
ST_TAG = Q8.TAG                       # cv3_p8 학생 저장 예측 "E4csF1G2ds" (기준 P8의 학생 몫, 참고 비교)
G2B_TAG, STB_TAG, CBB_TAG = "E4csF1G2b", "E4csF1G2dsb", "E4csF1G2cbb"
LAGS = (1, 2, 3, 4, 5)
LAG_FEATS = [f"wb_cloud_lag{k}" for k in LAGS]
LAG_KIND = ("forecast_B",)
LAG_SRC = -420                        # round 17 = D−1 17:00 발행
N_B = N_G2 + len(LAG_FEATS)           # 168
FEATS_SHA_B = "0060184d30f89f090532da1b75f47a7241298c833d280ca71f513bf4621c3f5a"   # 168열 이름·순서 (2026-11-07 구현 때 고정, CLAUDE.md 정정 표시)
RULE_KEY = "[P12-SCREEN] B 운량 지연 열 1단계 대리 선별 (2026-11-07 16:30 실행 전 고정"
RULE_KEY2 = "[P12] B 운량 지연 열 결합 판정 (2026-11-07 16:30 실행 전 고정"
RULE_COMMIT = "95e594d"
LAG_TEXT = "새 열 5개: wb_cloud_lag1 ~ wb_cloud_lag5 = 발전소 wb_station의 round 17 wb_cloud(ts − k시간), k = 1~5"
FILL_TEXT = "round 17 칸이 비면 NaN이며 round 10·다른 관측소·다른 발행분으로 채우지 않는다"
SRC_TEXT = "원천 시각 −420분(기존 B round 17과 같음), 원천 종류 forecast_B(cfg extra_kind로 등록)"
SCREEN_TEXT = "선별 문턱: 두 칸 평균 ΔW < −500,000원일 때만 2단계로 간다"
BLEND_TEXT = "P12 = 0.5 × 학생b + 0.5 × CatBoostb, 그 뒤 DG"
STAGE2_TEXT = "(→ 2026-11-07 사용자 사전 승인: 1단계가 문턱(두 칸 평균 < −500,000원)을 통과하면 승인 없이 2단계를 이어서 실행하고 판정까지 기록한다"
SCREEN_THR = -500_000.0               # 원. 두 칸 평균이 미만(<)이면 통과, −500,000원 정확히는 불통과
SCREEN_CELLS = [("S1", "fold2"), ("S1", "fold3")]
STAGE2_CELLS = [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")]
P8_MEAN_M = 129.459
G2_CHECK_SEED = 2024
MEMO = "memo:B 운량 지연 P12 판정"
MEMO_SCREEN = "memo:B 운량 지연 P12 선별 판정"
MODEL_NAME = {G2B_TAG: "G2b", STB_TAG: "학생b", CBB_TAG: "CatBoostb"}

TIMES = f"{OUTD}/p12_fold_times.csv"
SCREEN_OUT = f"{OUTD}/p12_screen.txt"
REPORT_OUT = f"{OUTD}/p12_report.txt"
STATUS = f"{OUTD}/p12_status.txt"
AV_REPORT = f"{OUTD}/p12_availability_report.csv"
RUNLOG = f"{OUTD}/p12_run.log"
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


# ---------------------------------------------------------------- 판정에 쓰는 수식 (이 함수들로만 계산한다)
def screen_pass(mean_dw: float) -> bool:
    """[P12-SCREEN] 두 칸 평균 ΔW(원, G2b+DG − G2+DG) < −500,000원이면 통과. −500,000원 정확히는 불통과."""
    return bool(mean_dw < SCREEN_THR)


# ---------------------------------------------------------------- 지연 열 (학습·평가 공용)
def round_table(f: pd.DataFrame, rnd: int) -> pd.DataFrame:
    """forecast_wb 행 → 한 round의 (wb_station, ts, wb_cloud). 다른 round는 버린다. (관측소, ts) 중복이 있으면 멈춘다."""
    x = f.loc[f["round"] == rnd, ["wb_station", "ts", "wb_cloud"]].copy()
    x["ts"] = x.ts.dt.as_unit("us")
    if x.duplicated(["wb_station", "ts"]).any():
        raise AssertionError(f"[지연 열] round {rnd} 예보에 (관측소, ts) 중복이 있음")
    return x.reset_index(drop=True)


def load_round(part: str, rnd: int) -> pd.DataFrame:
    f = pd.read_parquet(f"{P.PROC}/forecast_wb_{part}.parquet", columns=["wb_station", "round", "ts", "wb_cloud"])
    return round_table(f, rnd)


def lag_values(station: np.ndarray, ts, table17: pd.DataFrame) -> dict:
    """행마다 wb_cloud_lagk = table17의 (그 관측소, ts − k시간) 값. 행의 시각 h(00시는 24)가 h ≤ k이면 (ts − k)가 전날 대상일이라 NaN.
    table17에 칸이 없거나 값이 NaN이면 NaN (채우지 않는다). 관측소가 표에 없으면 NaN."""
    H = pd.Timedelta(hours=1)
    keys = pd.Index(sorted(table17.wb_station.unique()))
    t0 = table17.ts.min()
    n = int((table17.ts.max() - t0) // H) + 1
    G = np.full((len(keys), n), np.nan)
    G[keys.get_indexer(table17.wb_station), np.asarray((table17.ts - t0) // H, dtype=np.int64)] = table17.wb_cloud.to_numpy(dtype="float64")
    t = pd.DatetimeIndex(ts).as_unit("us")
    ps = keys.get_indexer(pd.Index(station))
    base = np.asarray((t - t0) // H, dtype=np.int64)
    h = np.where(t.hour == 0, 24, t.hour)
    out = {}
    for k in LAGS:
        pos = base - k
        ok = (ps >= 0) & (pos >= 0) & (pos < n) & (h > k)
        v = np.full(len(t), np.nan)
        v[ok] = G[ps[ok], pos[ok]]
        out[f"wb_cloud_lag{k}"] = v
    return out


def attach_lag(FR: dict, table17: pd.DataFrame, sites: pd.DataFrame) -> dict:
    """FR[17]에 지연 5열을 붙이고(행 순서 유지) {열: 원천 시각}을 돌려준다. attach_fx·attach_gfs처럼 FR[17]만 쓰며 both_frame이 그대로 가져간다."""
    if not (FR[17].site_id.equals(FR[10].site_id) and FR[17].ts.equals(FR[10].ts)):
        raise AssertionError("round 17·10 프레임 행이 다름")
    dup = sorted(set(LAG_FEATS) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    st = FR[17].site_id.map(sites.set_index("site_id").wb_station)
    if st.isna().any():
        raise AssertionError("sites.csv에 wb_station이 없는 발전소 행")
    add = pd.DataFrame(lag_values(st.to_numpy(), FR[17].ts, table17), index=FR[17].index)[LAG_FEATS]
    FR[17] = pd.concat([FR[17], add], axis=1)
    return {c: (LC.issue_minutes(17) if FR[17][c].notna().any() else None) for c in LAG_FEATS}


def check_lag(frame17: pd.DataFrame, sites: pd.DataFrame, table17: pd.DataFrame, table10: pd.DataFrame, where: str) -> dict:
    """attach_lag와 다른 방법(키 병합)으로 다시 계산해 값·NaN 위치가 정확히 같은지 본다. round 10에만 값이 있는 칸이 NaN인지도 본다.
    반환 열별 집계 {nan_time: 대상일 조건, nan_r17: round 17 빈칸, r10_only: round 10에만 있는 칸, nan: 전체 NaN, rows}."""
    st = frame17.site_id.map(sites.set_index("site_id").wb_station).reset_index(drop=True)
    ts = frame17.ts.reset_index(drop=True)
    d0 = P.target_date(ts).to_numpy()
    t17, t10 = table17.rename(columns={"wb_cloud": "v"}), table10.rename(columns={"wb_cloud": "v"})
    out = {}
    for k in LAGS:
        c = f"wb_cloud_lag{k}"
        tk = ts - pd.Timedelta(hours=k)
        same = P.target_date(tk).to_numpy() == d0
        q = pd.DataFrame({"wb_station": st, "ts": tk})
        v17 = q.merge(t17, on=["wb_station", "ts"], how="left").v.to_numpy(dtype="float64")
        v10 = q.merge(t10, on=["wb_station", "ts"], how="left").v.to_numpy(dtype="float64")
        want = np.where(same, v17, np.nan)
        got = frame17[c].to_numpy(dtype="float64")
        if len(want) != len(got) or not np.array_equal(want, got, equal_nan=True):
            raise AssertionError(f"[지연 열 불일치] {where} {c}: 다른 행 {int((~((want == got) | (np.isnan(want) & np.isnan(got)))).sum()):,}개")
        r10_only = same & np.isnan(v17) & ~np.isnan(v10)
        if (~np.isnan(got[r10_only])).any():
            raise AssertionError(f"[지연 열] {where} {c}: round 10 값이 들어간 칸이 있음")
        out[c] = {"nan_time": int((~same).sum()), "nan_r17": int((same & np.isnan(v17)).sum()), "r10_only": int(r10_only.sum()),
                  "nan": int(np.isnan(got).sum()), "rows": int(len(got))}
    return out


def lag_cfg(cfg: dict, src: dict) -> dict:
    """G2 cfg → G2b cfg: 지연 5열을 뒤에 붙이고 원천 시각·종류를 등록한다."""
    if set(LAG_FEATS) & set(cfg.get("extra", [])):
        raise ValueError("이미 지연 열이 있는 cfg")
    return {**cfg, "extra": list(cfg["extra"]) + LAG_FEATS, "extra_src": {**cfg["extra_src"], **{c: src[c] for c in LAG_FEATS}},
            "extra_kind": {**cfg["extra_kind"], **{c: LAG_KIND for c in LAG_FEATS}}}


def cfg_plan_b() -> dict:
    return lag_cfg(C3.g2_cfg_plan(), {c: LAG_SRC for c in LAG_FEATS})


def check_feats_b(cfg_b: dict, cfg_g2: dict) -> list[str]:
    fb = P.feats_for(cfg_b)
    if (len(fb) != N_B or feats_sha(fb) != FEATS_SHA_B or fb[:N_G2] != P.feats_for(cfg_g2) or feats_sha(fb[:N_G2]) != FEATS_SHA
            or fb[N_G2:] != LAG_FEATS or "teacher_obs" in cfg_b):
        raise ValueError(f"G2b 피처가 규칙과 다름: {len(fb)}개")
    return fb


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in (RULE_KEY, RULE_KEY2, LAG_TEXT, FILL_TEXT, SRC_TEXT, SCREEN_TEXT, BLEND_TEXT):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    try:
        fb = check_feats_b(cfg_plan_b(), C3.g2_cfg_plan())
    except ValueError as e:
        sys.exit(f"[사전 확인 실패] {e}")
    if SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777] or C3.BLEND_WEIGHT != 0.5 or LAG_SRC != LC.issue_minutes(17):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 시드 {SETS}, 비율 {C3.BLEND_WEIGHT}, 원천 {LAG_SRC}")
    done(f"규칙 확인: 피처 {len(fb)}개(앞 {N_G2}개 = G2 해시, 뒤 {LAG_FEATS}), 168열 해시 {FEATS_SHA_B[:16]}…, 원천 {LAG_SRC}분·종류 {LAG_KIND[0]}, "
         f"1단계 문턱 두 칸 평균 < {SCREEN_THR:,.0f}원, 2단계 비율 0.5·0.5")
    done(f"버전: {Q5.check_versions()}")
    m = Q5.make_fit("p3", iterations=2)(pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=list("abc")).astype("float32"),
                                        np.random.default_rng(1).normal(size=200), None, 1)
    bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("p3"), "iterations": 2, "random_seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] P3 CatBoost 설정이 규칙과 다름: {bad}")
    done("P3 CatBoost 설정 확인 (기본값 포함, 저장 예측을 만든 설정)")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임(지연 열 붙음), 실적, G2 cfg, G2b cfg)."""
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
    Q9.check_p8_base(par, mirror, cap, smp, smp_df, log)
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
    if len(P.feats_for(cfg)) != N_G2 or feats_sha(P.feats_for(cfg)) != FEATS_SHA or "teacher_obs" in cfg:
        sys.exit("[사전 확인 실패] G2 피처 이름·순서가 다르거나 교사 플래그가 있음")
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2")
    # 지연 열
    t2 = time.time()
    tab = {(p, r): load_round(p, r) for p in ("train", "test") for r in (17, 10)}
    lsrc_tr = attach_lag(F, tab[("train", 17)], sites)
    lsrc_te = attach_lag(PR, tab[("test", 17)], sites)
    st_tr = check_lag(F[17], sites, tab[("train", 17)], tab[("train", 10)], "학습 프레임")
    st_te = check_lag(PR[17], sites, tab[("test", 17)], tab[("test", 10)], "평가 프레임")
    lsrc = {c: LC.mx(lsrc_tr[c], lsrc_te[c]) for c in LAG_FEATS}
    if any(v != LAG_SRC for v in lsrc.values()):
        sys.exit(f"[사전 확인 실패] 지연 열 원천 시각이 {LAG_SRC}분이 아님: {lsrc}")
    cfg_b = lag_cfg(cfg, lsrc)
    try:
        fb = check_feats_b(cfg_b, cfg)
    except ValueError as e:
        sys.exit(f"[사전 확인 실패] {e}")
    done(f"지연 열 생성·값 확인 {fmt(time.time() - t2)}: 키 병합으로 다시 계산한 값·NaN 위치가 학습·평가 프레임 모두 같음, round 10에만 있는 칸 → NaN")
    for nm, stt in (("학습", st_tr), ("평가", st_te)):
        print(f"  {nm} 프레임 지연 열 NaN (행 {next(iter(stt.values()))['rows']:,}): " + ", ".join(
            f"lag{k} {v['nan']:,}(대상일 {v['nan_time']:,}·r17 빈칸 {v['nan_r17']:,}·r10에만 {v['r10_only']:,})" for k, v in zip(LAGS, stt.values())), flush=True)
    P.check_no_leak(fb, cfg_b, F, PR, where="P12 사전 확인")
    try:
        P.check_no_leak(fb, lag_cfg(cfg, {c: -419 for c in LAG_FEATS}), F, PR, where="P12 사전 확인 (일부러 −419)")
    except AssertionError:
        pass
    else:
        sys.exit("[사전 확인 실패] 원천 시각 −419로 등록한 지연 열이 누출 검사를 통과함")
    done(f"누출 검사 통과: 입력 {len(fb)}개(지연 열 원천 {LAG_SRC}분·종류 {LAG_KIND[0]}), −419로 바꾼 시험 cfg는 실패")
    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg_b, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (G2b 설정)")
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음:", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과 (G2b 168열): 실패 없음, 경고 없음")
    del PR
    gc.collect()
    t3 = time.time()
    _, s2, e2 = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, s2, e2, smp)
    d = Q5.compare_g2(va, load_saved(G2_TAG, "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    if P.fit.__name__ != "fit":
        sys.exit("[사전 확인 실패] pipeline.fit이 원래 함수가 아님")
    done(f"G2 경로 확인: 지연 열을 붙인 프레임에서 S1 fold2 시드 {G2_CHECK_SEED} G2 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t3)})")
    Y0_SHA[0] = arr_sha(F[17].y.to_numpy(dtype="float32"))
    return F, gen_raw, cfg, cfg_b


# ---------------------------------------------------------------- 학습
def now_meta(tag: str, extra: dict | None = None) -> dict:
    """재사용 판단에 쓰는 설정 값 (세트 파일·시드 파일 공통)."""
    base = {"model": MODEL_NAME[tag], "n_feats": N_B, "feats_sha": FEATS_SHA_B, "lag": LAG_FEATS, "rule_commit": RULE_COMMIT}
    if tag == CBB_TAG:
        base.update({"catboost": C3.PINS["catboost"], "params": dict(C3.CB_PARAMS)})
    else:
        base.update({"lightgbm": "pipeline.LGB_PARAMS", "n_rounds": P.N_ROUNDS})
    return {**base, **(extra or {})}


def make_seed_meta(now: dict, info: dict) -> dict:
    clash = sorted(set(now) & set(info))
    if clash:
        raise AssertionError(f"시드 메타의 학습 정보가 설정 키를 덮어씀: {clash}")
    return {**now, **info}


def lag_rank_lgb(model, feats: list[str]) -> dict:
    g = pd.Series(model.feature_importance("gain"), index=model.feature_name(), dtype="float64")
    if list(g.index) != list(feats):
        raise ValueError("모델의 피처 이름이 입력과 다름")
    rk = g.rank(ascending=False, method="min")
    tot = float(g.sum())
    return {"rank": {c: int(rk[c]) for c in LAG_FEATS}, "share": {c: round(float(g[c]) / tot, 5) if tot > 0 else None for c in LAG_FEATS}, "n": int(len(g))}


def lag_rank_cb(model, feats: list[str]) -> dict:
    t = C3.gain_table(model, feats).set_index("feature")
    return {"rank": {c: int(t.loc[c, "rank"]) for c in LAG_FEATS}, "share": {c: round(float(t.loc[c, "share"]) / 100, 5) for c in LAG_FEATS}, "n": int(len(t))}


def lgb_seed(cfg_b: dict, seed: int, F: dict, gen_raw: pd.DataFrame, start, end, smp) -> tuple:
    """cv3_seedsets.run_fold와 같은 호출(시드 하나) + 모델의 지연 열 gain. 반환 (저장 형식 va, gain 정보, 학습 행 수)."""
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    day = PR[17][["site_id", "ts"]].copy()
    col = f"kwh_{seed}"
    p, models, feats = P.train_predict({**cfg_b, "params": {"seed": seed}}, F, PR, tr_mask, smp, return_models=True)
    if len(models) != 1 or feats_sha(feats) != FEATS_SHA_B:
        raise ValueError("G2b 학습 모델 수나 피처가 다름")
    day[col] = p
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True).merge(day, on=["site_id", "ts"], how="left")
    va[[col]] = va[[col]].fillna(0.0)
    return va[["site_id", "ts", "energy", col]], lag_rank_lgb(models[0], feats), int(tr_mask.sum())


def check_y(F: dict, want_teacher: bool) -> None:
    same = arr_sha(F[17].y.to_numpy(dtype="float32")) == Y0_SHA[0]
    if Y0_SHA[0] is None or same == want_teacher:
        sys.exit("[중단] 학습 프레임 정답 y가 예상과 다름 (" + ("교사 OOF로 바뀌어 있어야 함" if want_teacher else "원래 실적이어야 함") + ")")


def train_seed(tag: str, cfg_b, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, now: dict) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    check_y(F, tag == STB_TAG)
    _, start, end = fold_of(fold)
    tw, p0 = time.time(), power_str()
    print(f"  학습 시작: {MODEL_NAME[tag]} {s} {fold} 시드 {seed} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    if tag == CBB_TAG:
        va, m, feats, timer, n = C3.run_seed(cfg_b, seed, F, gen_raw, start, end, smp)
        bad = C3.resolved_problems(C3.model_params(m), {**C3.CB_RESOLVED, "random_seed": seed})
        if bad or feats_sha(feats) != FEATS_SHA_B:
            sys.exit(f"[중단] CatBoostb 설정·피처가 규칙과 다름: {bad}")
        gi = lag_rank_cb(m, feats)
        del m
    else:
        va, gi, n = lgb_seed(cfg_b, seed, F, gen_raw, start, end, smp)
    t = time.time() - tw
    meta = make_seed_meta(now, {"seed": seed, "t_sec": round(t, 1), "train_rows": n, "lag_importance": gi, "power": f"{p0} → {power_str()}"})
    va.to_parquet(path, index=False)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME[tag], "set": s, "fold": fold, "seed": seed,
                       "train_rows": n, "t_sec": round(t, 1), "lag_rank": "/".join(str(gi["rank"][c]) for c in LAG_FEATS), "n_feats": gi["n"],
                       "power_start": p0, "power_end": power_str()})
    done(f"{MODEL_NAME[tag]} {s} {fold} 시드 {seed} 저장: 학습+예측 {fmt(t)}, 학습 {n:,}행, 지연 열 중요도 순위(lag1~5, {gi['n']}열 중) "
         + "/".join(str(gi["rank"][c]) for c in LAG_FEATS))
    del va
    gc.collect()


def assemble(tag: str, s: str, f: str, paths: dict, now: dict) -> None:
    keys = ["site_id", "ts", "energy"]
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
    if tag == STB_TAG:
        with open(meta_path(Q8.teacher_path(s, f)), encoding="utf-8") as fh:
            tm = json.load(fh)
        if saved.get("teacher_y_sha") != tm.get("y_teacher_sha") or saved.get("teacher_seed") != Q8.teacher_seed(s):
            sys.exit(f"[중단] 학생b 세트 파일의 교사 OOF가 저장본과 다름: {p}")
    return saved


def train_cell(tag: str, cfg_b, F, gen_raw, smp, s: str, f: str, resume: bool, now: dict) -> None:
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
        train_seed(tag, cfg_b, F, gen_raw, smp, s, f, sd, q, now)
    assemble(tag, s, f, paths, now)


def train_student_cell(cfg, cfg_b, F, gen_raw, sites, smp, s: str, f: str, resume: bool) -> None:
    """학생b 한 칸: 저장된 교사 OOF(교사는 다시 학습하지 않음)로 정답을 바꾸고 → 시드 3개 → 세트 파일 → 정답을 되돌린다."""
    if os.path.exists(pred_path(STB_TAG, s, f)) and resume:
        set_meta_ok(STB_TAG, s, f)
        print(f"  학생b {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    if not os.path.exists(Q8.teacher_path(s, f)):
        sys.exit(f"[중단] 저장된 교사 OOF 없음 → 교사를 다시 학습하지 않고 멈춤: {Q8.teacher_path(s, f)}")
    check_y(F, False)
    m, yT, tmeta = Q8.run_teacher(cfg, F, sites, smp, s, f, resume=True)
    now = now_meta(STB_TAG, {"teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": tmeta["seed"]})
    y0 = Q8.set_student_y(F, m, yT)
    try:
        _, start, _ = fold_of(f)
        tr = ((F[17].ts < start) & ~F[17].exclude).to_numpy()
        if not np.array_equal(F[17].y.to_numpy(dtype="float32")[tr], yT[(~F[17].exclude.to_numpy())[m]]):
            sys.exit("[중단] 학생b 학습 행의 y가 교사 OOF와 다름")
        done(f"학생b 정답 교체: {s} {f} 학습 {int(tr.sum()):,}행의 y ← 저장된 교사 OOF ŷ_T (교사 시드 {tmeta['seed']}, 다시 학습하지 않음)")
        train_cell(STB_TAG, cfg_b, F, gen_raw, smp, s, f, resume, now)
    finally:
        F[17]["y"] = y0
    check_y(F, False)


# ---------------------------------------------------------------- 1단계 보고
def seed_metas(tag: str, s: str, f: str) -> list[dict]:
    out = []
    for sd in SETS[s]:
        p = meta_path(seed_path(tag, s, f, sd))
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                out.append({**json.load(fh), "seed": sd})
    return out


def rank_table(metas: list[dict]) -> pd.DataFrame:
    rows = [{"시드": m["seed"], **{c.replace("wb_cloud_", ""): m["lag_importance"]["rank"][c] for c in LAG_FEATS}, "열 수": m["lag_importance"]["n"],
             "5열 비중 %": round(sum(m["lag_importance"]["share"][c] for c in LAG_FEATS) * 100, 2), "학습+예측": fmt(m["t_sec"])} for m in metas]
    return pd.DataFrame(rows)


def screen_numbers(par, mirror, cap, smp, smp_df, log) -> dict:
    out = {"cells": {}}
    for s, f in SCREEN_CELLS:
        set_meta_ok(G2B_TAG, s, f)
        g0, f0, r0, d0 = bundle_w(s, f, G2_TAG, par, mirror, cap, smp, smp_df)
        g1, f1, r1, d1 = bundle_w(s, f, G2B_TAG, par, mirror, cap, smp, smp_df)
        Q5.same_rows(g0, g1)
        check_log({(s, f): r0["W"]}, {(s, f): f"cv3g2:G2:{s}:{f}"}, log, "기준 G2+DG")
        a_ = g0.actual.to_numpy(dtype="float64")
        wt = PENALTY_RATE * g0.ts.map(smp).to_numpy() * k_of(g0.ts)
        dwr = wt * (np.abs(f1 - a_) - np.abs(f0 - a_))
        h = g0.ts.dt.hour.to_numpy()
        bd = {lab: float(dwr[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
        if abs(sum(bd.values()) - (r1["W"] - r0["W"])) >= 1.0:
            sys.exit("[중단] 시간대 합계 ≠ ΔW")
        x = d1 - d0
        ref = float(x[[REF_FROM <= d <= REF_TO for d in x.index]].sum()) if f == "fold3" else None
        out["cells"][(s, f)] = {"W_G2": r0["W"], "W_G2b": r1["W"], "dw": r1["W"] - r0["W"], "bands": bd, "ref": ref, "metas": seed_metas(G2B_TAG, s, f)}
    out["mean"] = float(np.mean([c["dw"] for c in out["cells"].values()]))
    out["pass"] = screen_pass(out["mean"])
    ranks = pd.concat([rank_table(c["metas"]) for c in out["cells"].values()], ignore_index=True)
    out["median_rank"] = {c: float(ranks[c.replace("wb_cloud_", "")].median()) for c in LAG_FEATS}
    return out


def screen_report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> bool:
    pd.set_option("display.width", 240)
    n = screen_numbers(par, mirror, cap, smp, smp_df, log)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    out(f"===== [P12-SCREEN] 1단계 대리 선별 (G2b, {', '.join(f'{s}·{f}' for s, f in SCREEN_CELLS)}) {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    for (s, f), c in n["cells"].items():
        out(f"{s} {f}: G2+DG W {c['W_G2']:,.0f}원 (로그 cv3g2 1원 이내) → G2b+DG W {c['W_G2b']:,.0f}원, ΔW {c['dw']:+,.0f}원 ({c['dw'] / M_:+.3f}M)")
    out(f"두 칸 평균 ΔW {n['mean']:+,.0f}원 ({n['mean'] / M_:+.3f}M) | 문턱 < {SCREEN_THR:,.0f}원 (경계 불통과) → "
        + ("통과" if n["pass"] else "미달 → P12를 닫는다 (2단계 실행 안 함)"))
    out("대리 시험의 가정: 학생·CatBoost도 같은 5열에서 G2와 비슷한 이득을 얻는다.")
    out("\n=== (참고, 선별에 안 씀) ===")
    for lab, _ in BANDS:
        out(f"  시간대 {lab}: " + ", ".join(f"{s} {f} {c['bands'][lab] / M_:+.3f}" for (s, f), c in n["cells"].items()) + " 백만 원")
    for (s, f), c in n["cells"].items():
        if c["ref"] is not None:
            out(f"  {s} {f} 대상일 {REF_FROM}~{REF_TO} ΔW {c['ref'] / M_:+.3f}M")
    for (s, f), c in n["cells"].items():
        out(f"\n--- {s} {f} 시드별 지연 열 gain 순위 (168열 중, 1 = 가장 큼)·학습 시간 ---\n" + rank_table(c["metas"]).to_string(index=False))
    out("\n지연 열 gain 순위 중앙값 (6개 모델): " + ", ".join(f"{c.replace('wb_cloud_', '')} {v:g}" for c, v in n["median_rank"].items()))
    with open(SCREEN_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    if write_log:
        if n["pass"]:
            print("(1단계 통과라 선별 memo를 쓰지 않음, 판정 memo는 --report-only --log)", flush=True)
        elif (log.experiment == MEMO_SCREEN).any():
            sys.exit(f"[중단] experiment_log에 {MEMO_SCREEN} 행이 이미 있음")
        else:
            cells = "; ".join(f"{s} {f} {c['dw'] / M_:+.3f}M" for (s, f), c in n["cells"].items())
            log_experiment([(MEMO_SCREEN, (f"[P12-SCREEN] G2 163열 + B 운량 round 17 지연 5열(wb_cloud_lag1~5, 같은 대상일만, 채우지 않음, 원천 −420·forecast_B) = G2b, "
                                           f"src/cv3_p12.py, 대리 시험(학생·CatBoost가 G2와 비슷한 이득을 얻는다는 가정): 단독+DG ΔW(G2b − G2) {cells}, 두 칸 평균 "
                                           f"{n['mean'] / M_:+.3f}M (문턱 < −0.5M) → 미달, P12를 닫음. 참고 지연 열 gain 순위 중앙값 "
                                           + ", ".join(f"{c[9:]} {v:g}" for c, v in n["median_rank"].items()) + ". "
                                           f"진단 250d636을 본 뒤의 설계. 규칙 CLAUDE.md [P12-SCREEN] 2026-11-07 16:30 고정(커밋 {RULE_COMMIT}). 제출 파일 없음, 운영 모델 변경 없음."),
                             "NA", "NA", "NA", "NA")])
            print(f"experiment_log에 {MEMO_SCREEN} 추가", flush=True)
    print(f"\n기록: {SCREEN_OUT}", flush=True)
    return n["pass"]


# ---------------------------------------------------------------- 2단계 보고
def bundle_w_p12(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) Sb·Cb 묶음 합 → (2) 50:50 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, Sb, Cb)."""
    gs = bundles(st, f, mirror, cap, tag=STB_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CBB_TAG)
    Q5.same_rows(gs, gc_)
    S, C = gs.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(S, C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C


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
            set_meta_ok(STB_TAG, s, f)
            set_meta_ok(CBB_TAG, s, f)
            Q8.set_meta_ok(s, f)
            gp, fp, rp, dp, S8, C8 = Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
            gb, fc, rc, dc, Sb, Cb = bundle_w_p12(s, f, par, mirror, cap, smp, smp_df)
            Q5.same_rows(gp, gb)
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
            fSb, fCb, fS8, fC8 = (dg_apply(v, s_, t, tb) for v in (Sb, Cb, S8, C8))
            wSb, wCb, wS8, wC8 = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fSb, fCb, fS8, fC8))
            SOLO[(s, f)] = {"학생b": wSb, "CatBoostb": wCb, "학생": wS8, "CatBoost": wC8}
            CORR[(s, f)] = {"학생b·CatBoostb": rho_mid(fSb, fCb, a_, gp.ts), "학생·CatBoost(P8)": rho_mid(fS8, fC8, a_, gp.ts),
                            "학생b·학생": rho_mid(fSb, fS8, a_, gp.ts), "CatBoostb·CatBoost": rho_mid(fCb, fC8, a_, gp.ts)}
            SPREAD[(s, f)] = 0.5 * (wSb + wCb) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P8+DG W (원)": f"{rp['W']:,.0f}", "P12+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rp['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rp['W']) / rp['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3p8:P8:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P8+DG")
    out(f"===== [P12] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: 0.5 × 학생b {STB_TAG} + 0.5 × CatBoostb {CBB_TAG}, 그 뒤 DG (168열 = G2 + {LAG_FEATS}) | 기준 P8+DG W = 로그 cv3p8 (1원 이내)")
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
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P12-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P12-SUB]·[SUB-1106] (A는 로컬 기준 P8+DG) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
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
    orows = [{"세트": s, "fold": f, "학생b − 학생 (M)": f"{(SOLO[(s, f)]['학생b'] - SOLO[(s, f)]['학생']) / M_:+.3f}",
              "CatBoostb − CatBoost (M)": f"{(SOLO[(s, f)]['CatBoostb'] - SOLO[(s, f)]['CatBoost']) / M_:+.3f}",
              **{f"한낮 상관 {k}": f"{v:.4f}" for k, v in CORR[(s, f)].items()}, "분산 효과 (M)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    out("\n=== (참고) 단독 + DG의 P8 몫 대비 ΔW, 한낮 오차 상관, 분산 효과 (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    solo_m = {k: float(np.mean([SOLO[c][k + "b"] - SOLO[c][k] for c in SOLO])) / M_ for k in ("학생", "CatBoost")}
    out("단독+DG ΔW 4칸 평균: 학생b − 학생 " + f"{solo_m['학생']:+.3f}M, CatBoostb − CatBoost {solo_m['CatBoost']:+.3f}M")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    out(f"분산 효과 0.5 × (W_Sb + W_Cb) − W_P12 평균 {spread_v:+.3f}M (P8 +2.853M)")
    s1 = screen_numbers(par, mirror, cap, smp, smp_df, log)
    proxy = "; ".join(f"{s} {f}: G2b − G2 {c['dw'] / M_:+.3f}, 학생b − 학생 {(SOLO[(s, f)]['학생b'] - SOLO[(s, f)]['학생']) / M_:+.3f}, "
                      f"CatBoostb − CatBoost {(SOLO[(s, f)]['CatBoostb'] - SOLO[(s, f)]['CatBoost']) / M_:+.3f}" for (s, f), c in s1["cells"].items())
    out(f"\n=== (참고) 1단계 대리 ΔW와 2단계 단독 ΔW의 방향 (백만 원, 단독+DG) ===\n{proxy}")
    imp = []
    for tag in (STB_TAG, CBB_TAG):
        ms = [m for m in seed_metas(tag, "S1", "fold3") if m["seed"] == SETS["S1"][0]]
        if ms:
            imp.append(f"{MODEL_NAME[tag]} " + "/".join(str(ms[0]["lag_importance"]["rank"][c]) for c in LAG_FEATS) + f" ({ms[0]['lag_importance']['n']}열 중)")
    out("지연 열 중요도 순위 lag1~5 (fold3·S1 첫 시드): " + ", ".join(imp))
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간 ===\n" + tm.to_string(index=False))
        tm_txt = "학습+예측 합 " + ", ".join(f"{k} {fmt(v)}" for k, v in tm.groupby("model", sort=False).t_sec.sum().items())
        out(tm_txt)
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p12:P12:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p12 또는 memo:B 운량 지연 P12 판정 행이 이미 있음 → 추가 안 함")
    text0 = ("[P12] 0.5 × 학생b + 0.5 × CatBoostb, 결합 뒤 DG. 168열 = G2 163열 + B 운량 round 17 지연 5열(wb_cloud_lag1~5, 같은 대상일만, 채우지 않음, 원천 −420·forecast_B), "
             "학생b 정답 = 저장된 교사 OOF, CatBoostb = P3 설정, 세트 시드 3개 중앙값")
    log_experiment([(f"cv3p12:P12:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"])
                    for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p12.py: 기준 P8+DG(cv3_p8 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 1단계 [P12-SCREEN] G2b 대리 ΔW " + ", ".join(f"{s} {f} {c['dw'] / M_:+.3f}" for (s, f), c in s1["cells"].items())
            + f", 두 칸 평균 {s1['mean'] / M_:+.3f}M로 통과(문턱 < −0.5M), 2단계는 사용자 사전 승인. "
            f"참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, 단독+DG 4칸 평균 학생b − 학생 {solo_m['학생']:+.3f}M·CatBoostb − CatBoost {solo_m['CatBoost']:+.3f}M, "
            "한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + f", 분산 효과 평균 {spread_v:+.3f}M" + (f", {tm_txt}" if tm_txt else "") + ". "
            f"[P12-SUB]·[SUB-1106](A는 로컬 기준 P8+DG) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}, "
            f"제출 파일은 만들지 않음. 진단 250d636을 본 뒤의 설계. 규칙 CLAUDE.md [P12-SCREEN]·[P12] 2026-11-07 16:30 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p12 행 {len(names)}개와 {MEMO} 추가", flush=True)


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
    F, gen_raw, cfg, cfg_b = precheck(sites, cap, mirror, smp, smp_df, log, par)
    stop = start_watchdog(check=power_ok, note=False)
    for s, f in SCREEN_CELLS:
        train_cell(G2B_TAG, cfg_b, F, gen_raw, smp, s, f, a.resume, now_meta(G2B_TAG))
    done("1단계 학습 (G2b 6회)")
    ok = screen_report(par, mirror, cap, smp, smp_df, log, False)
    done("1단계 선별 보고")
    if not ok:
        stop.set()
        print("\n1단계 미달 → P12를 닫는다. 기록은 --screen-report --log", flush=True)
        return
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if STAGE2_TEXT not in fh.read():
            stop.set()
            sys.exit("[중단] CLAUDE.md [P12]에 2단계 사전 승인 표시가 없음 → 2단계 학습 안 함")
    done("2단계 시작 조건: 1단계 통과, 사용자 사전 승인 표시 있음")
    for s, f in STAGE2_CELLS:
        train_student_cell(cfg, cfg_b, F, gen_raw, sites, smp, s, f, a.resume)
        check_y(F, False)
        train_cell(CBB_TAG, cfg_b, F, gen_raw, smp, s, f, a.resume, now_meta(CBB_TAG))
    stop.set()
    del F
    gc.collect()
    done("2단계 학습 (학생b 12회, CatBoostb 12회)")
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
    print(f"\n===== cv3_p12 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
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
