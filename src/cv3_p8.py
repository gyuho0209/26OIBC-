"""[P8] 실측 기상 교사 → 예보 학생 증류, 학생 + CatBoost(P3 저장 예측) 50:50 결합, 그 뒤 DG. 1단계 선별(fold3·S1)과 2단계 판정 v2.
규칙: CLAUDE.md [P8-SCREEN]·[P8]·[P8-SUB]·[P8-LB] (2026-11-06 19:40 실행 전 고정, 커밋 b15ac94). 설계·계산 순서: 그 커밋의 docs/PLAN_p8_20261106.md.
2단계(설계 4-2)는 1단계 통과와 CLAUDE.md [P8]의 사용자 승인 표시(STAGE2_TEXT)가 있을 때만 학습한다. 2단계 코드는 승인 뒤에 더했고 계산 순서는 설계 그대로다.

    python src/cv3_p8.py --screen --no-other-training             # 사전 확인 → 교사 OOF 4회 → 학생 3회 → 선별 보고 (experiment_log 기록 없음)
    python src/cv3_p8.py --screen --no-other-training --resume    # 저장된 교사 OOF·학생 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p8.py --screen-report                          # 저장본으로 선별 보고만
    python src/cv3_p8.py --train2 --no-other-training             # 2단계: 사전 확인 → 나머지 세 칸(교사 12회·학생 9회) → 판정 v2 보고 (기록 없음)
    python src/cv3_p8.py --train2 --no-other-training --resume    # 2단계 이어서
    python src/cv3_p8.py --report-only                            # 저장본으로 판정 v2 보고만
    python src/cv3_p8.py --report-only --log                      # 판정 v2 보고 + experiment_log 기록 (cv3p8:P8:<세트>:<fold>, memo:증류 P8 판정)
    python src/cv3_p8.py --check-only                             # 규칙 문구·고정값·버전만 확인 (학습 없음)

교사 T: G2 163열 + 학습 구간 실측 13열(OBS, 대상 시각 값), LightGBM·가중치·cs 목표·mode both는 G2와 같다. 그 fold 학습 구간(ts < 시작)만 쓰고
  대상일 순서 연속 블록 4개(학습 행 수 4등분, 날짜 단위)로 OOF ŷ_T(이용률, 0~1.2)를 만든다. 시드 = 세트의 첫 시드.
  실측 원천 시각: 대상 시각의 실측 → 대상일 24:00(+1440분)으로 등록, 원천 종류 observed_weather(금지 종류). 교사 cfg에만 pipeline의
  예외 플래그 teacher_obs를 두며, 그 열을 뺀 163열은 평소대로 누출 검사를 받는다. 실측 파일은 pyarrow 행 필터(ts < 시작)로 읽어
  검증·평가 구간 행을 읽지 않는다. 평가 구간에는 실측 파일이 없다.
학생 S: G2 cfg 그대로(163열, 피처 해시 = cv3_p3.FEATS_SHA), 학습 행의 y만 ŷ_T로 바꾼다(그 뒤 cs 변환 그대로). 학생 프레임에는 실측 열이 없다.
교사 정의·실측 열·블록·비율·시드·문턱을 바꾸는 명령줄 인자는 없다. 제출 파일은 만들지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/p8_teacher_oof_<세트>_<fold>.parquet·.json, cv3_seedpred_E4csF1G2ds_<세트>_<fold>_seed<시드>.parquet·.json과 세트 파일,
  outputs/p8_fold_times.csv, p8_screen.txt, p8_report.txt, p8_status.txt, p8_run.log, p8_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, hashlib, json, os, subprocess, sys, time, traceback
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
from cv3_p6 import sub_threshold, sub_gate, remaining_submissions
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
import gfs_features as GF
from gfs_features import G2_REGIONS, G2_FEATS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
TZ = "Asia/Seoul"
G2_TAG = "E4csF1G2"                   # cv3g2 저장 예측 (G2, cs 목표)
CB_TAG = C3.TAG                       # cv3p3 CatBoost 저장 예측 = "E4csF1G2cb" (새 학습 없음)
TAG = "E4csF1G2ds"                    # 학생 저장 예측 (distilled student)
RULE_KEY = "[P8-SCREEN] 실측 기상 교사 → 예보 학생 증류 1단계 선별 (2026-11-06 19:40 실행 전 고정"
RULE_KEY2 = "[P8] 증류 결합 판정 (2026-11-06 19:40 실행 전 고정"
RULE_COMMIT = "b15ac94"
OBS_A = ["wa_cloud", "wa_temp", "wa_humidity", "wa_rain", "wa_wind_speed"]                        # = pipeline.WA_BASE
OBS_B = ["wb_cloud", "wb_temp", "wb_rel_hum", "wb_uv_idx", "wb_vis", "wb_wind_speed", "wb_dew_point",  # = WB_BASE ∩ 실측
         "wb_precip_1h"]                                                                          # 예보 wb_total_liq의 실측 짝
OBS = [P.OBS_PREFIX + c for c in OBS_A + OBS_B]
OBS_FILES = {"A": ("observed_wa", "wa_station", OBS_A), "B": ("observed_wb", "wb_station", OBS_B)}
OBS_TEXT = "실측 13열: " + ", ".join(OBS)
SCREEN_TEXT = "ΔW = P8+DG − P3+DG ≤ −0.6M일 때만 2단계([P8])로 간다"
SCREEN_THR = -600_000.0               # 원. 이하(≤)면 통과 (사용자 지시 "−0.6M 이하")
SCREEN_SET, SCREEN_FOLD = "S1", "fold3"
STAGE2_TEXT = "(→ 2026-11-06 사용자 승인으로 2단계 실행"                 # CLAUDE.md [P8]의 승인 표시 (없으면 2단계 학습 안 함)
STAGE2_CELLS = [("S2", "fold3"), ("S1", "fold2"), ("S2", "fold2")]       # 설계 4-2: 나머지 세 칸 (fold3·S1은 1단계 저장본)
MEMO = "memo:증류 P8 판정"
N_BLOCKS, BLOCK_TOL = 4, 0.10
OBS_SRC = 1440                        # 대상일 24:00 (대상 시각 실측의 보수적 원천 시각)
YT_MAX = 1.2
# 물리 범위 (밖이면 NaN, 설계 2-3). 풍속 A m/s, B km/h
RANGE = {"wa_cloud": (0, 100), "wa_temp": (-50, 50), "wa_humidity": (0, 100), "wa_rain": (0, 200), "wa_wind_speed": (0, 60),
         "wb_cloud": (0, 100), "wb_temp": (-50, 50), "wb_rel_hum": (0, 100), "wb_uv_idx": (0, 20), "wb_vis": (0, 100),
         "wb_wind_speed": (0, 216), "wb_dew_point": (-60, 50), "wb_precip_1h": (0, 200)}
B_BAD = (pd.Timestamp("2021-11-01 01:00", tz=TZ), pd.Timestamp("2021-12-01 00:00", tz=TZ))   # B 실측 전체 NaN (양끝 포함)
P3_MEAN_M = 129.914
G2_CHECK_SEED = 2024

TIMES = f"{OUTD}/p8_fold_times.csv"
SCREEN_OUT = f"{OUTD}/p8_screen.txt"
REPORT_OUT = f"{OUTD}/p8_report.txt"
STATUS = f"{OUTD}/p8_status.txt"
AV_REPORT = f"{OUTD}/p8_availability_report.csv"
RUNLOG = f"{OUTD}/p8_run.log"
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
        print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 저장본은 남음, --resume으로 이어서 가능", flush=True)
    return ok


def fold_of(name: str) -> tuple:
    return next(x for x in FOLDS if x[0] == name)


def teacher_path(s: str, fold: str) -> str:
    return f"{P.PROC}/p8_teacher_oof_{s}_{fold}.parquet"


def seed_path(s: str, fold: str, seed: int) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}_seed{seed}.parquet"


def teacher_seed(s: str) -> int:
    """교사 시드 = 세트의 첫 시드 (S1 2024, S2 11)."""
    return SETS[s][0]


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------- 수식 (선별에 쓰는 값은 이 함수들로만 계산한다)
def screen_pass(dw: float) -> bool:
    """[P8-SCREEN] ΔW(원) ≤ −600,000원이면 통과."""
    return bool(dw <= SCREEN_THR)


def clean_obs(o: pd.DataFrame, key: str, cols: list[str], which: str) -> tuple[pd.DataFrame, dict]:
    """실측 정리 (설계 2-3): (관측소, ts) 중복은 평균 → 물리 범위 밖은 NaN → B는 B_BAD 구간 전체 NaN. 열 이름은 obs_ + 원래 이름."""
    st = {"dup_keys": int(o.duplicated([key, "ts"]).sum())}
    o = o.groupby([key, "ts"], as_index=False, sort=True)[cols].mean()
    for c in cols:
        lo, hi = RANGE[c]
        v = o[c].to_numpy(dtype="float64")
        bad = ~np.isnan(v) & ((v < lo) | (v > hi))
        st[f"range_{c}"] = int(bad.sum())
        o[c] = np.where(bad, np.nan, v)
    if which == "B":
        w = ((o.ts >= B_BAD[0]) & (o.ts <= B_BAD[1])).to_numpy()
        st["b_window_rows"] = int(w.sum())
        for c in cols:
            o[c] = np.where(w, np.nan, o[c].to_numpy(dtype="float64"))
    return o.rename(columns={c: P.OBS_PREFIX + c for c in cols}), st


def load_obs(before: pd.Timestamp) -> tuple[dict, dict]:
    """학습 구간 실측만 읽는다: pyarrow 행 필터 ts < before (그 뒤 행은 파일에서 읽지 않음). 반환 ({"A","B": 정리한 표}, 집계)."""
    out, stats = {}, {}
    for which, (name, key, cols) in OBS_FILES.items():
        o = pd.read_parquet(f"{P.RAW}/train/{name}.parquet", columns=[key, "ts"] + cols, filters=[("ts", "<", before)])
        o["ts"] = o.ts.dt.as_unit("us")
        if len(o) == 0 or (o.ts >= before).any():
            raise AssertionError(f"[교사] 실측 {name} 행 필터 이상 (행 {len(o)}, before {before})")
        out[which], st = clean_obs(o, key, cols, which)
        st.update(rows=len(out[which]), ts_max=str(out[which].ts.max()))
        stats[which] = st
    return out, stats


def attach_obs(T17: pd.DataFrame, obs: dict, sites: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    """교사 round 17 프레임에 실측 13열(대상 시각 값)을 붙인다. 프레임과 실측 표 모두 before 이전 행만이어야 한다. 행 수·순서는 그대로."""
    if len(T17) and (T17.ts >= before).any():
        raise AssertionError("[교사] 교사 프레임에 fold 시작 이후 행이 있음")
    if any(c in T17.columns for c in OBS):
        raise AssertionError("[교사] 프레임에 이미 실측 열이 있음")
    st = sites.set_index("site_id")[["wa_station", "wb_station"]]
    keys = T17[["site_id", "ts"]].join(st, on="site_id")
    new = {}
    for which, (_, key, cols) in OBS_FILES.items():
        o = obs[which]
        if len(o) and (o.ts >= before).any():
            raise AssertionError("[교사] 실측 표에 fold 시작 이후 행이 있음")
        m = keys[[key, "ts"]].merge(o, on=[key, "ts"], how="left", validate="many_to_one")
        if len(m) != len(T17):
            raise AssertionError("[교사] 실측을 붙인 뒤 행 수가 달라짐")
        for c in cols:
            new[P.OBS_PREFIX + c] = m[P.OBS_PREFIX + c].to_numpy(dtype="float32")
    return pd.concat([T17, pd.DataFrame(new, index=T17.index)[OBS]], axis=1)


def target_days(ts: pd.Series) -> np.ndarray:
    """대상일 = ts − 1시간의 날짜 (datetime64[D])."""
    return (ts.dt.tz_localize(None) - pd.Timedelta(hours=1)).to_numpy().astype("datetime64[D]")


def block_bounds(days: np.ndarray, tr: np.ndarray, n: int = N_BLOCKS) -> np.ndarray:
    """블록 2..n의 첫날. 학습 행(tr) 수의 날짜별 앞쪽 누적 합 ÷ 전체가 k/n 이상이 되는 첫 날짜 (k = 1..n−1). 하루는 쪼개지 않는다."""
    u, cnt = np.unique(days[tr], return_counts=True)
    before = np.concatenate([[0], np.cumsum(cnt)[:-1]]) / cnt.sum()
    out = []
    for k in range(1, n):
        ok = before >= k / n
        if not ok.any():
            raise AssertionError(f"[블록] 경계 {k}/{n}을 찾지 못함")
        out.append(u[int(np.argmax(ok))])
    b = np.array(out, dtype="datetime64[D]")
    if len(np.unique(b)) != n - 1 or not (np.diff(b.astype(np.int64)) > 0).all():
        raise AssertionError(f"[블록] 경계가 겹침: {b}")
    return b


def block_of(days: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """행의 블록 번호 0..n−1 (경계 날짜는 다음 블록의 첫날)."""
    return np.searchsorted(bounds, days, side="right")


def block_check(block: np.ndarray, days: np.ndarray, tr: np.ndarray, n: int = N_BLOCKS) -> list[int]:
    """블록 n개가 모두 학습 행을 갖고, 날짜가 연속(블록 k의 마지막 날 < 블록 k+1의 첫날)이며, 학습 행 수가 평균 ±10% 이내. 반환 블록별 학습 행 수."""
    cnt = [int((tr & (block == b)).sum()) for b in range(n)]
    if set(np.unique(block)) - set(range(n)) or min(cnt) == 0:
        raise AssertionError(f"[블록] 블록 번호·행 수 이상: {cnt}")
    for b in range(n - 1):
        if days[block == b].max() >= days[block == b + 1].min():
            raise AssertionError(f"[블록] 블록 {b}와 {b + 1}의 날짜가 겹침")
    mean = sum(cnt) / n
    if max(abs(c - mean) for c in cnt) > BLOCK_TOL * mean:
        raise AssertionError(f"[블록] 학습 행 수가 평균 ±{BLOCK_TOL:.0%} 밖: {cnt}")
    return cnt


def teacher_cfg(cfg: dict, before: pd.Timestamp) -> dict:
    """G2 cfg → 교사 cfg: 실측 13열을 뒤에 붙이고(원천 시각 +1440분, 종류 observed_weather) 교사 전용 예외 플래그를 둔다."""
    if cfg.get("teacher_obs") is not None:
        raise ValueError("이미 교사 cfg")
    return {**cfg, "extra": list(cfg.get("extra", [])) + OBS,
            "extra_src": {**cfg.get("extra_src", {}), **{c: OBS_SRC for c in OBS}},
            "extra_kind": {**cfg.get("extra_kind", {}), **{c: P.OBS_KIND for c in OBS}},
            "teacher_obs": {"cols": list(OBS), "before": before}}


def student_cfg(cfg: dict) -> dict:
    """학생 = G2 cfg 그대로. 교사 키나 실측 열이 있거나 피처 해시가 G2와 다르면 멈춘다 (selftest (a)·(b))."""
    if "teacher_obs" in cfg:
        raise ValueError("학생 cfg에 교사 예외 플래그가 있음")
    f = P.feats_for(cfg)
    bad = [c for c in f if c.startswith(P.OBS_PREFIX)] + [c for c in cfg.get("extra_kind", {}) if str(c).startswith(P.OBS_PREFIX)]
    if bad:
        raise ValueError(f"학생 cfg에 실측 열이 있음: {bad}")
    if len(f) != N_G2 or feats_sha(f) != FEATS_SHA:
        raise ValueError(f"학생 피처가 G2와 다름: {len(f)}개")
    return cfg


def frames_clean(F: dict) -> None:
    """학생·추론 프레임에 실측 열이 없어야 한다."""
    bad = sorted({c for r in P.ROUNDS for c in F[r].columns if str(c).startswith(P.OBS_PREFIX)})
    if bad:
        raise AssertionError(f"학생 프레임에 실측 열이 있음: {bad}")


def teacher_oof(cfg_T: dict, T: dict, block: np.ndarray, tr: np.ndarray, smp: pd.Series, seed: int, power=on_ac_power) -> tuple[np.ndarray, list]:
    """블록 b마다 블록 밖 학습 행(tr & block ≠ b)으로 교사를 학습해 블록 b의 모든 행을 예측한다 (selftest (c)).
    반환 (T[17] 행 순서의 kWh 예측, 블록별 정보). 모든 행이 정확히 한 번 예측돼야 한다. power는 selftest에서만 바꾼다."""
    n = len(T[17])
    kwh, cnt, info = np.full(n, np.nan), np.zeros(n, dtype=np.int64), []
    for b in range(N_BLOCKS):
        inb = block == b
        mask = tr & ~inb
        if (mask & inb).any() or not inb.any():
            raise AssertionError(f"[교사] 블록 {b} 학습·예측 행이 겹치거나 비어 있음")
        if power() is not True:
            sys.exit(f"[중단] 전원 상태: {power_str()} → 교사 학습 시작 안 함")
        PR = {r: T[r][inb].reset_index(drop=True) for r in P.ROUNDS}
        t0 = time.time()
        p, models, feats = P.train_predict({**cfg_T, "params": {"seed": seed}}, T, PR, mask, smp, return_models=True)
        t = time.time() - t0
        kwh[inb] = p
        cnt[inb] += 1
        gain = pd.Series(models[0].feature_importance("gain"), index=models[0].feature_name(), dtype="float64")
        tot = float(gain.sum())
        info.append({"block": b, "rows": int(inb.sum()), "train_rows": int(mask.sum()), "t_sec": round(t, 1),
                     "obs_gain_share": round(float(gain.reindex(OBS).fillna(0).sum()) / tot, 4) if tot > 0 else None,
                     "obs_gain": {c: round(float(gain.get(c, 0.0)) / tot, 4) if tot > 0 else None for c in OBS}})
        print(f"  교사 블록 {b + 1}/{N_BLOCKS}: 학습 {int(mask.sum()):,}행 → 예측 {int(inb.sum()):,}행, {fmt(t)}, 실측 열 gain 비중 {info[-1]['obs_gain_share']}", flush=True)
        del PR, models
        gc.collect()
    if not (cnt == 1).all() or np.isnan(kwh).any():
        raise AssertionError("[교사] OOF가 모든 행을 정확히 한 번 예측하지 않음")
    return kwh, info


def oof_util(kwh: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """교사 kWh 예측 → 이용률 ŷ_T, 0~1.2로 자름 (교사 예측은 이미 clip(r̂ × d, 0, 1.2) × 설비용량이라 나눗셈 반올림만 막는다)."""
    return np.clip(np.asarray(kwh, dtype="float64") / np.asarray(cap, dtype="float64"), 0.0, YT_MAX).astype("float32")


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for k in (RULE_KEY, RULE_KEY2, OBS_TEXT, SCREEN_TEXT):
        if k not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {k}")
    if OBS_A != P.WA_BASE or OBS_B[:-1] != [c for c in P.WB_BASE if c not in ("wb_precip_prob", "wb_total_liq")]:
        sys.exit("[사전 확인 실패] 실측 열이 예보 기본 열과 맞지 않음")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(C3.g2_cfg_plan())
    if len(f) != N_G2 or feats_sha(f) != FEATS_SHA or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777] or C3.BLEND_WEIGHT != 0.5:
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 비율 {C3.BLEND_WEIGHT}, 시드 {SETS}")
    done(f"규칙 확인: 학생 피처 {len(f)}개(G2 해시), 교사 피처 {len(f) + len(OBS)}개, 비율 50:50, 시드 S1 {SETS['S1']}·S2 {SETS['S2']}, "
         f"교사 시드 S1 {teacher_seed('S1')}·S2 {teacher_seed('S2')}, 블록 {N_BLOCKS}개, 문턱 ΔW ≤ {SCREEN_THR / M_:+.1f}M, 실측 13열이 규칙 문구와 같음")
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
    mean = Q5.p3_mean_w(log)
    if round(mean, 3) != P3_MEAN_M:
        sys.exit(f"[사전 확인 실패] P3+DG 4칸 평균 {mean:.3f}M ≠ {P3_MEAN_M}M")
    done(f"기준 P3+DG W = 로그 cv3p3 4개 (1원 이내), 4칸 평균 {mean:.3f}M")


def obs_check(T: dict, stats: dict, start: pd.Timestamp, cfg_T: dict, cfg: dict) -> None:
    """실측 열·정리·시각 확인과 교사 누출 검사 (플래그 있으면 통과, 플래그만 빼면 실패)."""
    for which, st in stats.items():
        if pd.Timestamp(st["ts_max"]) >= start:
            sys.exit(f"[사전 확인 실패] 실측 {which}의 최대 ts가 fold 시작 이후: {st['ts_max']}")
    if list(T[17].columns[-len(OBS):]) != OBS or T[17].ts.max() >= start or T[10].ts.max() >= start:
        sys.exit("[사전 확인 실패] 교사 프레임 실측 열 순서나 최대 ts가 설계와 다름")
    for c in OBS:
        v = T[17][c].to_numpy(dtype="float64")
        lo, hi = RANGE[c[len(P.OBS_PREFIX):]]
        if (~np.isnan(v) & ((v < lo) | (v > hi))).any():
            sys.exit(f"[사전 확인 실패] 정리 뒤 범위 밖 값: {c}")
    w = ((T[17].ts >= B_BAD[0]) & (T[17].ts <= B_BAD[1])).to_numpy()
    if w.any() and T[17].loc[w, [P.OBS_PREFIX + c for c in OBS_B]].notna().any().any():
        sys.exit("[사전 확인 실패] 2021-11 B 실측이 NaN이 아님")
    nan = {c: round(float(T[17][c].isna().mean() * 100), 2) for c in OBS}
    fT = P.feats_for(cfg_T)
    if fT[:N_G2] != P.feats_for(cfg) or fT[N_G2:] != OBS:
        sys.exit("[사전 확인 실패] 교사 피처 = G2 163열 + 실측 13열이 아님")
    P.check_no_leak(fT, cfg_T, T, None, where="P8 사전 확인 (교사, 예외 플래그)")
    try:
        P.check_no_leak(fT, {k: v for k, v in cfg_T.items() if k != "teacher_obs"}, T, None, where="P8 사전 확인 (교사, 플래그 없음)")
    except AssertionError:
        pass
    else:
        sys.exit("[사전 확인 실패] 플래그 없는 교사 cfg가 누출 검사를 통과함")
    done(f"실측 확인: 13열, 최대 ts A {stats['A']['ts_max']}·B {stats['B']['ts_max']} (< {start}), 중복 키 A {stats['A']['dup_keys']}·B {stats['B']['dup_keys']} → 평균, "
         f"범위 밖 → NaN " + ", ".join(f"{k[6:]} {v}" for s in stats.values() for k, v in s.items() if k.startswith("range_") and v)
         + f", 2021-11 B {stats['B']['b_window_rows']:,}행 NaN | 교사 프레임 실측 결측% " + ", ".join(f"{c[4:]} {v}" for c, v in nan.items()))
    done(f"교사 누출 검사: 플래그 있으면 통과(실측 13열 제외, 163열은 평소대로), 플래그만 빼면 실패")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임 F, 실측 gen_raw, G2 cfg)를 돌려준다."""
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
    try:
        student_cfg(cfg)
    except ValueError as e:
        sys.exit(f"[사전 확인 실패] 학생 cfg: {e}")
    frames_clean(F)
    frames_clean(PR)
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임), 학생 피처 해시 = G2, 학생·평가 프레임에 실측 열 없음 {fmt(time.time() - t1)}")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="P8 사전 확인 (학생)")
    done(f"누출 검사 통과 (학생 = G2 설정): 입력 {len(P.feats_for(cfg))}개, 외부 열 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")
    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (학생 = G2 설정)")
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


def g2_path_check(cfg, F, gen_raw, smp) -> None:
    """G2(cs 목표) 경로가 pipeline 수정 뒤에도 cv3g2와 같은지: S1·fold2·시드 2024를 다시 학습해 저장본 kwh_2024와 비교한다."""
    t0 = time.time()
    _, start, end = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, start, end, smp)
    d = Q5.compare_g2(va, load_saved(G2_TAG, "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t0)})")


def teacher_frames(F: dict, sites: pd.DataFrame, start: pd.Timestamp) -> tuple[dict, np.ndarray, dict]:
    """교사 프레임 = F에서 ts < start 행만 자른 사본 + round 17에 실측 13열. 반환 (교사 프레임, F 행 중 교사 행 표시, 실측 집계)."""
    m = (F[17].ts < start).to_numpy()
    T = {r: F[r][m].reset_index(drop=True) for r in P.ROUNDS}
    if not (T[17].site_id.equals(T[10].site_id) and T[17].ts.equals(T[10].ts)):
        raise AssertionError("[교사] round 17·10 프레임 행이 다름")
    obs, stats = load_obs(start)
    T[17] = attach_obs(T[17], obs, sites, start)
    T["src"], T["nbr"] = F["src"], F.get("nbr", False)
    return T, m, stats


# ---------------------------------------------------------------- 학습
def log_time(row: dict) -> None:
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": "", "set": "", "fold": "", "seed": "", "block": "",
                       "train_rows": "", "pred_rows": "", "t_sec": "", "power_start": "", "power_end": "", **row})


def run_teacher(cfg, F, sites, smp, s: str, fold: str, resume: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """교사 OOF (세트·fold 하나): 저장본이 있으면 resume일 때만 읽는다. 반환 (F 행 중 교사 행 표시, 교사 행 순서의 ŷ_T, 메타)."""
    _, start, _ = fold_of(fold)
    path = teacher_path(s, fold)
    T, m, stats = teacher_frames(F, sites, start)
    cfg_T = teacher_cfg(cfg, start)
    days = target_days(T[17].ts)
    tr = (~T[17].exclude).to_numpy()
    bounds = block_bounds(days, tr)
    block = block_of(days, bounds)
    cnt = block_check(block, days, tr)
    done(f"블록 확인 ({s} {fold}): 경계 {[str(b) for b in bounds]}, 학습 행 {cnt} (평균 ±{BLOCK_TOL:.0%} 이내, 날짜 연속)")
    obs_check(T, stats, start, cfg_T, cfg)
    seed = teacher_seed(s)
    meta_want = {"rule_commit": RULE_COMMIT, "set": s, "fold": fold, "seed": seed, "obs": OBS, "bounds": [str(b) for b in bounds],
                 "n_rows": int(len(T[17])), "feats_sha_student": FEATS_SHA}
    if os.path.exists(path):
        if not resume:
            sys.exit(f"[중단] 이미 있는 교사 OOF (덮어쓰지 않음, 이어서 하려면 --resume): {path}")
        with open(meta_path(path), encoding="utf-8") as fh:
            meta = json.load(fh)
        x = pd.read_parquet(path)
        x["ts"] = x.ts.dt.as_unit("us")
        if {k: meta.get(k) for k in meta_want} != meta_want or not (x.site_id.equals(T[17].site_id) and x.ts.equals(T[17].ts)):
            sys.exit(f"[중단] 교사 OOF 저장본의 설정·행이 현재와 다름: {path}")
        yT = x.y_teacher.to_numpy(dtype="float32")
        if arr_sha(yT) != meta["y_teacher_sha"]:
            sys.exit(f"[중단] 교사 OOF 값 해시가 메타와 다름: {path}")
        print(f"  교사 OOF {s} {fold}: 저장본 사용 (설정 같음)", flush=True)
        del T
        gc.collect()
        return m, yT, meta
    p0 = power_str()
    print(f"  교사 학습 시작: {s} {fold} 시드 {seed} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    tw = time.time()
    kwh, info = teacher_oof(cfg_T, T, block, tr, smp, seed)
    yT = oof_util(kwh, T[17].cap.to_numpy())
    out = T[17][["site_id", "ts", "exclude"]].copy()
    out["block"] = block.astype("int8")
    out["y"] = T[17].y.to_numpy(dtype="float32")
    out["y_teacher"] = yT
    out["kwh_teacher"] = kwh
    out.to_parquet(path, index=False)
    t = time.time() - tw
    meta = {**meta_want, "y_teacher_sha": arr_sha(yT), "train_rows_per_block": cnt, "blocks": info, "obs_stats": stats, "t_sec": round(t, 1),
            "feats_teacher": len(P.feats_for(cfg_T))}
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1, default=str)
    for i in info:
        log_time({"model": "교사", "set": s, "fold": fold, "seed": seed, "block": i["block"] + 1, "train_rows": i["train_rows"], "pred_rows": i["rows"],
                  "t_sec": i["t_sec"], "power_start": p0, "power_end": power_str()})
    done(f"교사 OOF {s} {fold} 저장: 학습 {N_BLOCKS}회 {fmt(t)}, 행 {len(yT):,}, 실측 열 gain 비중 " + "/".join(str(i["obs_gain_share"]) for i in info))
    del T, out
    gc.collect()
    return m, yT, meta


def set_student_y(F: dict, m: np.ndarray, yT: np.ndarray) -> np.ndarray:
    """F[17].y의 교사 행(ts < 시작) 중 학습 행(exclude 아님)을 ŷ_T로 바꾼다. 반환 원래 y (되돌리기용). 학생 학습 행 = run_fold의 tr_mask와 같다."""
    y0 = F[17].y.to_numpy(dtype="float32").copy()
    idx = np.flatnonzero(m)
    tr = ~F[17].exclude.to_numpy()[idx]
    y1 = y0.copy()
    y1[idx[tr]] = yT[tr]
    F[17]["y"] = y1
    return y0


def meta_student(cfg: dict, tmeta: dict) -> dict:
    f = P.feats_for(cfg)
    return {"model": "학생 (G2 cfg, cv3_seedsets.run_fold, 정답 = 교사 OOF)", "target": "cs", "n_feats": len(f), "feats_sha": feats_sha(f),
            "teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": tmeta["seed"], "rule_commit": RULE_COMMIT}


def train_student_seed(cfg, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, now: dict) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    student_cfg(cfg)
    frames_clean(F)
    _, start, end = fold_of(fold)
    tw, p0 = time.time(), power_str()
    n = int(((F[17].ts < start) & ~F[17].exclude).sum())
    print(f"  학습 시작: 학생 {s} {fold} 시드 {seed} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    va = run_fold(cfg, [seed], F, gen_raw, start, end, smp)
    va = va[["site_id", "ts", "energy", f"kwh_{seed}"]]
    va.to_parquet(path, index=False)
    t = time.time() - tw
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump({**now, "seed": seed, "t_sec": round(t, 1)}, fh, ensure_ascii=False, indent=1)
    log_time({"model": "학생", "set": s, "fold": fold, "seed": seed, "train_rows": n, "t_sec": round(t, 1), "power_start": p0, "power_end": power_str()})
    done(f"학생 {s} {fold} 시드 {seed} 저장: 학습+예측 {fmt(t)}, 학습 {n:,}행")
    del va
    gc.collect()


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
        json.dump({**now, "seeds": SETS[s]}, fh, ensure_ascii=False, indent=1)
    done(f"학생 {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(s: str, f: str) -> dict:
    """세트 파일의 설정 .json이 현재 규칙·피처·교사 OOF와 같아야 한다 (보고·재사용 전에)."""
    p = pred_path(TAG, s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    with open(meta_path(teacher_path(s, f)), encoding="utf-8") as fh:
        tm = json.load(fh)
    if (saved.get("n_feats") != N_G2 or saved.get("feats_sha") != FEATS_SHA or saved.get("seeds") != SETS[s] or saved.get("rule_commit") != RULE_COMMIT
            or saved.get("teacher_y_sha") != tm.get("y_teacher_sha") or saved.get("teacher_seed") != teacher_seed(s)):
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")
    return tm


def train_cell(cfg, F, gen_raw, sites, smp, s: str, f: str, resume: bool) -> None:
    """세트·fold 한 칸: 교사 OOF 4회 → 학생 3회 → 세트 파일."""
    if os.path.exists(pred_path(TAG, s, f)):
        if not resume:
            sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(TAG, s, f)}")
        set_meta_ok(s, f)
        print(f"  학생 {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    m, yT, tmeta = run_teacher(cfg, F, sites, smp, s, f, resume)
    now = meta_student(cfg, tmeta)
    y0 = set_student_y(F, m, yT)
    try:
        _, start, _ = fold_of(f)
        tr = ((F[17].ts < start) & ~F[17].exclude).to_numpy()
        if not np.array_equal(F[17].y.to_numpy(dtype="float32")[tr], yT[(~F[17].exclude.to_numpy())[m]]):
            sys.exit("[중단] 학생 학습 행의 y가 교사 OOF와 다름")
        done(f"학생 정답 교체: 학습 {int(tr.sum()):,}행의 y ← ŷ_T (교사 시드 {tmeta['seed']}), 피처·학습 행·설정은 G2 그대로")
        paths = {}
        for sd in SETS[s]:
            q = seed_path(s, f, sd)
            paths[sd] = q
            if os.path.exists(q):
                if not resume:
                    sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
                print(f"  학생 {s} {f} 시드 {sd}: 저장본 사용", flush=True)
                continue
            train_student_seed(cfg, F, gen_raw, smp, s, f, sd, q, now)
        assemble(s, f, paths, now)
    finally:
        F[17]["y"] = y0                              # 원래 정답으로 되돌린다


# ---------------------------------------------------------------- 1단계 보고
def bundle_w_p8(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) S·C 묶음 합 → (2) 50:50 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, S 묶음 합, C 묶음 합)."""
    gs = bundles(st, f, mirror, cap, tag=TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CB_TAG)
    Q5.same_rows(gs, gc_)
    S, C = gs.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(S, C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C


def teacher_w(s: str, f: str, gen_raw: pd.DataFrame, mirror, smp_df) -> tuple[dict, list]:
    """교사 OOF 자체의 학습 구간 W: OOF kWh(밤 0) → mirror 묶음 합 → settle (train SMP). 전체와 블록별."""
    x = pd.read_parquet(teacher_path(s, f), columns=["site_id", "ts", "block", "kwh_teacher"])
    x["ts"] = x.ts.dt.as_unit("us")
    _, start, _ = fold_of(f)
    va = gen_raw[gen_raw.ts < start].reset_index(drop=True)
    va = va.merge(x.rename(columns={"kwh_teacher": "kwh"}), on=["site_id", "ts"], how="left", validate="one_to_one")
    va["kwh"] = va.kwh.fillna(0.0)
    with open(meta_path(teacher_path(s, f)), encoding="utf-8") as fh:
        bounds = np.array(json.load(fh)["bounds"], dtype="datetime64[D]")
    g = aggregate(va, mirror)
    g["block"] = block_of(target_days(g.ts), bounds)
    tot = settle(g[["group", "ts", "actual", "forecast"]], smp_df)
    rows = []
    for b in range(N_BLOCKS):
        gb = g[g.block == b]
        r = settle(gb[["group", "ts", "actual", "forecast"]].reset_index(drop=True), smp_df)
        nd = int(pd.Series(target_days(gb.ts)).nunique())
        rows.append({"블록": b + 1, "대상일": f"{target_days(gb.ts).min()}~{target_days(gb.ts).max()}", "일수": nd,
                     "W (백만 원)": round(r["W"] / M_, 3), "하루 평균 W (백만 원)": round(r["W"] / M_ / nd, 4)})
    return tot, rows


def diff_stats(s: str, f: str) -> tuple[pd.DataFrame, list]:
    """ŷ_T − y (설비용량 대비 %, 학생 학습 행 = exclude 아님). 전체·한낮(ts 11~15) 분위수와 블록별 절댓값 평균."""
    x = pd.read_parquet(teacher_path(s, f), columns=["ts", "block", "exclude", "y", "y_teacher"])
    x = x[~x.exclude.to_numpy()]
    d = (x.y_teacher.to_numpy(dtype="float64") - x.y.to_numpy(dtype="float64")) * 100
    mid = pd.DatetimeIndex(x.ts).hour.isin(C3.MID_HOURS)
    qs = [1, 5, 25, 50, 75, 95, 99]
    rows = []
    for lab, mk in (("전체", np.ones(len(d), bool)), ("한낮(ts 11~15)", mid)):
        v = d[mk]
        rows.append({"행": lab, "행 수": f"{len(v):,}", **{f"p{q}": round(float(np.percentile(v, q)), 3) for q in qs},
                     "평균": round(float(v.mean()), 3), "절댓값 평균": round(float(np.abs(v).mean()), 3)})
    blk = [round(float(np.abs(d[x.block.to_numpy() == b]).mean()), 3) for b in range(N_BLOCKS)]
    return pd.DataFrame(rows), blk


def screen_report(par, mirror, cap, smp, smp_df, log) -> None:
    pd.set_option("display.width", 240)
    s, f = SCREEN_SET, SCREEN_FOLD
    tm = set_meta_ok(s, f)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)

    gb, fb, rb, db, Cold = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
    gs, fc, rc, dc, S, C = bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
    Q5.same_rows(gb, gs)
    if not np.array_equal(C, Cold):
        sys.exit("[중단] P8의 CatBoost 묶음 합이 P3와 다름")
    check_log({(s, f): rb["W"]}, {(s, f): f"cv3p3:P3:{s}:{f}"}, log, "기준 P3+DG")
    s_, tb, _ = par[f]
    t = years(gb.ts)
    a = gb.actual.to_numpy(dtype="float64")
    base = gb[["group", "ts", "actual"]]
    fS, fC, fG = (dg_apply(v, s_, t, tb) for v in (S, C, gb.forecast.to_numpy(dtype="float64")))
    WS, WC, WG = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fS, fC, fG))
    check_log({(s, f): WG}, {(s, f): f"cv3g2:G2:{s}:{f}"}, log, "단독 G2+DG")
    dw = rc["W"] - rb["W"]
    ok = screen_pass(dw)
    out(f"===== [P8-SCREEN] 1단계 선별 ({s}·{f}) {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보 P8+DG: 0.5 × 학생(저장 예측 {TAG}, 교사 시드 {tm['seed']}) + 0.5 × CatBoost(저장 예측 {CB_TAG}), 그 뒤 DG | 기준 P3+DG = 로그 cv3p3:P3:{s}:{f} (1원 이내)")
    out(f"s·t̄ ({f}): {s_ * 100:+.3f}%/년, {tb:.3f}년")
    out(f"기준 P3+DG W {rb['W']:,.0f}원 | P8+DG W {rc['W']:,.0f}원 | ΔW {dw:+,.0f}원 ({dw / M_:+.3f}M, 기준 대비 {dw / rb['W'] * 100:+.3f}%)")
    out(f"선별 문턱 ΔW ≤ {SCREEN_THR / M_:+.1f}M → {'통과 → 2단계는 사용자 승인 뒤' if ok else '미달 → P8을 닫는다 (2단계 실행 안 함)'}")

    out("\n=== (참고, 선별에 안 씀) ===")
    tot, brows = teacher_w(s, f, gen_raw_cache(), mirror, smp_df)
    out(f"1. 교사 OOF 자체의 {f} 학습 구간 W (실측을 아는 상한, 같은 블록 G2 기준선 없음): {tot['W'] / M_:.3f}M")
    out(pd.DataFrame(brows).to_string(index=False))
    out(f"2. 학생 단독+DG W {WS:,.0f}원, G2+DG W {WG:,.0f}원(로그 cv3g2와 1원 이내) → 학생 − G2 {(WS - WG) / M_:+.3f}M | CatBoost 단독+DG W {WC:,.0f}원")
    r_sc, r_gc, r_sg = rho_mid(fS, fC, a, gb.ts), rho_mid(fG, fC, a, gb.ts), rho_mid(fS, fG, a, gb.ts)
    spread = 0.5 * (WS + WC) - rc["W"]
    out(f"3. 한낮 묶음 오차 상관: 학생·CatBoost {r_sc:.4f} (같은 칸 G2·CatBoost {r_gc:.4f}, P3 판정 4칸 평균 0.960), 학생·G2 {r_sg:.4f} | "
        f"분산 효과 0.5 × (W_S + W_C) − W_P8 {spread / M_:+.3f}M")
    dtab, blk = diff_stats(s, f)
    out("4. ŷ_T − y (설비용량 대비 %, 학생 학습 행):\n" + dtab.to_string(index=False))
    out("   블록별 |ŷ_T − y| 평균(%): " + ", ".join(f"블록 {b + 1} {v}" for b, v in enumerate(blk)))
    wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
    dwr = wt * (np.abs(fc - a) - np.abs(fb - a))
    h = gb.ts.dt.hour.to_numpy()
    bd = {lab: float(dwr[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
    if abs(sum(bd.values()) - dw) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
        sys.exit("[중단] 시간대·일 단위 합계 ≠ ΔW")
    out("5. 시간대별 ΔW (백만 원): " + ", ".join(f"{k} {v / M_:+.3f}" for k, v in bd.items()))
    out("   교사 실측 13열 gain 비중(블록별): " + ", ".join(f"블록 {i['block'] + 1} {i['obs_gain_share']}" for i in tm["blocks"]))
    g = pd.DataFrame([i["obs_gain"] for i in tm["blocks"]]).mean().sort_values(ascending=False)
    out("   실측 열 gain 비중 평균 상위 5: " + ", ".join(f"{c[4:]} {v:.4f}" for c, v in g.head(5).items()))
    out(f"   실측 정리: 중복 키 A {tm['obs_stats']['A']['dup_keys']}, 범위 밖 → NaN "
        + ", ".join(f"{k[6:]} {v}" for w in ("A", "B") for k, v in tm["obs_stats"][w].items() if k.startswith("range_") and v)
        + f", 2021-11 B {tm['obs_stats']['B']['b_window_rows']:,}행 NaN, 블록 경계 {tm['bounds']}, 블록 학습 행 {tm['train_rows_per_block']}")
    if os.path.exists(TIMES):
        tmx = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("6. 학습 시간:\n" + tmx.to_string(index=False))
        out(f"   학습+예측 합 {fmt(pd.to_numeric(tmx.t_sec, errors='coerce').sum())}")
    with open(SCREEN_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n기록: {SCREEN_OUT} (experiment_log 기록 안 함, 2단계 판정 때만)", flush=True)


# ---------------------------------------------------------------- 2단계 (설계 4-2, 사용자 승인 뒤)
def screen_dw(par, mirror, cap, smp, smp_df) -> float:
    """1단계 저장본으로 S1·fold3 ΔW(P8+DG − P3+DG, 원)를 다시 계산한다 (2단계 시작 조건 확인용)."""
    set_meta_ok(SCREEN_SET, SCREEN_FOLD)
    rb = C3.bundle_w_p3(SCREEN_SET, SCREEN_FOLD, par, mirror, cap, smp, smp_df)[2]
    rc = bundle_w_p8(SCREEN_SET, SCREEN_FOLD, par, mirror, cap, smp, smp_df)[2]
    return rc["W"] - rb["W"]


def gate_from_log(log: pd.DataFrame, remaining: int | None = None) -> tuple[bool, str]:
    """[P8-SUB]·[SUB-1106] 생성 조건을 experiment_log로 확인한다: memo:증류 P8 판정의 판정 등급·가드 위반 문구 + 로그 4칸으로 다시 계산한 A(P8 − P3).
    반환 (충족 여부, 설명). 기록이 없으면 충족 아님. remaining은 selftest에서만 넘긴다(기본은 submission_log로 센다)."""
    import re
    memo = log.loc[log.experiment == MEMO, "change"]
    if memo.empty:
        return False, f"{MEMO} 행 없음"
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    names = [(f"cv3p8:P8:{s}:{f}", f"cv3p3:P3:{s}:{f}") for s in RUN_SETS for f in JUDGE]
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
    return sub_gate(raw, bad, a_m, rem), (f"판정 {raw}, 가드 위반 {g.group(1)}, A {a_m:+.3f}M (로그 4칸), 남은 제출 {rem}회 → 기준 "
                                          + ("새 후보에 쓰지 않음" if thr is None else f"A ≤ {thr}M"))


def stage2_ok(par, mirror, cap, smp, smp_df) -> float:
    """2단계 시작 조건: CLAUDE.md [P8]에 사용자 승인 표시 + 1단계 저장본으로 다시 계산한 ΔW가 문턱 통과. 아니면 멈춘다."""
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if STAGE2_TEXT not in fh.read():
            sys.exit("[중단] CLAUDE.md [P8]에 2단계 사용자 승인 표시가 없음 → 2단계 학습 안 함")
    dw = screen_dw(par, mirror, cap, smp, smp_df)
    if not screen_pass(dw):
        sys.exit(f"[중단] 1단계 ΔW {dw / M_:+.3f}M가 문턱을 넘지 못함 → 2단계 학습 안 함")
    done(f"2단계 시작 조건: 사용자 승인 표시 있음, 1단계 저장본 ΔW {dw / M_:+.3f}M (문턱 ≤ {SCREEN_THR / M_:+.1f}M)")
    return dw


def report2(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    """판정 v2 (fold2·3, S1·S2, 기준 P3+DG) + 참고 출력. write_log면 experiment_log 기록."""
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)

    W, D, RES, BD, SW, CBW, G2W, CORR, SPREAD, TW, DIFF, TSEED = ({} for _ in range(12))
    rows = []
    gen_raw = gen_raw_cache()
    for f in JUDGE:
        for s in RUN_SETS:
            tm = set_meta_ok(s, f)
            TSEED[(s, f)] = tm["seed"]
            gb, fb, rb, db, Cold = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
            gs, fc, rc, dc, S, C = bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
            Q5.same_rows(gb, gs)
            if not np.array_equal(C, Cold):
                sys.exit("[중단] P8의 CatBoost 묶음 합이 P3와 다름")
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
            fS, fC, fG = (dg_apply(v, s_, t, tb) for v in (S, C, gb.forecast.to_numpy(dtype="float64")))
            SW[(s, f)], CBW[(s, f)], G2W[(s, f)] = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fS, fC, fG))
            CORR[(s, f)] = {"학생·CatBoost": rho_mid(fS, fC, a, gb.ts), "G2·CatBoost": rho_mid(fG, fC, a, gb.ts), "학생·G2": rho_mid(fS, fG, a, gb.ts)}
            SPREAD[(s, f)] = 0.5 * (SW[(s, f)] + CBW[(s, f)]) - rc["W"]
            TW[(s, f)] = teacher_w(s, f, gen_raw, mirror, smp_df)[0]["W"]
            DIFF[(s, f)] = diff_stats(s, f)
            rows.append({"세트": s, "fold": f, "기준 P3+DG W (원)": f"{rb['W']:,.0f}", "P8+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    check_log({(s, f): G2W[(s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "단독 G2+DG")
    out(f"===== [P8] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: 0.5 × 학생(저장 예측 {TAG}, 정답 = 교사 OOF, 교사 시드 S1 {teacher_seed('S1')}·S2 {teacher_seed('S2')}) + 0.5 × CatBoost(저장 예측 {CB_TAG}), "
        f"그 뒤 DG | 기준 P3+DG W = 로그 cv3p3 (1원 이내)")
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
    out("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 P3+DG) ===")
    out(f"A = {st['A']:+.3f} 백만 원")
    out(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    out(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    out(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    out("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
        + f" → 위반 {','.join(bad) if bad else '없음'}")
    out(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P8-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P8-SUB]·[SUB-1106] 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, 기각 아님 {raw != '기각'}, "
        f"A {st['A']:+.3f}M → " + ("생성 조건 충족 → 생성 여부는 사용자가 정함 (이번 실행에서는 만들지 않음)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))

    # 참고 출력 (판정에 안 씀)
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
    out("\n=== (참고) 학생 단독 + DG, 한낮 오차 상관, 분산 효과, 교사 OOF W (4칸) ===")
    orows = [{"세트": s, "fold": f, "교사 시드": TSEED[(s, f)], "학생+DG W": f"{SW[(s, f)]:,.0f}", "G2+DG W": f"{G2W[(s, f)]:,.0f}",
              "학생 − G2 (백만 원)": f"{(SW[(s, f)] - G2W[(s, f)]) / M_:+.3f}", "CatBoost+DG W": f"{CBW[(s, f)]:,.0f}",
              "한낮 상관 학생·CatBoost": f"{CORR[(s, f)]['학생·CatBoost']:.4f}", "한낮 상관 G2·CatBoost": f"{CORR[(s, f)]['G2·CatBoost']:.4f}",
              "한낮 상관 학생·G2": f"{CORR[(s, f)]['학생·G2']:.4f}", "분산 효과 (백만 원)": f"{SPREAD[(s, f)] / M_:+.3f}",
              "교사 OOF 학습 구간 W (백만 원)": f"{TW[(s, f)] / M_:.3f}"} for f in JUDGE for s in RUN_SETS]
    out(pd.DataFrame(orows).to_string(index=False))
    sg2 = {f: float(np.mean([SW[(s, f)] - G2W[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    out("학생 단독+DG ΔW (두 세트 평균, G2+DG 대비, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in sg2.items()) + f" | 평균 {np.mean(list(sg2.values())):+.3f}")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + " (P3 판정 때 G2·CatBoost 0.960)")
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    out(f"분산 효과 0.5 × (W_학생 + W_CatBoost) − W_P8 평균 {spread_v:+.3f}M (P3 때 +1.562M, P6 때 +2.054M)")
    out("교사 OOF는 같은 블록 G2 기준선이 없어 절대값만 본다 (fold 학습 구간 길이·발전소 수가 달라 fold끼리도 비교하지 않는다).")
    drows = []
    for f in JUDGE:
        for s in RUN_SETS:
            tab, blk = DIFF[(s, f)]
            al, md = tab.iloc[0], tab.iloc[1]
            drows.append({"세트": s, "fold": f, "학습 행": al["행 수"], "p1": al.p1, "p5": al.p5, "p25": al.p25, "p50": al.p50, "p75": al.p75,
                          "p95": al.p95, "p99": al.p99, "평균": al["평균"], "절댓값 평균": al["절댓값 평균"],
                          "한낮 평균": md["평균"], "한낮 절댓값 평균": md["절댓값 평균"], "블록별 절댓값 평균": "/".join(str(v) for v in blk)})
    out("\n=== (참고) ŷ_T − y (설비용량 대비 %, 학생 학습 행) ===\n" + pd.DataFrame(drows).to_string(index=False))
    tm_txt = ""
    if os.path.exists(TIMES):
        tmx = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간 ===\n" + tmx.to_string(index=False))
        tm_txt = f"학습+예측 합 {fmt(pd.to_numeric(tmx.t_sec, errors='coerce').sum())}"
        out(tm_txt)
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)

    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p8:P8:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p8 또는 memo:증류 P8 판정 행이 이미 있음 → 추가 안 함")
    text0 = ("[P8] 0.5 × 학생(G2 163열·설정 그대로, 정답만 교사 OOF: G2 163열 + 학습 구간 실측 13열 LightGBM, 블록 4개 OOF, 세트 시드 3개 중앙값) "
             "+ 0.5 × CatBoost(cv3p3 저장 예측), 결합 뒤 DG")
    log_experiment([(f"cv3p8:P8:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} (교사 시드 {teacher_seed(s)}) × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p8.py: 기준 P3+DG(cv3p3), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 1단계 [P8-SCREEN] S1·fold3 ΔW {dws['S1']['fold3'] / M_:+.3f}M로 통과(문턱 −0.6M), 2단계는 사용자 승인 뒤. "
            f"참고(판정에 안 씀) fold3 2025-01~05 S1 {ref['S1'] / M_:+.3f}M, S2 {ref['S2'] / M_:+.3f}M, 두 세트 평균 {ref_mean / M_:+.3f}M, "
            f"학생 단독+DG ΔW G2 대비 " + "/".join(f"{sg2[f]:+.3f}" for f in JUDGE) + ", 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items())
            + f", 분산 효과 평균 {spread_v:+.3f}M" + (f", {tm_txt}" if tm_txt else "") + ". "
            f"[P8-SUB]·[SUB-1106] 판정 시점 남은 제출 {rem}회 → 기준 {('없음(새 후보에 안 씀)' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}, "
            f"제출 파일은 만들지 않음(생성은 사용자 승인 뒤). 비율 50:50·교사 정의·실측 열·블록은 고정이다. "
            f"사전 확인 모두 통과, 동적 검사 실패·경고 없음. 규칙은 CLAUDE.md [P8-SCREEN]·[P8] 2026-11-06 19:40 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p8 행 {len(names)}개와 {MEMO} 추가", flush=True)


_GEN = {}


def gen_raw_cache() -> pd.DataFrame:
    if "g" not in _GEN:
        g = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
        g["ts"] = g.ts.dt.as_unit("us")
        _GEN["g"] = g
    return _GEN["g"]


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
        return
    par = dg_params(sites, cap)
    if a.train2 or a.report_only:
        if a.train2:
            if not a.no_other_training:
                sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
            stage2_ok(par, mirror, cap, smp, smp_df)
            exist = [p for s, f in STAGE2_CELLS for p in [teacher_path(s, f), pred_path(TAG, s, f)] + [seed_path(s, f, sd) for sd in SETS[s]]
                     if os.path.exists(p)]
            if exist and not a.resume:
                sys.exit(f"이미 있는 저장본 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
            F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
            _GEN["g"] = gen_raw
            stop = start_watchdog(check=power_ok, note=False)
            g2_path_check(cfg, F, gen_raw, smp)
            set_meta_ok(SCREEN_SET, SCREEN_FOLD)
            done(f"1단계 저장본 재사용: 학생 {SCREEN_SET} {SCREEN_FOLD} 세트 파일·교사 OOF 설정이 현재와 같음")
            for s, f in STAGE2_CELLS:
                train_cell(cfg, F, gen_raw, sites, smp, s, f, a.resume)
            stop.set()
            del F
            gc.collect()
            done("2단계 학습")
        report2(par, mirror, cap, smp, smp_df, log, a.log and not a.train2)
        done("판정 v2 보고")
        return
    if a.screen:
        if not a.no_other_training:
            sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        s, f = SCREEN_SET, SCREEN_FOLD
        exist = [p for p in [teacher_path(s, f), pred_path(TAG, s, f)] + [seed_path(s, f, sd) for sd in SETS[s]] if os.path.exists(p)]
        if exist and not a.resume:
            sys.exit(f"이미 있는 저장본 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        _GEN["g"] = gen_raw
        stop = start_watchdog(check=power_ok, note=False)
        g2_path_check(cfg, F, gen_raw, smp)
        train_cell(cfg, F, gen_raw, sites, smp, s, f, a.resume)
        stop.set()
        del F
        gc.collect()
        done("1단계 학습")
    screen_report(par, mirror, cap, smp, smp_df, log)
    done("1단계 선별 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", action="store_true", help="사전 확인 → 교사 OOF 4회 → 학생 3회 → 선별 보고 (기록은 p8_screen.txt만)")
    ap.add_argument("--screen-report", action="store_true", help="저장본으로 선별 보고만")
    ap.add_argument("--train2", action="store_true", help="2단계: 사전 확인 → 나머지 세 칸 학습 → 판정 v2 보고 (기록 없음, 사용자 승인 표시 필요)")
    ap.add_argument("--report-only", action="store_true", help="저장본으로 판정 v2 보고만")
    ap.add_argument("--log", action="store_true", help="--report-only와 함께: experiment_log 기록")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 교사 OOF·학생 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="규칙 문구·고정값·버전만 확인 (학습 없음)")
    a = ap.parse_args()
    if sum([a.screen, a.screen_report, a.train2, a.report_only, a.check_only]) != 1:
        ap.error("--screen, --screen-report, --train2, --report-only, --check-only 중 하나만")
    if a.log and not a.report_only:
        ap.error("--log는 --report-only와 함께만")
    if a.check_only:
        run(a)
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    print(f"\n===== cv3_p8 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
    status("시작 (" + ("1단계 학습" if a.screen else "2단계 학습" if a.train2 else "보고") + (", 이어서" if a.resume else "") + (", 기록" if a.log else "") + ")")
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
