"""[P15] 발전소별 고정 통계 열 site_ratio. 규칙: CLAUDE.md [P15] (2026-11-08 11:45 실행 전 고정, 커밋 ac2aa6e), 설계 docs/PLAN_p15_20261108.md 2장.
cv3_p15(검증)와 make_p15_submission(제출)이 같은 함수를 쓴다. pandas·numpy만 쓰고 파일을 읽지 않는다(값은 호출한 쪽이 넘긴다).

정의:
  칸 = (site_id, ts의 시, 대상일(ts − 1시간의 날짜)의 월). 발전소 수 × 24 × 12.
  칸값 = [그 발전소·그 칸 통계 행의 Σ 이용률 ÷ Σ cs 분모] ÷ [같은 (시, 월)의 모든 발전소 통계 행의 Σ 이용률 ÷ Σ cs 분모].
    이용률 = pipeline.train_frames의 y(실적 ÷ 설비용량, 0~1.2. 학생 정답을 교사 OOF로 바꾸기 전의 실적),
    cs 분모 = pipeline.cs_denom (max(ghi_cs ÷ 1000, 0.05)).
  통계 행 = 학습 프레임(태양고도 > 0) 중 exclude 아닌 행(tr_mask)이면서 아래 범위 안.
  그 발전소·그 칸의 통계 행 10개 미만 → 1.0. 결측 칸(통계 행 없음, 전체 비율이 0이거나 유한하지 않음) → 1.0. 나머지는 0~3으로 자른다.
  학습 구간 행(ts < before): 블록 b의 행에는 블록 b 밖 통계 행으로 계산한 값 (분자·분모·전체 비율 모두).
    블록 = cv3_p8.block_bounds·block_of와 같은 경계(호출한 쪽이 교사 OOF 메타 bounds와 같은지 확인).
  그 밖 행(ts ≥ before, 검증·평가 구간): 학습 구간 통계 행 전체로 계산한 값.
생성 시각: 학습 구간(ts < before) 실적으로만 계산 → 예측 시점보다 한참 전에 확정된 값 → 원천 시각 leakcheck.PAST,
  원천 종류 ("train_stat",). 기압 열(wa_ground_press)의 train_stat 몫처럼 원천 시각을 늦추지 않는다. 평가 구간 실적·SMP·실측은 쓰지 않는다.
"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd

import leakcheck as LC

COL = "site_ratio"
MIN_ROWS = 10                 # 그 발전소·그 칸의 통계 행이 이보다 적으면 FILL
LO, HI = 0.0, 3.0             # 자르기 범위
FILL = 1.0                    # 행 수 미달·결측 칸의 값
N_HM = 24 * 12                # (시, 월) 칸 수
SRC = LC.PAST                 # 원천 시각: 학습 구간 확정값
KIND = ("train_stat",)        # 원천 종류


def target_days(ts: pd.Series) -> np.ndarray:
    """대상일 = ts − 1시간의 날짜 (datetime64[D]). cv3_p8.target_days와 같은 계산."""
    return (ts.dt.tz_localize(None) - pd.Timedelta(hours=1)).to_numpy().astype("datetime64[D]")


def site_codes(site_id: pd.Series, sites: list) -> np.ndarray:
    """site_id → 0..len(sites)−1. 목록에 없는 발전소가 있으면 ValueError."""
    code = pd.Categorical(site_id, categories=list(sites)).codes.astype(np.int64)
    if (code < 0).any():
        raise ValueError(f"[site_ratio] 발전소 목록에 없는 site_id {int((code < 0).sum())}행")
    return code


def cell_index(site_id: pd.Series, ts: pd.Series, sites: list) -> np.ndarray:
    """칸 번호 = 발전소 번호 × 288 + 시 × 12 + (대상일 월 − 1)."""
    hour = ts.dt.hour.to_numpy().astype(np.int64)
    month = pd.DatetimeIndex(target_days(ts)).month.to_numpy().astype(np.int64)
    return site_codes(site_id, sites) * N_HM + hour * 12 + (month - 1)


def cell_table(cell: np.ndarray, util: np.ndarray, den: np.ndarray, use: np.ndarray, n_sites: int) -> tuple[np.ndarray, dict]:
    """통계 행(use)으로 칸값 표를 만든다. 반환 (칸값 [n_sites × 288], 보고 dict)."""
    use = np.asarray(use, dtype=bool)
    c = cell[use]
    u = np.asarray(util, dtype="float64")[use]
    d = np.asarray(den, dtype="float64")[use]
    if not (np.isfinite(u).all() and np.isfinite(d).all()):
        raise ValueError("[site_ratio] 통계 행의 이용률·분모에 유한하지 않은 값이 있음")
    n_cells = n_sites * N_HM
    num = np.bincount(c, weights=u, minlength=n_cells)
    dn = np.bincount(c, weights=d, minlength=n_cells)
    n = np.bincount(c, minlength=n_cells)
    hm = c % N_HM
    gnum = np.bincount(hm, weights=u, minlength=N_HM)
    gden = np.bincount(hm, weights=d, minlength=N_HM)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(gden > 0, gnum / gden, np.nan)
        gfull = np.tile(g, n_sites)                    # 칸 k의 (시, 월) = k % 288
        raw = (num / np.where(dn > 0, dn, np.nan)) / gfull
    g_ok = np.isfinite(gfull) & (gfull > 0)
    ok = (n >= MIN_ROWS) & g_ok & np.isfinite(raw)
    val = np.where(ok, np.clip(raw, LO, HI), FILL)
    rep = {"rows": int(use.sum()), "cells": int(n_cells), "empty": int((n == 0).sum()), "under": int(((n > 0) & (n < MIN_ROWS)).sum()),
           "hm_bad": int((~(np.isfinite(g) & (g > 0))).sum()), "hm_bad_nonempty": int(((~(np.isfinite(g) & (g > 0))) & (np.bincount(hm, minlength=N_HM) > 0)).sum()),
           "filled": int((~ok).sum()), "filled_nonempty": int((~ok & (n > 0)).sum()), "clipped": int((ok & ((raw < LO) | (raw > HI))).sum()),
           "nonempty": int((n > 0).sum()), "_n": n}           # "_n"(칸별 행 수 배열)은 보고 파일에 쓰지 않는다
    return val, rep


def fold_values(cell: np.ndarray, util: np.ndarray, den: np.ndarray, stat: np.ndarray, early: np.ndarray, days: np.ndarray,
                bounds: np.ndarray, n_sites: int) -> tuple[np.ndarray, dict]:
    """행별 site_ratio. early = 학습 구간 행(ts < before), stat = 통계 행(early이면서 exclude 아님), days = 대상일,
    bounds = 블록 2..n의 첫날(cv3_p8.block_bounds). 학습 구간 행은 블록 밖 통계, 나머지 행은 학습 구간 통계 전체.
    반환 (값 float64, 보고 {"full": …, "blocks": [...], "tables": {"full": 칸값, b: 칸값}, ...})."""
    stat, early = np.asarray(stat, dtype=bool), np.asarray(early, dtype=bool)
    if (stat & ~early).any():
        raise ValueError("[site_ratio] 통계 행이 학습 구간 밖에 있음")
    block = np.full(len(cell), -1, dtype=np.int64)
    block[early] = np.searchsorted(bounds, days[early], side="right")          # = cv3_p8.block_of
    out = np.full(len(cell), np.nan)
    full, rep_full = cell_table(cell, util, den, stat, n_sites)
    out[~early] = full[cell[~early]]
    tables, counts, reps = {"full": full}, {"full": rep_full.pop("_n")}, []
    for b in range(len(bounds) + 1):
        v, r = cell_table(cell, util, den, stat & (block != b), n_sites)
        rows = early & (block == b)
        out[rows] = v[cell[rows]]
        tables[b] = v
        counts[b] = r.pop("_n")
        reps.append({**r, "block": b, "block_rows": int(rows.sum()), "block_stat_rows": int((stat & (block == b)).sum()),
                     "block_rows_filled": int((v[cell[rows]] == FILL).sum())})
    if np.isnan(out).any():
        raise AssertionError("[site_ratio] 값이 비어 있는 행이 있음")
    rep = {"full": {**rep_full, "rows_after": int((~early).sum()), "rows_after_filled": int((full[cell[~early]] == FILL).sum())},
           "blocks": reps, "tables": tables, "counts": counts, "block": block}
    return out, rep


def eval_values(cell_eval: np.ndarray, cell: np.ndarray, util: np.ndarray, den: np.ndarray, stat: np.ndarray, n_sites: int) -> tuple[np.ndarray, dict]:
    """평가 구간 행: 학습 구간 통계 행 전체로 만든 칸값을 붙인다. 반환 (값, 보고)."""
    full, rep = cell_table(cell, util, den, stat, n_sites)
    rep.pop("_n")
    v = full[cell_eval]
    return v, {**rep, "eval_rows": int(len(v)), "eval_rows_filled": int((v == FILL).sum())}


def value_sha(v: np.ndarray) -> str:
    """float32로 바꾼 값 배열의 바이트 해시 (프레임에 붙이는 값과 같음)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(v, dtype="float32")).tobytes()).hexdigest()


def overlap(rep: dict, values: np.ndarray, stat: np.ndarray, frame: pd.DataFrame, n_sites: int) -> dict:
    """겹침 점검 (참고 출력, 판정에 안 씀).
    칸값 표준편차: 학습 구간 전체 통계의 채우지 않은 칸. (시, 월)별 발전소 간 표준편차: 채우지 않은 칸이 10곳 이상인 (시, 월)의 중앙값·최소·최대.
    블록 간 표준편차: 블록 표 4개 모두 채우지 않은 칸의 표준편차 중앙값. 1.0인 칸 비율: 전체 칸, 통계 행이 있는 칸.
    상관: 통계 행(학습 행)의 site_ratio 값과 lat·lon·cap."""
    full = rep["tables"]["full"]
    nb = len(rep["blocks"])
    fill_full = full == FILL
    real = ~fill_full
    M = full.reshape(n_sites, N_HM)
    R = real.reshape(n_sites, N_HM)
    sd_hm = [float(np.std(M[R[:, k], k])) for k in range(N_HM) if R[:, k].sum() >= 10]
    B = np.vstack([rep["tables"][b] for b in range(nb)])
    both = (B != FILL).all(axis=0)
    sd_blk = B[:, both].std(axis=0) if both.any() else np.array([np.nan])
    x = np.asarray(values, dtype="float64")[stat]
    cor = {c: float(np.corrcoef(x, frame[c].to_numpy(dtype="float64")[stat])[0, 1]) for c in ("lat", "lon", "cap")}
    return {"cell_sd": float(np.std(full[real])) if real.any() else float("nan"), "cell_mean": float(np.mean(full[real])) if real.any() else float("nan"),
            "hm_sd_median": float(np.median(sd_hm)) if sd_hm else float("nan"), "hm_sd_min": float(np.min(sd_hm)) if sd_hm else float("nan"),
            "hm_sd_max": float(np.max(sd_hm)) if sd_hm else float("nan"), "hm_n": len(sd_hm),
            "block_sd_median": float(np.median(sd_blk)), "block_sd_cells": int(both.sum()),
            "one_share_all": float(fill_full.mean()), "one_share_nonempty": float(fill_full[rep["counts"]["full"] > 0].mean()),
            "corr": cor, "train_value_mean": float(x.mean()), "train_value_sd": float(x.std()), "train_rows_one": float((x == FILL).mean())}
