"""진단 (학습 없음, 읽기 전용): [HOL] 휴일 잔차 상한. 규칙: CLAUDE.md [HOL] (2026-10-28 실행 전 고정).

    python src/cv3_cstarget.py        # 선행: cs S1·S2 시드별 예측 (cv3_seedpred_E4cstgt_<세트>_<fold>.parquet). 없으면 중단
    python src/diag_hol.py

대상 = cs+DG: diag_psb와 같은 계산 (cs 세트 앙상블 × (1 + s(t − t̄)), 0 미만은 0, s·t̄ = cv3_dg.slope_s·t_bar).
  mirror 묶음 W가 로그 cv3csdg:<세트>:<fold>와 1원 이내인지 먼저 확인 (다르면 중단).
휴일 = holidays_kr.weekday_holidays() (관공서 공휴일·대체공휴일·임시공휴일·선거일 중 토·일이 아닌 날, 코드에 적은 달력.
  대상일 전에 알 수 있는 값). 날짜 = 대상일 = (ts − 1시간)의 날짜 (pipeline.site_frame과 같은 정의).
  날 종류: 휴일 / 주말(대상일 토·일, 토·일 공휴일 포함) / 평일(그 밖).
잔차율 = (묶음 예측 − 묶음 실적) ÷ 묶음 설비용량. 묶음 설비용량 = sites.csv capacity_kw의 mirror 묶음 합 (상수).
  상수라서 보정량(중앙값 × 설비용량)은 묶음 × 시각별 kWh 잔차 중앙값과 같다.
오라클 보정 = 그 fold 검증 구간 휴일 행의 묶음 × 시각(ts의 시)별 잔차율 중앙값을 휴일 행에서만 뺀다.
  칸의 휴일 행 < 3 → 보정 0. 보정 후 0 미만은 0.
상한 = (보정 후 W − cs+DG W)의 S1·S2·fold2·3 평균. 검증 구간 실적으로 만든 보정을 같은 구간에 적용한 낙관값.
[DIAG] 기준: 감소 ≥ 2백만 원 → 실험 후보, 1~2백만 원 → 보류, < 1백만 원 → 제외.
함께 보고: fold별 휴일 수·휴일 행 W 비중, 날 종류별 11~15시(ts의 시) 잔차율 중앙값(전체·봄 3~5월), 학습 구간 휴일 수.
결과: outputs/diag_hol.csv. 원본 행은 출력하지 않는다 (집계만). experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys, time
import datetime as dtm
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import SETS, pred_path, ensemble, load_saved
from cv3_dg import slope_s, t_bar, years, EPOCH, YEAR, MIN_SITES
from diag_pr_trend import clear_hours
from diag_psb import bundle
from holidays_kr import weekday_holidays, RANGE

M = 1e6
RUN_SETS = ["S1", "S2"]
JUDGE = ["fold2", "fold3"]
CS_TAG = "E4cstgt"
MIN_ROWS = 3
TOL = 1.0                                            # 원. 로그 W와 같은지 판단
HOL = weekday_holidays()
OUT = f"{OUTD}/diag_hol.csv"


def day_type(ts: pd.Series) -> np.ndarray:
    """대상일(ts − 1시간의 날짜) 기준 '휴일' / '주말' / '평일'."""
    d = ts - pd.Timedelta(hours=1)
    hol = d.dt.date.isin(list(HOL)).to_numpy()
    wkend = (d.dt.weekday >= 5).to_numpy()
    return np.where(hol, "휴일", np.where(wkend, "주말", "평일"))


def w_rows(g: pd.DataFrame, smp: pd.Series) -> np.ndarray:
    """묶음 프레임의 행별 W (원)."""
    return PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * np.abs(g.forecast.to_numpy() - g.actual.to_numpy())


def hol_oracle(g: pd.DataFrame, gcap: pd.Series) -> tuple[pd.DataFrame, dict]:
    """휴일 행에서 묶음 × 시각별 잔차율 중앙값을 뺀 묶음 프레임과 칸 통계."""
    c = gcap.reindex(g.group).to_numpy()
    rate = (g.forecast.to_numpy() - g.actual.to_numpy()) / c
    hour = g.ts.dt.hour.to_numpy()
    hol = g.dtype.to_numpy() == "휴일"
    h = pd.DataFrame({"group": g.group.to_numpy()[hol], "hour": hour[hol], "rate": rate[hol]})
    cell = h.groupby(["group", "hour"]).rate.agg(["median", "size"])
    cell["corr"] = np.where(cell["size"] >= MIN_ROWS, cell["median"], 0.0)
    key = pd.MultiIndex.from_arrays([g.group.to_numpy(), hour])
    corr = cell["corr"].reindex(key).fillna(0.0).to_numpy() * hol      # 휴일 행만
    g1 = g.assign(forecast=np.clip(g.forecast.to_numpy() - corr * c, 0, None))
    k3 = cell.index.get_level_values("hour").isin(range(11, 16))
    st = {"cells": len(cell), "cells_lt3": int((cell["size"] < MIN_ROWS).sum()),
          "corr_k3_med_pct": float(np.median(cell.loc[k3, "corr"]) * 100),
          "corr_k3_min_pct": float(cell.loc[k3, "corr"].min() * 100),
          "corr_k3_max_pct": float(cell.loc[k3, "corr"].max() * 100)}
    return g1, st


def rate_stats(g: pd.DataFrame, gcap: pd.Series) -> dict:
    """날 종류별 11~15시 잔차율 중앙값 (%) — 전체, 봄(ts의 월 3~5)."""
    c = gcap.reindex(g.group).to_numpy()
    rate = (g.forecast.to_numpy() - g.actual.to_numpy()) / c * 100
    k3 = np.isin(g.ts.dt.hour.to_numpy(), range(11, 16))
    spring = np.isin(g.ts.dt.month.to_numpy(), [3, 4, 5])
    out = {}
    for t in ("휴일", "평일", "주말"):
        m = k3 & (g.dtype.to_numpy() == t)
        out[f"rate_k3_{t}"] = float(np.median(rate[m])) if m.any() else np.nan
        out[f"n_k3_{t}"] = int(m.sum())
        ms = m & spring
        out[f"rate_k3_봄_{t}"] = float(np.median(rate[ms])) if ms.any() else np.nan
        out[f"n_k3_봄_{t}"] = int(ms.sum())
    return out


def train_holidays() -> pd.DataFrame:
    """fold별 학습 구간(데이터 시작 ~ 검증 시작 전날)의 평일 휴일 수. 목록 범위(RANGE) 밖 날짜는 셀 수 없다."""
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["ts"])
    first = (gen.ts.min() - pd.Timedelta(hours=1)).date()
    rows = []
    for name, start, _ in FOLDS:
        last = (start - pd.Timedelta(hours=1)).date() - dtm.timedelta(days=1)
        rows.append({"학습": name, "데이터 시작": first, "끝": last,
                     "평일 휴일(목록 범위)": len(weekday_holidays(max(first, RANGE[0]), last))})
    last = dtm.date(2025, 5, 31)
    rows.append({"학습": "최종(train_final)", "데이터 시작": first, "끝": last,
                 "평일 휴일(목록 범위)": len(weekday_holidays(max(first, RANGE[0]), last))})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 220)
    miss = [pred_path(CS_TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(CS_TAG, s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 cs 예측 없음 (학습하지 않음): {miss}")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    gcap = cap.groupby(mirror.reindex(cap.index)).sum()
    print("묶음 설비용량 (kW): " + ", ".join(f"{k} {v:,.1f}" for k, v in gcap.items()))
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    xall = clear_hours(sites)                        # slope_s는 안에서 장애 표시 행을 뺀다 (cv3csdg와 같은 입력)

    rows = []
    for name, start, end in FOLDS:
        if name not in JUDGE:
            continue
        s_, n = slope_s(xall, start, cap)
        tb = t_bar(gen, start)
        print(f"\n{name}: s = {s_ * 100:+.3f} %/년 (대상 {n}곳), t̄ = {tb:.3f}년 ({(EPOCH + tb * YEAR).strftime('%Y-%m-%d')})",
              flush=True)
        if n < MIN_SITES:
            sys.exit(f"[중단] {name} 기울기 대상 {n}곳 < {MIN_SITES} (cv3csdg 판정 fold와 다름)")
        for st in RUN_SETS:
            raw = ensemble(load_saved(CS_TAG, st, name), SETS[st])
            fac = 1.0 + s_ * (years(raw.ts) - tb)
            p = np.clip(raw.kwh.to_numpy() * fac, 0, None)
            g0 = bundle(raw, p, mirror)
            r0 = settle(g0, smp_df)
            exp = f"cv3csdg:{st}:{name}"
            lw = float(log.loc[log.experiment == exp, "val_W"].iloc[-1])
            diff = r0["W"] - lw
            print(f"  [{st}] cs+DG W {r0['W'] / M:.6f}M vs 로그 {exp} {lw / M:.6f}M → 차이 {diff:+.3f}원", flush=True)
            if abs(diff) >= TOL:
                sys.exit(f"[중단] cs+DG W가 로그와 다름 ({exp}, 차이 {diff:+.3f}원)")
            g0 = g0.assign(dtype=day_type(g0.ts))
            g1, cs_ = hol_oracle(g0, gcap)
            r1 = settle(g1.drop(columns="dtype"), smp_df)
            w0, w1 = w_rows(g0, smp), w_rows(g1, smp)
            assert abs(w0.sum() - r0["W"]) < TOL and abs(w1.sum() - r1["W"]) < TOL, "행별 W 합 ≠ settle W"
            k3 = k_of(g0.ts) == 3
            dt_ = g0.dtype.to_numpy()
            hol = dt_ == "휴일"
            ndays = {t: int(pd.Series((g0.ts[dt_ == t] - pd.Timedelta(hours=1)).dt.date).nunique())
                     for t in ("휴일", "평일", "주말")}
            rows.append({"세트": st, "fold": name, "s_pct_yr": s_ * 100, "t_bar": tb, "W_log": lw, "W_repro_diff": diff,
                         "W_csdg": r0["W"], "W_hol": r1["W"], "dW": r1["W"] - r0["W"],
                         "dW_k3": float((w1 - w0)[k3].sum()), "dW_other": float((w1 - w0)[~k3].sum()),
                         "days_휴일": ndays["휴일"], "days_평일": ndays["평일"], "days_주말": ndays["주말"],
                         "W_share_휴일": float(w0[hol].sum() / w0.sum()),
                         "W_share_주말": float(w0[dt_ == "주말"].sum() / w0.sum()),
                         "W_per_day_휴일": float(w0[hol].sum() / ndays["휴일"]),
                         "W_per_day_평일": float(w0[dt_ == "평일"].sum() / ndays["평일"]),
                         "W_per_day_주말": float(w0[dt_ == "주말"].sum() / ndays["주말"]),
                         **cs_, **rate_stats(g0, gcap)})
            print(f"  [{st}] 보정 후 W {r1['W'] / M:.3f}M, ΔW {(r1['W'] - r0['W']) / M:+.3f}M "
                  f"(k=3 {rows[-1]['dW_k3'] / M:+.3f}, 그 밖 {rows[-1]['dW_other'] / M:+.3f}) | "
                  f"휴일 {ndays['휴일']}일, W 비중 {rows[-1]['W_share_휴일'] * 100:.2f}% | {time.time() - t0:.0f}초", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False, encoding="utf-8-sig")
    show = t.set_index(["세트", "fold"])[["W_csdg", "W_hol", "dW", "dW_k3", "dW_other"]] / M
    print("\n=== W (백만 원) ===\n" + show.round(3).to_string())
    up = float(t.dW.mean())
    k3m, otm = float(t.dW_k3.mean()), float(t.dW_other.mean())
    red = -up
    verdict = "실험 후보" if red >= 2 * M else ("보류" if red >= 1 * M else "제외")
    print(f"\n상한 (보정 후 W − cs+DG W, S1·S2·fold2·3 평균) = {up / M:+.3f} 백만 원 "
          f"(k=3 {k3m / M:+.3f}, 그 밖 {otm / M:+.3f}) → 감소 {red / M:.3f} 백만 원 → [DIAG] {verdict}")
    cols = ["days_휴일", "days_평일", "days_주말", "W_share_휴일", "W_share_주말",
            "W_per_day_휴일", "W_per_day_평일", "W_per_day_주말",
            "cells", "cells_lt3", "corr_k3_med_pct", "corr_k3_min_pct", "corr_k3_max_pct"]
    print("\n=== 휴일 수·W 비중·보정 칸 ===\n" + t.set_index(["세트", "fold"])[cols].T.round(4).to_string())
    rc = [c for c in t.columns if c.startswith("rate_k3_") or c.startswith("n_k3_")]
    print("\n=== 11~15시 잔차율 중앙값 (%, (예측 − 실적) ÷ 묶음 설비용량) ===\n"
          + t.set_index(["세트", "fold"])[rc].T.round(3).to_string())
    print("\n=== 학습 구간 평일 휴일 수 (목록 범위 2021-06-01~) ===\n" + train_holidays().to_string(index=False))
    print(f"\n저장: {OUT} | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
