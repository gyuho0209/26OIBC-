"""README 정산식 기준 로컬 채점.

    S = Σ SMP(t)·실적(t) − 0.10 × Σ SMP(t)·k(t)·|예측(t) − 실적(t)|
    k(t) = 3 (ts의 시가 11~15), 그 외 1.  ts는 KST 우측닫힘.

집합(group)이 여럿이면 집합별로 계산해 합산한다.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

PENALTY_RATE = 0.10


def k_of(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """시간대 가중치 k. ts는 tz-aware KST."""
    h = pd.DatetimeIndex(ts).hour
    return np.where((h >= 11) & (h <= 15), 3, 1).astype("int8")


def settle(df: pd.DataFrame, smp: pd.DataFrame,
           group_col: str = "group") -> dict:
    """정산 결과.

    df : [group, ts, actual, forecast] (kWh)
    smp: [ts, smp] (원/kWh). k 열이 없으면 ts로 계산.
    반환: S, R(매전수익), W(페널티), AE(절대오차 합, kWh), WAE(SMP·k 가중 절대오차 합)
    """
    s = smp[["ts", "smp"] + (["k"] if "k" in smp else [])]
    d = df.merge(s, on="ts", how="left", validate="many_to_one")
    if d.smp.isna().any():
        raise ValueError(f"SMP 없는 시각 {d.smp.isna().sum()}개")
    if "k" not in d:
        d["k"] = k_of(d.ts)
    err = (d.forecast - d.actual).abs()
    R = float((d.smp * d.actual).sum())
    wae = float((d.smp * d.k * err).sum())
    W = PENALTY_RATE * wae
    return {"S": R - W, "R": R, "W": W, "AE": float(err.sum()), "WAE": wae,
            "n_groups": int(d[group_col].nunique()) if group_col in d else 1}


def penalty_by_hour(df: pd.DataFrame, smp: pd.DataFrame) -> pd.DataFrame:
    """시각(ts.hour)별 페널티 W와 비중(%)."""
    d = df.merge(smp[["ts", "smp"]], on="ts", how="left")
    d["k"] = k_of(d.ts)
    d["W"] = PENALTY_RATE * d.smp * d.k * (d.forecast - d.actual).abs()
    out = d.groupby(d.ts.dt.hour).W.sum().rename_axis("hour").to_frame()
    out["share%"] = out.W / out.W.sum() * 100
    return out
