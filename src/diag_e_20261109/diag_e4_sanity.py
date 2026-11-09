"""E4 영(0) 결과 점검: 관측소-시각 단위(낮/밤 구분 없음) round 17 빈칸·round 10 대체 가능 비율, 연도별. 집계만."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P

for part in ("train", "test"):
    for fn, st, cl in (("wa", "wa_station", "wa_cloud"), ("wb", "wb_station", "wb_cloud")):
        f = pd.read_parquet(f"{P.PROC}/forecast_{fn}_{part}.parquet", columns=[st, "round", "ts", cl])
        n_rows = len(f)
        by_round = f.groupby("round").size().to_dict()
        nan_r = f[cl].isna().groupby(f["round"]).mean().mul(100).round(3).to_dict()
        f["ts"] = f.ts.dt.as_unit("us")
        a = f[f["round"] == 17].set_index([st, "ts"])[cl]
        b = f[f["round"] == 10].set_index([st, "ts"])[cl]
        idx = a.index.union(b.index)
        a, b = a.reindex(idx), b.reindex(idx)
        fill = (a.isna() & b.notna())
        none = (a.isna() & b.isna())
        yr = pd.DatetimeIndex(idx.get_level_values("ts")).year
        s = pd.DataFrame({"fill": fill.to_numpy(), "none": none.to_numpy(), "r17only": (a.notna() & b.isna()).to_numpy(), "y": yr}).groupby("y").agg(["mean"]).mul(100).round(3)
        print(f"[{part} {fn}] 행 {n_rows:,} round별 행 {by_round} 운량 NaN% {nan_r} | (관측소,ts) 칸 {len(idx):,} | 연도별 % (r17 빈칸→r10 채움 / 둘 다 없음 / r17만 있고 r10 없음):")
        print(s.to_string())
