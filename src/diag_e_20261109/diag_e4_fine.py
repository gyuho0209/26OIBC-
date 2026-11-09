"""E4 보충: 평가 구간 A 운량 round 대체 칸의 월별 정밀 비율 (관측소-시각 칸 기준, 모든 시각). 집계만."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P

st, cl = "wa_station", "wa_cloud"
f = pd.read_parquet(f"{P.PROC}/forecast_wa_test.parquet", columns=[st, "round", "ts", cl])
f["ts"] = f.ts.dt.as_unit("us")
a = f[f["round"] == 17].set_index([st, "ts"])[cl]
b = f[f["round"] == 10].set_index([st, "ts"])[cl]
idx = a.index.union(b.index)
a, b = a.reindex(idx), b.reindex(idx)
d = pd.DataFrame({"fill": (a.isna() & b.notna()).to_numpy(), "r17only": (a.notna() & b.isna()).to_numpy()})
ts = pd.DatetimeIndex(idx.get_level_values("ts"))
d["m"] = (ts - pd.Timedelta(hours=1)).strftime("%Y-%m")
d["h"] = ts.hour
g = d.groupby("m").agg(칸수=("fill", "size"), 채움칸=("fill", "sum"), 채움pct=("fill", "mean"), r17만칸=("r17only", "sum"), r17만pct=("r17only", "mean"))
g["채움pct"] *= 100
g["r17만pct"] *= 100
print("[평가 구간 A 운량, 관측소-시각 칸 (모든 시각)]")
print(g[(g.채움칸 > 0) | (g.r17만칸 > 0)].round(4).to_string())
print(f"채움 칸 합 {int(d.fill.sum())}, 그중 낮(ts 6~20시) {int(d.fill[(d.h>=6)&(d.h<=20)].sum())}, 관측소 수 {a[(a.isna() & b.notna()).to_numpy()].index.get_level_values(0).nunique()}")
