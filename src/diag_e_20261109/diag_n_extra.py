import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC); os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
from scoring import k_of, PENALTY_RATE
from cv3_fx import dg_params
from cv3_dg import years
from cv3_p2 import dg_apply
from cv3_seedsets import SETS, ensemble, load_saved
import cv3_p13 as N13, cv3_p8 as C8
F2="fold2"
sites=pd.read_csv(f"{P.RAW}/sites.csv"); cap=sites.set_index("site_id").capacity_kw
mirror=pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp=P.load_smp_train(); par=dg_params(sites,cap); s_,tb,_=par[F2]
_,st,en=C8.fold_of(F2)
W=lambda g,fc: PENALTY_RATE*g.ts.map(smp).to_numpy()*k_of(g.ts)*np.abs(fc-g.actual.to_numpy())
res={}
for s in ("S1","S2"):
    rs=ensemble(load_saved(N13.STM_TAG,s,F2),SETS[s]); rc=ensemble(load_saved(N13.CBM_TAG,s,F2),SETS[s])
    for r in (rs,rc): r["ts"]=r.ts.dt.as_unit("us")
    t=pd.read_parquet(C8.teacher_path(s,"fold3"),columns=["site_id","ts","y_teacher"]); t["ts"]=t.ts.dt.as_unit("us")
    t=t[(t.ts>=st)&(t.ts<=en)]
    m=rs.merge(t,on=["site_id","ts"],how="left",validate="one_to_one")
    miss=m.y_teacher.isna().to_numpy()
    print(f"[{s}] 교사에 없는 a 행 {miss.sum():,}: 실적 합 {m.energy[miss].sum():,.1f} kWh, 실적>0 행 {(m.energy[miss]>0).sum():,}, 예측(학생m) 합 {rs.kwh[miss].sum():,.1f} kWh, 예측>0 행 {(rs.kwh[miss]>0).sum():,}; 시각 분포 시(hour) {sorted(rs.ts[miss].dt.hour.unique().tolist())}")
    print(f"     교사가 있는 행 중 실적>0 {(m.energy[~miss]>0).sum():,}행, 시(hour) {sorted(rs.ts[~miss].dt.hour.unique().tolist())}")
    kb=np.where(miss,0.0,m.y_teacher.fillna(0).to_numpy(dtype="float64")*m.site_id.map(cap).to_numpy(dtype="float64"))
    x=pd.DataFrame({"site_id":m.site_id,"ts":m.ts,"energy":m.energy,"a":0.5*rs.kwh.to_numpy()+0.5*rc.kwh.to_numpy(),"b":kb})
    x["group"]=x.site_id.map(mirror)
    g=x.groupby(["group","ts"],as_index=False).agg(actual=("energy","sum"),a=("a","sum"),b=("b","sum"))
    fa=dg_apply(g.a.to_numpy(dtype="float64"),s_,years(g.ts),tb)
    wa,wb=W(g,fa),W(g,g.b.to_numpy())
    mid=np.isin(g.ts.dt.hour.to_numpy(),range(11,16))
    res[s]=(wa.sum(),wb.sum(),wa[mid].sum(),wb[mid].sum())
    print(f"     전체 행(교사 없는 행은 b=0): W_a {wa.sum():,.0f}(P13+DG 로그와 비교) W_b {wb.sum():,.0f} 비 {wb.sum()/wa.sum():.4f} | 11~15 W_a {wa[mid].sum():,.0f} W_b {wb[mid].sum():,.0f} 비 {wb[mid].sum()/wa[mid].sum():.4f}")
a=np.mean([r[0] for r in res.values()]);b=np.mean([r[1] for r in res.values()]);am=np.mean([r[2] for r in res.values()]);bm=np.mean([r[3] for r in res.values()])
print(f"두 세트 평균(전체 행): W_a {a/1e6:.3f}M W_b {b/1e6:.3f}M 비 {b/a:.4f} | 11~15 W_a {am/1e6:.3f}M W_b {bm/1e6:.3f}M 비 {bm/am:.4f}")
