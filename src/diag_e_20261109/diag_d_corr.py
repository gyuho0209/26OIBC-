"""읽기 전용 진단 D: P11(신경망 N)·P6(G2t) 저장 예측 vs P13+DG 한낮 오차 상관 + 후보 단독+DG W. 학습·기록·섞기 없음, 집계만 출력."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
from scoring import settle
from cv3_fx import dg_params, RUN_SETS, JUDGE
from cv3_seedsets import pred_path
from cv3_bc import bundles
from cv3_dg import years
from cv3_p2 import dg_apply
from cv3_p3 import rho_mid, meta_path
import cv3_p13 as C13
import cv3_p6 as C6
import cv3_p11 as C11

sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train()
smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)

CANDS = {"P11 N(신경망)": C11.TAG, "P6 G2t": C6.TAG}
print("[읽기 전용] 후보 단독+DG vs P13+DG 한낮(ts 11~15) 오차 상관 (함수 cv3_p3.rho_mid). 섞기 없음")
print(f"모듈 상수: P13 학생m 태그 {C13.STM_TAG}, CatBoostm 태그 {C13.CBM_TAG}")
rows = []
for nm, tag in CANDS.items():
    for s in RUN_SETS:
        for f in JUDGE:
            p = pred_path(tag, s, f)
            ok = os.path.exists(p)
            p13ok = all(os.path.exists(pred_path(t, s, f)) for t in (C13.STM_TAG, C13.CBM_TAG))
            rel = os.path.relpath(p, os.path.dirname(SRC)).replace("\\", "/")
            if not ok or not p13ok:
                rows.append((nm, s, f, rel, ok, p13ok, None, None, None, None))
                continue
            gc, fc13, rc13, _, S13, C13b = C13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
            gn = bundles(s, f, mirror, cap, tag=tag)
            if not (gn[["group", "ts"]].reset_index(drop=True).equals(gc[["group", "ts"]].reset_index(drop=True))
                    and np.array_equal(gn.actual.to_numpy(), gc.actual.to_numpy())):
                sys.exit(f"[중단] 행/실적 불일치 {nm} {s} {f}")
            sj, tb, _ = par[f]
            t = years(gn.ts)
            fcand = dg_apply(gn.forecast.to_numpy(dtype="float64"), sj, t, tb)
            a = gc.actual.to_numpy(dtype="float64")
            W = settle(gc[["group", "ts", "actual"]].assign(forecast=fcand), smp_df)["W"]
            r13 = rho_mid(fcand, fc13, a, gc.ts)
            fS, fC = dg_apply(S13, sj, t, tb), dg_apply(C13b, sj, t, tb)
            rS, rC = rho_mid(fcand, fS, a, gc.ts), rho_mid(fcand, fC, a, gc.ts)
            rows.append((nm, s, f, rel, ok, p13ok, r13, W, rc13["W"], (rS, rC)))
for r in rows:
    nm, s, f, rel, ok, p13ok, r13, W, W13, rsc = r
    if r13 is None:
        print(f"{nm} {s} {f}: 저장 예측 {'있음' if ok else '없음'} / P13 {'있음' if p13ok else '없음'}  {rel}")
    else:
        print(f"{nm} {s} {f}: 저장 있음 {rel}\n    ρ(후보+DG, P13+DG) {r13:.4f} | ρ(후보, 학생m) {rsc[0]:.4f} ρ(후보, CatBoostm) {rsc[1]:.4f} | 후보 단독+DG W {W/1e6:,.3f}M | P13+DG W {W13/1e6:,.3f}M")
print()
for nm in CANDS:
    v = [r[6] for r in rows if r[0] == nm and r[6] is not None]
    if v:
        print(f"{nm}: 칸 {len(v)}개 평균 ρ {np.mean(v):.4f} (최소 {min(v):.4f}, 최대 {max(v):.4f})")
