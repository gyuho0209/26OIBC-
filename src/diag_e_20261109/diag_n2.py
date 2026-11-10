"""읽기 전용 진단 N2 (이해용, 판정 기준 없음). 저장 예측·로그·저장 교사 OOF/메타·받아 둔 GFS 표만 읽음. 학습·다운로드·파일 저장 없음.
N2-1 정보 사다리, N2-2 교사 실측 열 gain, N2-3 예보 정확도.
"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from cv3_fx import dg_params
from cv3_dg import years
from cv3_p2 import dg_apply
from cv3_seedsets import SETS, ensemble, load_saved, pred_path
from cv3_bc import bundles, fc_cloud_nat, HOURS
import cv3_p13 as N13
import cv3_p8 as C8
import gfs_features as GF

sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train(); smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)
log = pd.read_csv("outputs/experiment_log.csv", encoding="utf-8-sig")
LW = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
M = 1e6

# ------------------------------------------------------------------ N2-1
STAGES = [("E4", None), ("cs+DG", "cv3csdg:{s}:{f}"), ("F1+DG", "cv3fx:F1:{s}:{f}"), ("G1+DG", "cv3gfs:G1:{s}:{f}"),
          ("G2+DG", "cv3g2:G2:{s}:{f}"), ("P3+DG", "cv3p3:P3:{s}:{f}"), ("P8+DG", "cv3p8:P8:{s}:{f}"), ("P13+DG", "cv3p13:P13:{s}:{f}")]
W = {}      # (stage, fold) -> {set: W}
SRC_OF = {}
for f in ("fold2", "fold3"):
    for name, key in STAGES:
        W[(name, f)] = {}
        for s in ("S1", "S2"):
            if key is None:
                if not os.path.exists(pred_path("E4", s, f)):
                    sys.exit(f"E4 저장 예측 없음 {s} {f}")
                g = bundles(s, f, mirror, cap)               # tag E4 (저장 예측)
                W[(name, f)][s] = settle(g[["group", "ts", "actual"]].assign(forecast=g.forecast.to_numpy()), smp_df)["W"]
                SRC_OF[name] = "저장 예측(E4, 세트 앙상블 → mirror 묶음 합, DG 없음)"
            else:
                k = key.format(s=s, f=f)
                v = LW.get(k)
                if v is None or np.isnan(v):
                    sys.exit(f"로그 없음 {k}")
                W[(name, f)][s] = float(v)
                SRC_OF[name] = "로그 val_W (" + key.split(":{s}")[0] + ")"
# 점검: P13 저장 예측 재계산 == 로그 (1원)
for f in ("fold2", "fold3"):
    for s in ("S1", "S2"):
        _, _, sres, _, _, _ = N13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
        assert abs(sres["W"] - W[("P13+DG", f)][s]) <= 1.0, (s, f, sres["W"], W[("P13+DG", f)][s])
print("[점검] P13+DG 저장 예측 재계산 = 로그 val_W (4칸 모두 1원 이내)")
print("단계별 출처:", {k: v for k, v in SRC_OF.items()})

# 교사 (fold2, 전체 행 b=0 기준 = 단계 W와 같은 행 집합; 공통 행만 쓴 값도 함께)
F2 = "fold2"
_, st2, en2 = C8.fold_of(F2)
s_, tb, _ = par[F2]
tw_full, tw_common = {}, {}
for s in ("S1", "S2"):
    rs = ensemble(load_saved(N13.STM_TAG, s, F2), SETS[s]); rs["ts"] = rs.ts.dt.as_unit("us")
    t = pd.read_parquet(C8.teacher_path(s, "fold3"), columns=["site_id", "ts", "y_teacher"]); t["ts"] = t.ts.dt.as_unit("us")
    t = t[(t.ts >= st2) & (t.ts <= en2)]
    m = rs.merge(t, on=["site_id", "ts"], how="left", validate="one_to_one")
    miss = m.y_teacher.isna().to_numpy()
    kb = np.where(miss, 0.0, m.y_teacher.fillna(0).to_numpy(dtype="float64") * m.site_id.map(cap).to_numpy(dtype="float64"))
    for lab, keep, dst in (("full", np.ones(len(m), bool), tw_full), ("common", ~miss, tw_common)):
        x = pd.DataFrame({"site_id": m.site_id[keep], "ts": m.ts[keep], "energy": m.energy[keep], "b": kb[keep]})
        x["group"] = x.site_id.map(mirror)
        g = x.groupby(["group", "ts"], as_index=False).agg(actual=("energy", "sum"), b=("b", "sum"))
        dst[s] = settle(g[["group", "ts", "actual"]].assign(forecast=g.b.to_numpy()), smp_df)["W"]
teacher = np.mean(list(tw_full.values()))
print(f"\n교사(fold2, 진단 N과 같은 계산) W: 전체 행(교사 없는 행 b=0) S1 {tw_full['S1']:,.0f} S2 {tw_full['S2']:,.0f} 평균 {teacher/M:.3f}M | 공통 행만 평균 {np.mean(list(tw_common.values()))/M:.3f}M (사다리에는 전체 행 값 사용)")

for f in ("fold2", "fold3"):
    print(f"\n=== N2-1 정보 사다리 {f} (S1·S2 평균, 단위 M원) ===")
    ws = [(n, np.mean(list(W[(n, f)].values()))) for n, _ in STAGES]
    e4 = ws[0][1]
    if f == "fold2":
        print(f"{'단계':<8}{'W':>9}{'직전 대비':>10}{'누적(E4 대비)':>14}{'메운 몫(%)':>11}{'누적 메운(%)':>13}   S1 / S2")
        gap = e4 - teacher / 1
        prev = None
        for n, w in ws:
            d = "" if prev is None else f"{(w - prev)/M:+.3f}"
            cum = (w - e4) / M
            fill = "" if prev is None else f"{(prev - w) / gap * 100:6.1f}"
            cfill = (e4 - w) / gap * 100
            print(f"{n:<8}{w/M:9.3f}{d:>10}{cum:14.3f}{fill:>11}{cfill:13.1f}   {W[(n,f)]['S1']/M:.3f} / {W[(n,f)]['S2']/M:.3f}")
            prev = w
        print(f"{'교사':<8}{teacher/M:9.3f}{(teacher - ws[-1][1])/M:+10.3f}{(teacher - e4)/M:14.3f}{'':>11}{100.0:13.1f}   {tw_full['S1']/M:.3f} / {tw_full['S2']/M:.3f}   (DG 없음, 시드 1개 단독, 블록 밖 자료)")
        print(f"E4 → 교사 거리 {gap/M:.3f}M (E4 W의 {gap/e4*100:.1f}%), P13+DG → 교사 남은 거리 {(ws[-1][1]-teacher)/M:.3f}M")
    else:
        print(f"{'단계':<8}{'W':>9}{'직전 대비':>10}{'누적(E4 대비)':>14}{'누적 감소(E4 W의 %)':>20}   S1 / S2")
        prev = None
        for n, w in ws:
            d = "" if prev is None else f"{(w - prev)/M:+.3f}"
            print(f"{n:<8}{w/M:9.3f}{d:>10}{(w - e4)/M:14.3f}{(e4 - w)/e4*100:20.2f}   {W[(n,f)]['S1']/M:.3f} / {W[(n,f)]['S2']/M:.3f}")
            prev = w

# ------------------------------------------------------------------ N2-2
print("\n=== N2-2 fold3 교사(S1) 실측 13열 gain 비중 ===")
mp = C8.meta_path(C8.teacher_path("S1", "fold3")) if hasattr(C8, "meta_path") else C8.teacher_path("S1", "fold3").replace(".parquet", ".json")
with open(mp, encoding="utf-8") as fh:
    meta = json.load(fh)
blocks = meta.get("blocks", [])
print(f"메타 키: {sorted(meta.keys())}")
if blocks and "obs_gain" in blocks[0]:
    cols = list(blocks[0]["obs_gain"].keys())
    tab = pd.DataFrame({f"블록{b['block']+1}": pd.Series(b["obs_gain"]) for b in blocks})
    tab["평균"] = tab.mean(axis=1)
    tab = tab.sort_values("평균", ascending=False)
    tab["13열 중 순위"] = np.arange(1, len(tab) + 1)
    pd.set_option("display.width", 200)
    print((tab * 1).round(4).to_string())
    print("블록별 실측 13열 합계 gain 비중:", [b.get("obs_gain_share") for b in blocks])
else:
    print("기록 없음")
mods = [f for f in os.listdir(P.PROC) if "teacher" in f.lower() and f.lower().endswith((".txt", ".model", ".json", ".pkl"))] if False else None

# ------------------------------------------------------------------ N2-3
print("\n=== N2-3 예보 정확도 (fold2, ts 11~15, 발전소 행) ===")
_, st3, _ = C8.fold_of("fold3")
t = pd.read_parquet(C8.teacher_path("S1", "fold3"), columns=["site_id", "ts"]); t["ts"] = t.ts.dt.as_unit("us")
t = t[(t.ts >= st2) & (t.ts <= en2)]
day_all = pd.Index(sorted(set(P.target_date(t.ts).tolist())))
rows = t[t.ts.dt.hour.isin(range(11, 16))].reset_index(drop=True)
st = sites.set_index("site_id")[["wa_station", "wb_station"]]
rows = rows.join(st, on="site_id")
print(f"행: 발전소·시각 {len(rows):,} (fold2 구간 ts 11~15), 대상일 {len(day_all)}")
flt = [("ts", ">=", st2), ("ts", "<=", en2)]
fa = pd.read_parquet(f"{P.RAW}/train/forecast_wa.parquet", columns=["wa_station", "round", "ts", "wa_cloud"], filters=flt)
fb_cols = ["wb_station", "round", "ts", "wb_cloud", "wb_uv_idx"]
fb = pd.read_parquet(f"{P.RAW}/train/forecast_wb.parquet", columns=fb_cols, filters=flt)
fa = fa[fa["round"] == 17].drop(columns="round"); fb = fb[fb["round"] == 17].drop(columns="round")
for d in (fa, fb):
    d["ts"] = d.ts.dt.as_unit("us")
    assert not d.duplicated([d.columns[0], "ts"]).any()
obs, _ = C8.load_obs(st3)
oa, ob = obs["A"], obs["B"]
x = rows.merge(fa, on=["wa_station", "ts"], how="left").merge(oa[["wa_station", "ts", "obs_wa_cloud"]], on=["wa_station", "ts"], how="left")
x = x.merge(fb, on=["wb_station", "ts"], how="left", suffixes=("", "_b")).merge(ob[["wb_station", "ts", "obs_wb_cloud", "obs_wb_uv_idx"]], on=["wb_station", "ts"], how="left")
assert len(x) == len(rows)
x["d"] = P.target_date(x.ts).to_numpy()

# 운량 3등분 (진단 N과 같은 정의)
clA = fc_cloud_nat(sites)
w = sites.groupby("wb_station").capacity_kw.sum()
fbn = pd.read_parquet(f"{P.RAW}/train/forecast_wb.parquet", columns=["wb_station", "round", "ts", "wb_cloud"])
fbn = fbn[fbn.ts.dt.hour.isin(HOURS) & fbn.wb_station.isin(w.index) & fbn["round"].isin(P.ROUNDS)]
fbn = fbn.pivot_table(index=["wb_station", "ts"], columns="round", values="wb_cloud")
ff = fbn[17].fillna(fbn[10]).dropna().rename("fc").reset_index(); ff["d"] = P.target_date(ff.ts)
sd = ff.groupby(["wb_station", "d"]).fc.mean().reset_index(); sd["w"] = sd.wb_station.map(w)
gg = sd.assign(x=sd.fc * sd.w).groupby("d")[["x", "w"]].sum(); clB = gg.x / gg.w
days = day_all
rk = pd.concat([clA.reindex(days).rank(pct=True), clB.reindex(days).rank(pct=True)], axis=1).mean(axis=1)
tert = pd.Series(pd.qcut(rk.rank(method="first"), 3, labels=["맑음", "중간", "흐림"]), index=rk.index)
x["tert"] = x.d.map(tert)


def stats(df, fc, ob):
    v = df[[fc, ob]].dropna()
    if len(v) < 3:
        return None
    dif = v[fc] - v[ob]
    return dict(n=len(v), miss=1 - len(v) / len(df), corr=float(np.corrcoef(v[fc], v[ob])[0, 1]), mad=float(dif.abs().mean()),
                bias=float(dif.mean()), mfc=float(v[fc].mean()), mob=float(v[ob].mean()))


def pr(lab, r):
    print(f"  {lab:<14} n {r['n']:>9,} 결측 {r['miss']:.2%} | 상관 {r['corr']:.3f} | 평균|예보−실측| {r['mad']:6.2f} | 평균(예보−실측) {r['bias']:+6.2f} | 예보 평균 {r['mfc']:.1f} 실측 평균 {r['mob']:.1f}")


print("전체 (운량 %, round 17 예보 vs 같은 관측소 실측)")
for lab, fc, ob in (("A wa_cloud", "wa_cloud", "obs_wa_cloud"), ("B wb_cloud", "wb_cloud", "obs_wb_cloud")):
    pr(lab, stats(x, fc, ob))
print("운량 3등분 칸별 (진단 N과 같은 정의: 대상일 A·B 순위 평균)")
for k in ["맑음", "중간", "흐림"]:
    d = x[x.tert == k]
    print(f" [{k}] 일수 {int((tert==k).sum())}, 행 {len(d):,}")
    for lab, fc, ob in (("A wa_cloud", "wa_cloud", "obs_wa_cloud"), ("B wb_cloud", "wb_cloud", "obs_wb_cloud")):
        pr(lab, stats(d, fc, ob))

# gfs_kt vs 실측 B 자외선
tab = GF.load_table()
u = pd.DatetimeIndex(x.ts.unique())
gk = pd.Series(GF.gfs_columns(u, tab)["gfs_kt"].astype("float64"), index=u)
x["gfs_kt"] = x.ts.map(gk)
v = x[["gfs_kt", "obs_wb_uv_idx", "wb_uv_idx", "ts"]].copy()
print(f"\ngfs_kt vs 실측 B 자외선 지수 (행 {len(x):,}, gfs_kt 결측 {x.gfs_kt.isna().mean():.2%}, 실측 UV 결측 {x.obs_wb_uv_idx.isna().mean():.2%})")
vv = v.dropna(subset=["gfs_kt", "obs_wb_uv_idx"])
print(f"  발전소 행 단위 상관 {np.corrcoef(vv.gfs_kt, vv.obs_wb_uv_idx)[0,1]:.3f} (n {len(vv):,})")
# 같은 ts의 관측소 평균 UV (gfs_kt는 ts당 하나)
ob_ts = vv.groupby("ts").agg(k=("gfs_kt", "first"), u=("obs_wb_uv_idx", "mean"))
print(f"  ts 단위(관측소 평균 UV) 상관 {np.corrcoef(ob_ts.k, ob_ts.u)[0,1]:.3f} (ts {len(ob_ts):,})")
# (월, 시) 평균을 뺀 상관: 계절·시각의 영향 제거
ob_ts["m"] = ob_ts.index.month; ob_ts["h"] = ob_ts.index.hour
dm = ob_ts[["k", "u"]] - ob_ts.groupby(["m", "h"])[["k", "u"]].transform("mean")
print(f"  ts 단위, (월·시) 평균 제거 후 상관 {np.corrcoef(dm.k, dm.u)[0,1]:.3f}")
if v.wb_uv_idx.notna().any():
    v2 = v.dropna(subset=["wb_uv_idx", "obs_wb_uv_idx"])
    o2 = v2.groupby("ts").agg(f=("wb_uv_idx", "mean"), u=("obs_wb_uv_idx", "mean"))
    o2["m"] = o2.index.month; o2["h"] = o2.index.hour
    d2 = o2[["f", "u"]] - o2.groupby(["m", "h"])[["f", "u"]].transform("mean")
    print(f"  (비교용) B 예보 wb_uv_idx(round 17) vs 실측 UV: 발전소 행 상관 {np.corrcoef(v2.wb_uv_idx, v2.obs_wb_uv_idx)[0,1]:.3f}, ts 단위 {np.corrcoef(o2.f, o2.u)[0,1]:.3f}, (월·시) 평균 제거 후 {np.corrcoef(d2.f, d2.u)[0,1]:.3f}")
