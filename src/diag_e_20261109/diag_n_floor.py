"""읽기 전용 진단 N(바닥 재기): fold2 검증 구간에서 (a) P13+DG 저장 예측 vs (b) fold3 교사 OOF(y_teacher × 설비용량, DG 없음).
저장본만 읽음(학습·다운로드 없음), 집계만 출력, 파일 저장 없음.
해석(결과 전 고정): W_b/W_a <= 0.80 -> '날씨 정보만으로 설명 가능', >= 0.95 -> '날씨 알아도 크게 안 줄어듦', 사이 -> 판단 보류.
(판정에 쓰는 값 = 전체 시각, S1·S2 평균 W 비율. ts 11~15 비율은 함께 보고.)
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
from cv3_seedsets import SETS, ensemble, load_saved
import cv3_p13 as N13
import cv3_p8 as C8
from cv3_bc import fc_cloud_nat, HOURS

F2 = "fold2"
sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train(); smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)
s_, tb, _ = par[F2]

# 구간
_, start2, end2 = C8.fold_of(F2)
print(f"fold2 검증 구간: {start2} ~ {end2}")


def fc_cloud_b(sites):
    w = sites.groupby("wb_station").capacity_kw.sum()
    fc = pd.read_parquet(f"{P.RAW}/train/forecast_wb.parquet", columns=["wb_station", "round", "ts", "wb_cloud"])
    fc = fc[fc.ts.dt.hour.isin(HOURS) & fc.wb_station.isin(w.index) & fc["round"].isin(P.ROUNDS)]
    fc = fc.pivot_table(index=["wb_station", "ts"], columns="round", values="wb_cloud")
    f = fc[17].fillna(fc[10]).dropna().rename("fc").reset_index()
    f["d"] = P.target_date(f.ts)
    sd = f.groupby(["wb_station", "d"]).fc.mean().reset_index()
    sd["w"] = sd.wb_station.map(w)
    g = sd.assign(x=sd.fc * sd.w).groupby("d")[["x", "w"]].sum()
    return g.x / g.w


clA, clB = fc_cloud_nat(sites), fc_cloud_b(sites)


def agg(df, col):
    x = df.assign(group=df.site_id.map(mirror))
    return x.groupby(["group", "ts"], as_index=False).agg(actual=("energy", "sum"), fc=(col, "sum"))


def wvec(g, fc):
    return PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * np.abs(fc - g.actual.to_numpy())


day_cells = {}
tot = {}
for s in ("S1", "S2"):
    N13.set_meta_ok(N13.STM_TAG, s, F2); N13.set_meta_ok(N13.CBM_TAG, s, F2)
    rs = ensemble(load_saved(N13.STM_TAG, s, F2), SETS[s]); rc = ensemble(load_saved(N13.CBM_TAG, s, F2), SETS[s])
    for r in (rs, rc):
        r["ts"] = r.ts.dt.as_unit("us")
    # 교사 OOF (fold3 저장본), 해시·메타 확인
    tp = C8.teacher_path(s, "fold3")
    with open(C8.meta_path(tp) if hasattr(C8, "meta_path") else tp.replace(".parquet", ".json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    t = pd.read_parquet(tp, columns=["site_id", "ts", "exclude", "y_teacher", "kwh_teacher"])
    t["ts"] = t.ts.dt.as_unit("us")
    assert C8.arr_sha(t.y_teacher.to_numpy(dtype="float32")) == meta["y_teacher_sha"], "교사 OOF 해시 불일치"
    tw = t[(t.ts >= start2) & (t.ts <= end2)]
    ka = pd.MultiIndex.from_frame(rs[["site_id", "ts"]]); kc = pd.MultiIndex.from_frame(rc[["site_id", "ts"]]); kt = pd.MultiIndex.from_frame(tw[["site_id", "ts"]])
    assert ka.equals(kc) or set(ka) == set(kc), "S/C 행 불일치"
    common = ka.intersection(kt)
    only_a = ka.difference(kt); only_t = kt.difference(ka)
    print(f"\n[{s}] 행: 저장 예측(a) {len(ka):,}, 교사(b, 구간 안) {len(kt):,}, 공통 {len(common):,} "
          f"(a의 {len(common)/len(ka):.4%}, b의 {len(common)/len(kt):.4%}), a에만 {len(only_a):,}, b에만 {len(only_t):,}")
    # 공통 행 사용
    def sub(df):
        m = pd.MultiIndex.from_frame(df[["site_id", "ts"]]).isin(common)
        return df[m].sort_values(["site_id", "ts"]).reset_index(drop=True)
    rs, rc, tw = sub(rs), sub(rc), sub(tw)
    assert rs[["site_id", "ts"]].equals(tw[["site_id", "ts"]]) and rs[["site_id", "ts"]].equals(rc[["site_id", "ts"]])
    if len(only_a):
        oa = rs.iloc[:0]
    # 교사 kWh: y_teacher × 설비용량 (kwh_teacher와 일치 점검)
    tw["kwh_t"] = tw.y_teacher.to_numpy(dtype="float64") * tw.site_id.map(cap).to_numpy(dtype="float64")
    print(f"  y_teacher×설비용량 vs kwh_teacher 최대 절대차 {np.abs(tw.kwh_t - tw.kwh_teacher).max():.3e} kWh, 교사 exclude 행 {int(tw.exclude.sum()):,}")
    S = agg(rs, "kwh"); C = agg(rc, "kwh"); B = agg(tw.assign(energy=rs.energy.to_numpy(), kwh=tw.kwh_t), "kwh")
    assert S[["group", "ts"]].equals(C[["group", "ts"]]) and S[["group", "ts"]].equals(B[["group", "ts"]])
    assert np.array_equal(S.actual, B.actual)
    fc_a = dg_apply(0.5 * S.fc.to_numpy(dtype="float64") + 0.5 * C.fc.to_numpy(dtype="float64"), s_, years(S.ts), tb)
    fc_b = B.fc.to_numpy(dtype="float64")
    wa, wb = wvec(S, fc_a), wvec(S, fc_b)
    # 점검: (a) W == settle, (b) settle, (a) == P13+DG(공통=전체일 때)
    base = S[["group", "ts", "actual"]]
    print(f"  점검: W_a 합 {wa.sum():,.0f} / settle {settle(base.assign(forecast=fc_a), smp_df)['W']:,.0f}, "
          f"W_b 합 {wb.sum():,.0f} / settle {settle(base.assign(forecast=fc_b), smp_df)['W']:,.0f}")
    _, _, sres, _, _, _ = N13.bundle_w_p13(s, F2, par, mirror, cap, smp, smp_df)
    print(f"  참고 P13+DG(전체 행) W {sres['W']:,.0f}  (공통 행 W_a와 차 {wa.sum() - sres['W']:,.0f})")
    h = S.ts.dt.hour.to_numpy(); mid = np.isin(h, range(11, 16))
    d = P.target_date(S.ts).to_numpy()
    tot[s] = dict(a=wa.sum(), b=wb.sum(), a_mid=wa[mid].sum(), b_mid=wb[mid].sum())
    print(f"  W_a {wa.sum():,.0f}  W_b {wb.sum():,.0f}  비 {wb.sum()/wa.sum():.4f} | ts11~15: W_a {wa[mid].sum():,.0f}  W_b {wb[mid].sum():,.0f}  비 {wb[mid].sum()/wa[mid].sum():.4f}")
    day_cells[s] = pd.DataFrame({"d": d, "mid": mid, "wa": wa, "wb": wb})

print("\n=== 두 세트 평균 ===")
Wa = np.mean([tot[s]["a"] for s in tot]); Wb = np.mean([tot[s]["b"] for s in tot])
Wam = np.mean([tot[s]["a_mid"] for s in tot]); Wbm = np.mean([tot[s]["b_mid"] for s in tot])
print(f"전체  W_a {Wa/1e6:8.3f}M  W_b {Wb/1e6:8.3f}M  W_b/W_a {Wb/Wa:.4f}")
print(f"ts11~15 W_a {Wam/1e6:8.3f}M  W_b {Wbm/1e6:8.3f}M  W_b/W_a {Wbm/Wam:.4f}")

# 운량 3등분: 대상일마다 A·B 전국 가중 평균 운량(11~15시, round17→10)의 순위 평균 (A·B 척도 차이 회피), fold2 대상일
days = pd.Index(sorted(day_cells["S1"].d.unique()))
xa, xb = clA.reindex(days), clB.reindex(days)
print(f"\n운량 예보 결측일 A {int(xa.isna().sum())}, B {int(xb.isna().sum())} (결측일은 해당 쪽 순위를 뺀 평균/둘 다 없으면 제외)")
rk = pd.concat([xa.rank(pct=True), xb.rank(pct=True)], axis=1).mean(axis=1)
ok = rk.notna()
tert = pd.Series(pd.qcut(rk[ok].rank(method="first"), 3, labels=["맑음", "중간", "흐림"]), index=rk[ok].index)
print(f"A·B 순위상관(일) {xa[ok].corr(xb[ok], method='spearman'):.3f}, 평균 운량 A/B 3등분별: " +
      ", ".join(f"{k} A {xa[tert[tert==k].index].mean():.1f}% B {xb[tert[tert==k].index].mean():.1f}% ({(tert==k).sum()}일)" for k in ["맑음", "중간", "흐림"]))
print(f"\n{'칸':<6}{'일수':>5} | {'전체 W_a(M)':>12}{'W_b(M)':>10}{'비':>8} | {'ts11~15 W_a(M)':>15}{'W_b(M)':>10}{'비':>8}")
for k in ["맑음", "중간", "흐림"]:
    dd = set(tert[tert == k].index)
    ra, rb, ram, rbm = [], [], [], []
    for s, c in day_cells.items():
        m = c.d.isin(dd).to_numpy()
        ra.append(c.wa[m].sum()); rb.append(c.wb[m].sum()); ram.append(c.wa[m & c.mid.to_numpy()].sum()); rbm.append(c.wb[m & c.mid.to_numpy()].sum())
    a, b, am, bm = map(np.mean, (ra, rb, ram, rbm))
    print(f"{k:<6}{len(dd):>5} | {a/1e6:12.3f}{b/1e6:10.3f}{b/a:8.4f} | {am/1e6:15.3f}{bm/1e6:10.3f}{bm/am:8.4f}")
r = Wb / Wa
v = "날씨 정보만으로 1위와의 11%를 설명할 수 있다" if r <= 0.80 else ("날씨를 알아도 크게 안 줄어든다(차이는 다른 데 있다)" if r >= 0.95 else "판단 보류")
print(f"\n[판정, 결과 전 고정] 전체 W_b/W_a = {r:.4f} → {v}")
