"""읽기 전용 진단 L1~L4: 저수요일 효과의 크기·지속성·발전소별 위치·날짜 집중. 집계만 출력, 파일 저장 없음.
예측 = P13+DG 저장 예측 (cv3_p13: 학생m·CatBoostm 50:50 + DG), 묶음 단위(L1·L2·L4)와 발전소 단위(L3). 세트 S1·S2.
정의 (결과 전 고정, 이 파일에 적은 것):
- 저수요일 = 대상일(ts − 1시간의 날짜)이 토·일 또는 src/holidays_kr.py의 평일 휴일. 계절 = 대상일의 월: 봄 3~5, 가을 9~11, 그 외 12·1·2·6·7·8.
- 한낮 = ts의 시 11~15. 묶음 행 = (group, ts), cap = 그 시각 묶음 가동 설비용량(cv3_bc.bundles 의 cap, [BC] 정의).
- 잔차율 = (실적 − 예측) ÷ cap × 100 (%). 양수 = 과소예측, 음수 = 과대예측. D = 평일 중앙값 − 저수요일 중앙값 (양수 = 저수요일에 더 과대예측).
  묶음 행 중앙값은 S1·S2 평균 예측으로 계산 ([CUR]과 같음). W는 세트별로 계산해 평균 (0.1 × SMP × k × |예측 − 실적|, 묶음 단위, 로컬 W).
- L2: m은 S1·S2 평균 W를 최소로 만드는 값(0.80~1.00, 0.01 간격, 동률이면 1에 가까운 쪽). 예측 전체에 m을 곱한다(DG 뒤).
  fold3 대상일 2025-03 저수요일 한낮 행으로 맞춰 2025-04-01~05-31 저수요일 한낮 행에 그대로 적용, ΔW = W(m) − W(1).
  gfs_kt 변형: 대상일의 ts 11~15 gfs_kt 평균이 "그 달 모든 대상일" 중 상위 1/3(>= 2/3 분위수)인 저수요일만. 달마다 문턱을 따로 둔다.
  판정에 쓰는 ΔW는 기본(gfs_kt 없는) 변형의 4~5월 합이다. 참고: 4~5월에 직접 맞춘 오라클(제자리 값), fold2(2024) 같은 시험.
- L3: 봄(3~5월) 한낮 발전소 행 (실적 − 예측) ÷ 설비용량, 발전소 3등분은 그 봄에 행이 있는 발전소의 설비용량 순위 3등분. 장애 행도 빼지 않음.
  "한낮 실적 < 예측의 20%" 발전소-일 = 그 발전소·그 대상일 ts 11~15 실적 합 < 0.2 × 예측 합(예측 합 > 0).
  "전체 발전소 중앙값이 정상인 날" = 그날 발전소별 (실적 합 ÷ 예측 합)의 중앙값 ≥ T. T = 0.7 (주), 0.5·0.9 (민감도).
- L4: 2025 봄 저수요일 한낮 묶음 행의 과대예측 W (0.1 × SMP × k × max(예측 − 실적, 0)), 대상일별 합 → 상위 5일 비율. 두 세트 평균. 날짜는 출력하지 않음.
"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
from scoring import k_of, PENALTY_RATE
from cv3_fx import dg_params
from cv3_dg import years
from cv3_seedsets import SETS, load_saved, ensemble
from rejudge_tiers import check_log
from holidays_kr import weekday_holidays
from gfs_features import load_table, gfs_columns
import cv3_p13 as C13

M = 1e6
FOLDS_, SETS_ = ["fold2", "fold3"], ["S1", "S2"]
YEAR = {"fold2": 2024, "fold3": 2025}
HOL = set(weekday_holidays())
MID = list(range(11, 16))
sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train(); smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)
log = pd.read_csv(f"{P.ROOT}/outputs/experiment_log.csv")


def tdate(ts: pd.Series) -> pd.Series:
    return (ts - pd.Timedelta(hours=1)).dt.normalize().dt.tz_localize(None)


def lowflag(d: pd.Series) -> np.ndarray:
    return ((d.dt.weekday >= 5) | d.dt.date.isin(HOL)).to_numpy()


def season(mo: np.ndarray) -> np.ndarray:
    return np.select([np.isin(mo, [3, 4, 5]), np.isin(mo, [9, 10, 11])], ["봄", "가을"], "그 외")


# ================= 묶음 단위 P13+DG
G, FC, WT, WSET = {}, {}, {}, {}
for f in FOLDS_:
    base = None
    for s in SETS_:
        gs, fc, res = C13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)[:3]
        wt = PENALTY_RATE * gs.ts.map(smp).to_numpy() * k_of(gs.ts)
        w = float((wt * np.abs(fc - gs.actual.to_numpy(dtype="float64"))).sum())
        assert abs(w - res["W"]) < 1.0, (s, f, w, res["W"])
        WSET[(s, f)] = res["W"]
        if base is None:
            base = gs
        else:
            assert base[["group", "ts"]].equals(gs[["group", "ts"]]) and np.array_equal(base.actual, gs.actual) and np.array_equal(base.cap, gs.cap)
        FC[(s, f)] = np.asarray(fc, dtype="float64")
    d = tdate(base.ts)
    G[f] = dict(ts=base.ts, a=base.actual.to_numpy(dtype="float64"), cap=base.cap.to_numpy(dtype="float64"), d=d, mo=d.dt.month.to_numpy(),
                yr=d.dt.year.to_numpy(), hour=base.ts.dt.hour.to_numpy(), low=lowflag(d), wt=PENALTY_RATE * base.ts.map(smp).to_numpy() * k_of(base.ts))
    G[f]["fm"] = np.mean([FC[(s, f)] for s in SETS_], axis=0)
check_log(WSET, {(s, f): f"cv3p13:P13:{s}:{f}" for s in SETS_ for f in FOLDS_}, log, "기준 P13+DG")
avg4 = float(np.mean(list(WSET.values()))) / M
print(f"[L] 기준 P13+DG 4칸 평균 W {avg4:.3f}M (로그 128.834M), 칸별 묶음 W와 settle W 1원 이내, 로그 cv3p13 1원 이내")
print("[L] 묶음 행: " + ", ".join(f"{f} {len(G[f]['a']):,}행" for f in FOLDS_))


def wset(f, mask, m=1.0):
    g = G[f]
    return {s: float((g["wt"][mask] * np.abs(m * FC[(s, f)][mask] - g["a"][mask])).sum()) for s in SETS_}


def wmean(f, mask, m=1.0):
    return float(np.mean(list(wset(f, mask, m).values())))


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


# ================= L1
print("\n=== L1 · 묶음 한낮(ts 11~15) · P13+DG (S1·S2 평균 예측) · 잔차율 중앙값 % (양수 = 과소예측), D = 평일 − 저수요일 ===")
rows = []
for f in FOLDS_:
    g = G[f]
    wfold = float(np.mean([WSET[(s, f)] for s in SETS_]))
    sea = season(g["mo"])
    r = (g["a"] - g["fm"]) / g["cap"] * 100
    for nm in ["봄", "가을", "그 외"]:
        m0 = np.isin(g["hour"], MID) & (sea == nm)
        lo, wk = m0 & g["low"], m0 & ~g["low"]
        wl = wmean(f, lo)
        rows.append({"fold": f, "계절": nm, "평일 행": int(wk.sum()), "저수요일 행": int(lo.sum()),
                     "저수요일 일수": int(g["d"][lo].nunique()), "평일 중앙값": round(med(r[wk]), 3), "저수요일 중앙값": round(med(r[lo]), 3),
                     "D(%p)": round(med(r[wk]) - med(r[lo]), 3), "저수요일 한낮 W(M)": round(wl / M, 3), "fold W 대비 %": round(wl / wfold * 100, 3),
                     "평일 한낮 W(M)": round(wmean(f, wk) / M, 3)})
print(pd.DataFrame(rows).to_string(index=False))
print("(fold W: " + ", ".join(f"{f} {np.mean([WSET[(s, f)] for s in SETS_]) / M:.3f}M" for f in FOLDS_) + ")")
d3 = [x for x in rows if x["fold"] == "fold3" and x["계절"] == "봄"][0]["D(%p)"]

# ================= L2
MS = np.round(np.arange(0.80, 1.0001, 0.01), 2)


def fit_m(f, mask):
    ws = [wmean(f, mask, m) for m in MS]
    j = max(range(len(MS)), key=lambda i: (-ws[i], MS[i]))
    return float(MS[j])


def gfs_day_kt(f):
    g = G[f]
    tbl = load_table()
    mm = np.isin(g["hour"], MID)
    u = pd.DatetimeIndex(g["ts"][mm].unique())
    kt = pd.Series(np.asarray(gfs_columns(u, tbl)["gfs_kt"], dtype="float64"), index=u)
    x = pd.DataFrame({"d": g["d"][mm].to_numpy(), "kt": g["ts"][mm].map(kt).to_numpy()})
    return x.groupby("d").kt.mean()


def l2(f, fit_month, app_months, use_kt):
    g = G[f]
    yr = YEAR[f]
    base = np.isin(g["hour"], MID) & g["low"] & (g["yr"] == yr)
    sel_fit = base & (g["mo"] == fit_month)
    sel_app = base & np.isin(g["mo"], app_months)
    n_days = {}
    if use_kt:
        dk = gfs_day_kt(f)
        top = {}
        for mo in [fit_month] + list(app_months):
            dmo = dk[(dk.index.year == yr) & (dk.index.month == mo)].dropna()
            q = np.quantile(dmo.to_numpy(), 2 / 3)
            top[mo] = set(dmo.index[dmo >= q])
        kk = g["d"].map(dk).to_numpy()
        istop = np.array([(mo in top and dd in top[mo]) for mo, dd in zip(g["mo"], g["d"])])
        sel_fit, sel_app = sel_fit & istop, sel_app & istop
    if sel_fit.sum() == 0 or sel_app.sum() == 0:
        return None
    m = fit_m(f, sel_fit)
    w1, wm = wset(f, sel_app, 1.0), wset(f, sel_app, m)
    dws = {s: wm[s] - w1[s] for s in SETS_}
    in_fit = wmean(f, sel_fit, m) - wmean(f, sel_fit, 1.0)
    # 4~5월 직접 맞춘 오라클 (제자리 값)
    m_or = fit_m(f, sel_app)
    or_d = wmean(f, sel_app, m_or) - wmean(f, sel_app, 1.0)
    # 4월·5월 따로
    per = {}
    for mo in app_months:
        s2 = sel_app & (g["mo"] == mo)
        per[mo] = (wmean(f, s2, m) - wmean(f, s2, 1.0)) / M if s2.sum() else float("nan")
    return dict(m=m, fit_rows=int(sel_fit.sum()), fit_days=int(g["d"][sel_fit].nunique()), app_rows=int(sel_app.sum()), app_days=int(g["d"][sel_app].nunique()),
                dw=float(np.mean(list(dws.values()))), dw_s=dws, in_fit=in_fit, m_or=m_or, or_d=or_d, per=per, w_app=float(np.mean(list(w1.values()))))


print("\n=== L2 · 3월 저수요일 한낮으로 맞춘 m을 4~5월 저수요일 한낮에 적용 (ΔW = W(m) − W(1), 음수 = 개선, 백만 원) ===")
res2 = {}
for f, lab in (("fold3", "판정: fold3 2025-03 → 2025-04·05"), ("fold2", "참고: fold2 2024-03 → 2024-04·05")):
    for use_kt, kn in ((False, "기본"), (True, "gfs_kt 상위 1/3")):
        r = l2(f, 3, [4, 5], use_kt)
        res2[(f, use_kt)] = r
        if r is None:
            print(f"{lab} · {kn}: 행 없음"); continue
        print(f"{lab} · {kn}: m {r['m']:.2f} (3월 맞춤 {r['fit_days']}일·{r['fit_rows']}행, 3월 제자리 ΔW {r['in_fit'] / M:+.3f}) | 4~5월 {r['app_days']}일·{r['app_rows']}행, 적용 전 W {r['w_app'] / M:.3f}"
              f" → ΔW {r['dw'] / M:+.3f} (S1 {r['dw_s']['S1'] / M:+.3f}, S2 {r['dw_s']['S2'] / M:+.3f}; 4월 {r['per'][4]:+.3f}, 5월 {r['per'][5]:+.3f})"
              f" | 오라클(4~5월에 직접 맞춤) m {r['m_or']:.2f}, ΔW {r['or_d'] / M:+.3f}")
dw45 = res2[("fold3", False)]["dw"] / M if res2[("fold3", False)] else float("nan")

# ================= 발전소 단위
PRED = {}
for f in FOLDS_:
    per = []
    for s in SETS_:
        a = ensemble(load_saved(C13.STM_TAG, s, f), SETS[s])
        b = ensemble(load_saved(C13.CBM_TAG, s, f), SETS[s])
        assert a[["site_id", "ts"]].equals(b[["site_id", "ts"]]) and np.array_equal(a.energy.to_numpy(), b.energy.to_numpy())
        s_, tb, _ = par[f]
        fc = np.clip((0.5 * a.kwh.to_numpy() + 0.5 * b.kwh.to_numpy()) * (1.0 + s_ * (years(a.ts) - tb)), 0, None)
        x = a[["site_id", "ts", "energy"]].assign(fc=fc)
        gs = C13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)[:2]
        mine = x.assign(group=x.site_id.map(mirror)).groupby(["group", "ts"], as_index=False).fc.sum()
        mm = gs[0][["group", "ts"]].assign(ref=gs[1]).merge(mine, on=["group", "ts"], how="left", validate="one_to_one")
        assert float(np.abs(mm.ref - mm.fc).max()) < 1e-6
        per.append(x)
    assert per[0][["site_id", "ts"]].equals(per[1][["site_id", "ts"]])
    PRED[f] = per[0].assign(fc=(per[0].fc.to_numpy() + per[1].fc.to_numpy()) / 2)
print("\n[L3] 발전소 예측 묶음 합 = cv3_p13 묶음 예측 (4칸, 최대 차이 < 1e-6 kWh)")

print("\n=== L3-a · 봄(3~5월) 한낮 발전소 행 (실적 − 예측) ÷ 설비용량 중앙값 % · 설비용량 3등분 (소 = 작은 발전소) ===")
SP = {}
for f in ["fold2", "fold3"]:
    x = PRED[f].copy()
    x["d"] = tdate(x.ts)
    x["mo"] = x.d.dt.month
    x["h"] = x.ts.dt.hour
    x = x[x.mo.isin([3, 4, 5]) & x.h.isin(MID) & (x.d.dt.year == YEAR[f])].copy()
    x["cap"] = x.site_id.map(cap)
    x["r"] = (x.energy - x.fc) / x.cap * 100
    x["low"] = lowflag(x.d)
    sc = x.drop_duplicates("site_id").set_index("site_id").cap
    tier = pd.Series(pd.qcut(sc.rank(method="first"), 3, labels=["소", "중", "대"]), index=sc.index)
    x["tier"] = x.site_id.map(tier)
    SP[f] = x
rows = []
for f in ["fold2", "fold3"]:
    x = SP[f]
    for t in ["소", "중", "대", "전체"]:
        y = x if t == "전체" else x[x.tier == t]
        lo, wk = y[y.low], y[~y.low]
        rows.append({"봄": YEAR[f], "설비용량": t, "발전소": y.site_id.nunique(), "평일 행": len(wk), "저수요일 행": len(lo),
                     "평일 중앙값": round(med(wk.r.to_numpy()), 3), "저수요일 중앙값": round(med(lo.r.to_numpy()), 3),
                     "D(%p)": round(med(wk.r.to_numpy()) - med(lo.r.to_numpy()), 3)})
print(pd.DataFrame(rows).to_string(index=False))
cr = {f: SP[f].drop_duplicates("site_id").set_index("site_id").cap for f in SP}
print("설비용량 3등분 경계(kW, 발전소 순위 3등분의 각 칸 최대): " + "; ".join(
    f"{YEAR[f]} " + "/".join(f"{SP[f][SP[f].tier == t].cap.max():,.0f}" for t in ["소", "중", "대"]) for f in SP))

print("\n=== L3-b · 한낮(ts 11~15) 실적 합 < 예측 합의 20%인 발전소-일 비율 (봄, 그날 발전소 중앙 비율 ≥ T인 날만) ===")
for T in (0.7, 0.5, 0.9):
    rows = []
    for f in ["fold2", "fold3"]:
        x = SP[f]
        sd = x.groupby(["site_id", "d"], as_index=False).agg(A=("energy", "sum"), F=("fc", "sum"), low=("low", "first"))
        sd = sd[sd.F > 0].copy()
        sd["ratio"] = sd.A / sd.F
        dm = sd.groupby("d").ratio.median()
        ok = dm[dm >= T].index
        sd = sd[sd.d.isin(ok)]
        sd["flag"] = sd.ratio < 0.2
        for lab, want in (("평일", False), ("저수요일", True)):
            y = sd[sd.low == want]
            rows.append({"봄": YEAR[f], "구분": lab, "정상일 수": int(y.d.nunique()), "발전소-일": len(y), "20% 미만": int(y.flag.sum()),
                         "비율 %": round(y.flag.mean() * 100, 3) if len(y) else float("nan"),
                         "(참고) 전체 봄 일수": int(SP[f][SP[f].low == want].d.nunique())})
    print(f"-- T = {T}{' (주)' if T == 0.7 else ' (민감도)'}")
    print(pd.DataFrame(rows).to_string(index=False))

# ================= L4
print("\n=== L4 · 2025 봄 저수요일 한낮 묶음 행 과대예측 W 의 날짜 집중 (fold3, 두 세트 평균) ===")
g = G["fold3"]
mk = np.isin(g["hour"], MID) & np.isin(g["mo"], [3, 4, 5]) & (g["yr"] == 2025)
for lab, want in (("저수요일", True), ("(대조) 평일", False)):
    sel = mk & (g["low"] == want)
    ow = np.mean([g["wt"] * np.clip(FC[(s, "fold3")] - g["a"], 0, None) for s in SETS_], axis=0)
    ser = pd.Series(ow[sel]).groupby(g["d"][sel].to_numpy()).sum().sort_values(ascending=False, kind="stable")
    tot = float(ser.sum())
    n = len(ser)
    print(f"{lab}: {n}일, 과대예측 W {tot / M:.3f}M, 상위 3일 {ser.iloc[:3].sum() / tot * 100:.1f}%, 상위 5일 {ser.iloc[:5].sum() / tot * 100:.1f}%"
          f" (고르게 퍼졌다면 5일 {min(5, n) / n * 100:.1f}%, 3일 {min(3, n) / n * 100:.1f}%), 상위 5일 W 합 {ser.iloc[:5].sum() / M:.3f}M")

print("\n=== 판정 (결과 전 고정) ===")
cond1, cond2 = d3 >= 2.0, dw45 <= -0.5
print(f"L1 fold3 봄 D = {d3:+.3f}%p (≥ +2%p: {cond1}) | L2 4~5월 ΔW = {dw45:+.3f}M (≤ −0.5M: {cond2}) → "
      + ("저수요일 후보 진행" if cond1 and cond2 else "닫음"))
