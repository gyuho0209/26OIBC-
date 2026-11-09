"""읽기 전용 진단 K3: 비 온 뒤 경과일별 맑은 한낮 잔차 (P13+DG 저장 예측, 발전소 단위, S1·S2 평균). 집계만 출력, 파일 저장 없음.
정의 (결과 전 고정):
- 예측: 세트별 학생m·CatBoostm 시드 3개 발전소별 중앙값 → 0.5:0.5 → × (1 + s(t − t̄)) (par[f], cv3_dg.years), 0 미만 0. S1·S2 값 평균.
  확인: 세트별 발전소 예측을 mirror 묶음 합하면 cv3_p13.bundle_w_p13 예측과 같음(최대 차이 < 1e-6 kWh).
- 맑은 행: diag_pr_trend.clear_hours ([DG] 맑은 시각: 고도 ≥ 30°, A 실측 운량 ≤ 10, 청천 > 0) ∩ ts의 시 11~15 ∩ exclude_run 아님.
- 일강수: observed_wa wa_rain (공지: 그 1시간 양), (관측소, ts) 중복 평균, 0~200 mm 밖 NaN, 대상일(ts − 1h 날짜)별 합(유효값 있을 때만).
  비 온 날 = 일강수 ≥ 1 mm. 경과일 = 대상일 D − (그 관측소의 D 이하 마지막 비 온 날). 비 온 날이 앞에 없으면 제외(행 수 보고).
- 구간 0~1 / 2~3 / 4~7 / 8~14 / 15+. 잔차 = (실적 − 예측) ÷ 설비용량 × 100 (%), 중앙값.
- W 몫: 발전소 단위 0.1 × SMP × k × |예측 − 실적| 합(M)과 그 fold 전체 발전소 행 합 대비 %.
- 판정: fold2·3 모두 med(15+) − med(0~1) ≤ −2.0%p 이고, 가운데 3구간 중 2개 이상이 두 끝값 사이 → "실험 후보", 아니면 "닫음".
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
from diag_pr_trend import clear_hours
import cv3_p13 as C13

FOLDS_ = ["fold2", "fold3"]
BINS = [-0.5, 1.5, 3.5, 7.5, 14.5, np.inf]
LAB = ["0~1", "2~3", "4~7", "8~14", "15+"]
sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train(); smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)

# ---- 발전소 단위 P13+DG
PRED = {}
for f in FOLDS_:
    per = []
    for s in ["S1", "S2"]:
        a = ensemble(load_saved(C13.STM_TAG, s, f), SETS[s])
        b = ensemble(load_saved(C13.CBM_TAG, s, f), SETS[s])
        assert a[["site_id", "ts"]].equals(b[["site_id", "ts"]]) and np.array_equal(a.energy.to_numpy(), b.energy.to_numpy())
        s_, tb, _ = par[f]
        fc = np.clip((0.5 * a.kwh.to_numpy() + 0.5 * b.kwh.to_numpy()) * (1.0 + s_ * (years(a.ts) - tb)), 0, None)
        x = a[["site_id", "ts", "energy"]].assign(fc=fc)
        # 묶음 대조
        gs, gfc = C13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)[:2]
        mine = x.assign(group=x.site_id.map(mirror)).groupby(["group", "ts"], as_index=False).fc.sum()
        mm = gs[["group", "ts"]].assign(ref=gfc).merge(mine, on=["group", "ts"], how="left", validate="one_to_one")
        dmax = float(np.abs(mm.ref - mm.fc).max())
        if not dmax < 1e-6:
            sys.exit(f"[중단] 발전소 합 ≠ 묶음 예측 {s} {f} 최대 차이 {dmax}")
        per.append(x)
    assert per[0][["site_id", "ts"]].equals(per[1][["site_id", "ts"]])
    PRED[f] = per[0].assign(fc=(per[0].fc.to_numpy() + per[1].fc.to_numpy()) / 2)
print("[K3] 세트별 발전소 예측 묶음 합 = cv3_p13.bundle_w_p13 예측 (4칸, 최대 차이 < 1e-6 kWh)")

# ---- 일강수·경과일
ob = pd.read_parquet(f"{P.RAW}/train/observed_wa.parquet", columns=["wa_station", "ts", "wa_rain"])
ob["ts"] = ob.ts.dt.as_unit("us")
ob = ob.groupby(["wa_station", "ts"], as_index=False).wa_rain.mean()
v = ob.wa_rain.to_numpy(dtype="float64")
nbad = int((~np.isnan(v) & ((v < 0) | (v > 200))).sum())
ob.loc[(ob.wa_rain < 0) | (ob.wa_rain > 200), "wa_rain"] = np.nan
ob["d"] = (ob.ts - pd.Timedelta(hours=1)).dt.normalize().dt.tz_localize(None)
# 단위 점검: 하루 안에서 값이 계속 늘기만 하는(누적처럼 보이는) 비 온 관측소-날 비율
srt = ob.dropna(subset=["wa_rain"]).sort_values(["wa_station", "ts"])
pos = srt[srt.wa_rain > 0]
dd = srt.groupby(["wa_station", "d"]).wa_rain.agg(lambda z: bool((np.diff(z.to_numpy()) >= 0).all()) and (z > 0).sum() >= 3)
daily = ob.groupby(["wa_station", "d"]).wa_rain.sum(min_count=1).rename("rain").reset_index()
print(f"[K3] 실측 강수: 범위 밖 {nbad}행 → NaN, 관측소 {daily.wa_station.nunique()}곳, 관측소-날 {len(daily):,}, 일강수 있음 {daily.rain.notna().mean()*100:.1f}%, "
      f"비 온 날(≥1mm) {(daily.rain >= 1).mean()*100:.1f}%, 시간값>0 행 {len(pos):,}, '3시간 이상 비 오며 하루 안 단조 증가' 관측소-날 비율 {dd.mean()*100:.1f}%")
rainy = daily[daily.rain >= 1][["wa_station", "d"]].sort_values("d")

st = sites.set_index("site_id").wa_station
CL = clear_hours(sites)
CL = CL[CL.hour.isin(range(11, 16)) & ~CL.exclude_run.astype(bool)][["site_id", "ts"]]

def table(x: pd.DataFrame, tot_w: float) -> pd.DataFrame:
    g = x.groupby("bin", observed=False)
    t = pd.DataFrame({"행 수": g.size(), "잔차 중앙값 %": g.r.median(), "W 몫 M": g.w.sum() / 1e6})
    t["W 몫 %(fold 전체 대비)"] = t["W 몫 M"] * 1e6 / tot_w * 100
    return t

verdict = {}
for f in FOLDS_:
    x = PRED[f]
    x = x.assign(cap=x.site_id.map(cap))
    x["w"] = PENALTY_RATE * x.ts.map(smp).to_numpy() * k_of(x.ts) * np.abs(x.fc - x.energy)
    tot_w = float(x.w.sum())
    x = x.merge(CL, on=["site_id", "ts"], how="inner")
    x["r"] = (x.energy - x.fc) / x.cap * 100
    x["st"] = x.site_id.map(st)
    x["d"] = (x.ts - pd.Timedelta(hours=1)).dt.normalize().dt.tz_localize(None)
    x["d"] = x.d.astype("datetime64[ns]")
    x = x.sort_values("d")
    rr = rainy.rename(columns={"wa_station": "st", "d": "rd"})
    rr["rd"] = rr.rd.astype("datetime64[ns]")
    rr["d"] = rr.rd
    m = pd.merge_asof(x, rr.sort_values("d"), on="d", by="st", direction="backward")
    m["el"] = (m.d - m.rd).dt.days
    nmiss = int(m.el.isna().sum())
    m = m.dropna(subset=["el"])
    m["bin"] = pd.cut(m.el, BINS, labels=LAB)
    print(f"\n=== {f} 검증 · 맑은 ts 11~15 · P13+DG (S1·S2 평균) · 행 {len(m):,} (이전 비 온 날 없어 제외 {nmiss}) · fold 전체 발전소 W {tot_w/1e6:.3f}M ===")
    t = table(m, tot_w)
    print(t.round(3).to_string())
    med = t["잔차 중앙값 %"]
    diff = med["15+"] - med["0~1"]
    lo, hi = min(med["0~1"], med["15+"]), max(med["0~1"], med["15+"])
    inside = int(sum(lo <= med[k] <= hi for k in ["2~3", "4~7", "8~14"]))
    verdict[f] = (diff <= -2.0) and inside >= 2
    print(f"  15+ − 0~1 = {diff:+.3f}%p | 가운데 3구간 중 두 끝값 사이 {inside}개 | 조건 {'충족' if verdict[f] else '불충족'}")
    sp = m[m.d.dt.month.isin([3, 4, 5])]
    print(f"  (참고, 판정에 안 씀) 봄 3~5월 행 {len(sp):,}")
    print(table(sp, tot_w).round(3).to_string())
print(f"\n[K3 판정] {'실험 후보' if all(verdict.values()) else '닫음'} (fold2 {verdict['fold2']}, fold3 {verdict['fold3']})")
