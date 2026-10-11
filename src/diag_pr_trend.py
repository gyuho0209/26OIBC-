"""진단 (학습 없음, 읽기 전용, 모델 예측 미사용): 발전소 성능비(PR) 추세 — 과대예측 증가가 발전소 쪽(성능 저하)인지 확인.

    python src/preprocess.py          # 선행: data/processed/generation.parquet (음수 energy 0 처리, exclude_run 표시)
    python src/diag_pr_trend.py

PR = 실적(kWh) ÷ (설비용량(kW) × ghi_cs ÷ 1000). ghi_cs = pipeline.ghi_clear_hourly (Haurwitz 청천 GHI, 우측닫힘 1시간 평균).
  수평면 청천일사 기준이라 PR 절대값은 의미가 없고 같은 발전소 안의 추세만 본다.
맑은 시각 = 그 발전소 A 관측소(sites.wa_station) 실측 운량(observed_wa.wa_cloud, 같은 ts) ≤ 10 이고
  태양고도(features.solar, 구간 중앙) ≥ 30°. 실측 기상은 이 진단에만 사용 (피처·학습 미사용, R5).
  B 실측은 2021-06~2022-05가 깨져 있어 쓰지 않음. 실측 중복 키는 평균.
장애 표시(exclude_run: 맑은 날 종일 0 ∪ 연속 종일 0) 행은 1·2·3·5에서 뺀다. 4는 뺀 것과 넣은 것 둘 다.
1. 발전소×분기(달력) PR 중앙값 (맑은 시각 MIN_H개 이상인 분기만 유효) → 발전소별 연간 기울기 (%/년).
   기울기 = 분기 중앙값 ~ 시간(년) + 분기(1~4) 고정효과 OLS의 시간 계수 ÷ 그 발전소 분기 중앙값 평균 × 100.
   분기 고정효과는 수평면 기준 PR의 계절 변동이 기울기에 섞이지 않게 넣음.
   대상 = 첫·마지막 유효 분기가 8분기(2년) 이상에 걸치고 유효 분기 6개 이상인 발전소.
   (참고) YoY = 같은 분기(1~4) 연속 연도 쌍의 변화율 중앙값, 단순 OLS = 분기 고정효과 없는 기울기.
2. 가동 시작 시기(첫 발전 기록)별: fold1 시작 전(< 2022-06-01 01:00) / fold1 (~ 2023-05-31) / 이후.
3. 시각대별: ts 시 9~10 / 12~13 / 15~16 만으로 1번 반복 (분기 최소 맑은 시각 MIN_H_GRP개).
   남중이 약 12시 30분(경도 약 128°)이라 9~10시(구간 중앙 8:30·9:30)와 남중 기준 대칭은 16~17시(15:30·16:30) → 참고로 추가.
4. 고장형 손실: PR < 그 발전소 같은 분기 PR 중앙값의 50%인 맑은 시각 비율, 연도별.
   분기 중앙값은 장애 표시 행을 뺀 맑은 시각으로 계산 (유효 분기만). 전체 발전소 / fold1 시작 전 가동 발전소.
   (참고) 2025년은 1~5월뿐이라 계절 구성이 다름 → 모든 연도에 있는 4·5월만으로 본 비율도 냄.
5. 기온: observed_wa.wa_temp. 발전소×분기마다 맑은 시각 기온 중앙값 이하 시각만으로 1번 반복
   (분기 최소 맑은 시각 MIN_H ÷ 2). 같은 발전소끼리 1번과의 차이도 냄.
판정 없음. 결과: outputs/diag_pr_trend.csv (요약), outputs/diag_pr_trend_sites.csv (발전소별 기울기).
experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import features as FT
from validate import OUTD
from cv3 import FOLDS

CLOUD_MAX, ELEV_MIN = 10.0, 30.0
MIN_H, MIN_H_GRP = 20, 10
SPAN_Q, MIN_Q = 8, 6
FAULT = 0.5
HOUR_GRP = {"9~10시": [9, 10], "12~13시": [12, 13], "15~16시": [15, 16], "(참고) 16~17시": [16, 17]}
SPRING = [4, 5]                                # 4 참고: 모든 연도(2021~2025)에 있는 달
OUT, OUT_SITES = f"{OUTD}/diag_pr_trend.csv", f"{OUTD}/diag_pr_trend_sites.csv"
COH = ["fold1 시작 전", "fold1", "이후"]


def clear_hours(sites: pd.DataFrame) -> pd.DataFrame:
    """맑은 시각 행: [site_id, ts, energy, exclude_run, cap, pr, temp, year, qi(분기 일련번호), qoy(1~4), hour]."""
    g = pd.read_parquet(f"{P.PROC}/generation.parquet")
    g["ts"] = g.ts.dt.as_unit("us")
    g = g.merge(sites[["site_id", "capacity_kw", "lat", "lon", "wa_station"]], on="site_id", how="left")
    ts = pd.DatetimeIndex(g.ts)
    elev, _, _ = FT.solar(ts, g.lat.to_numpy(), g.lon.to_numpy())
    g = g[elev >= ELEV_MIN].reset_index(drop=True)
    ob = pd.read_parquet(f"{P.RAW}/train/observed_wa.parquet", columns=["wa_station", "ts", "wa_cloud", "wa_temp"])
    ob["ts"] = ob.ts.dt.as_unit("us")
    ob = ob.groupby(["wa_station", "ts"], as_index=False)[["wa_cloud", "wa_temp"]].mean()
    g = g.merge(ob, on=["wa_station", "ts"], how="left")
    g = g[g.wa_cloud <= CLOUD_MAX].reset_index(drop=True)
    ghi = P.ghi_clear_hourly(pd.DatetimeIndex(g.ts), g.lat.to_numpy(), g.lon.to_numpy())
    g = g[ghi > 0].reset_index(drop=True)
    ghi = ghi[ghi > 0]
    g["cap"] = g.capacity_kw
    g["pr"] = g.energy / (g.cap * ghi / 1000.0)
    g["temp"] = g.wa_temp
    g["year"] = g.ts.dt.year
    g["qoy"] = g.ts.dt.quarter
    g["qi"] = g.year * 4 + g.qoy - 1
    g["hour"] = g.ts.dt.hour
    return g[["site_id", "ts", "energy", "exclude_run", "cap", "pr", "temp", "year", "qi", "qoy", "hour"]]


def quarterly(x: pd.DataFrame, min_h: int) -> pd.DataFrame:
    """발전소×분기 PR 중앙값 (맑은 시각 min_h개 이상)."""
    q = x.groupby(["site_id", "qi", "qoy"]).pr.agg(["median", "size"]).reset_index()
    return q[q["size"] >= min_h].rename(columns={"median": "pr", "size": "n"})


def ols_season(d: pd.DataFrame) -> float:
    """한 발전소 분기 중앙값 d[qi, qoy, pr] (qi 순) → 분기 고정효과 OLS 시간 계수 ÷ 분기 중앙값 평균 × 100 (%/년)."""
    t = d.qi.to_numpy() / 4.0
    y = d.pr.to_numpy()
    dm = pd.get_dummies(d.qoy, drop_first=True).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(d)), t, dm])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1] / y.mean() * 100)


def slopes(q: pd.DataFrame) -> pd.DataFrame:
    """발전소별 기울기 (%/년): OLS+분기 고정효과(주), YoY 중앙값, 단순 OLS. 대상 조건 밖이면 행 없음."""
    rows = []
    for sid, d in q.groupby("site_id"):
        d = d.sort_values("qi")
        if d.qi.iloc[-1] - d.qi.iloc[0] + 1 < SPAN_Q or len(d) < MIN_Q:
            continue
        t = d.qi.to_numpy() / 4.0
        y = d.pr.to_numpy()
        mu = y.mean()
        yoy = []
        for _, e in d.groupby("qoy"):
            e = e.sort_values("qi")
            pr, yr = e.pr.to_numpy(), (e.qi.to_numpy() // 4)
            yoy += [pr[i + 1] / pr[i] - 1 for i in range(len(e) - 1) if yr[i + 1] - yr[i] == 1 and pr[i] > 0]
        rows.append({"site_id": sid, "분기 수": len(d), "OLS+계절": ols_season(d),
                     "YoY": np.median(yoy) * 100 if yoy else np.nan,
                     "단순 OLS": np.polyfit(t, y, 1)[0] / mu * 100})
    return pd.DataFrame(rows)


def dist(v: pd.Series) -> dict:
    v = v.dropna()
    return {"발전소 수": len(v), "중앙값": v.median(), "25%": v.quantile(0.25), "75%": v.quantile(0.75),
            "음수 비율%": (v < 0).mean() * 100}


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 160)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    first = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts"]).groupby("site_id").ts.min()
    f1s, f1e = FOLDS[0][1], FOLDS[0][2]
    coh = pd.Series(np.where(first < f1s, COH[0], np.where(first <= f1e, COH[1], COH[2])), index=first.index)
    x = clear_hours(sites)
    xc = x[~x.exclude_run]
    print(f"맑은 시각 {len(x):,}행 (장애 표시 {int(x.exclude_run.sum()):,}행 포함), 발전소 {x.site_id.nunique()}곳 | "
          f"{time.time() - t0:.0f}초", flush=True)

    S, SUM = [], []

    def add(item, lvl, d):
        for k, v in d.items():
            SUM.append({"항목": item, "구분": lvl, "지표": k, "값": float(v)})

    # ---- 1·2. 전체 시각
    q_all = quarterly(xc, MIN_H)
    s_all = slopes(q_all).assign(대상="전체")
    S.append(s_all)
    for m in ("OLS+계절", "YoY", "단순 OLS"):
        add("1 기울기 분포(%/년)", m, dist(s_all[m]))
    s_all["시작 시기"] = s_all.site_id.map(coh)
    for c in COH:
        add("2 시작 시기별 (OLS+계절)", c, dist(s_all.loc[s_all["시작 시기"] == c, "OLS+계절"]))
        add("2 시작 시기별 (YoY)", c, dist(s_all.loc[s_all["시작 시기"] == c, "YoY"]))

    # ---- 3. 시각대별
    for name, hrs in HOUR_GRP.items():
        sg = slopes(quarterly(xc[xc.hour.isin(hrs)], MIN_H_GRP)).assign(대상=name)
        S.append(sg)
        add("3 시각대별 (OLS+계절)", name, dist(sg["OLS+계절"]))
        add("3 시각대별 (YoY)", name, dist(sg["YoY"]))
        both = sg.merge(s_all[["site_id", "OLS+계절"]], on="site_id", suffixes=("", "_전체"))
        add("3 시각대별 (OLS+계절)", f"{name} − 전체 (같은 발전소)",
            {"발전소 수": len(both), "차이 중앙값": (both["OLS+계절"] - both["OLS+계절_전체"]).median()})

    # ---- 4. 고장형 손실
    ref = q_all.set_index(["site_id", "qi"]).pr.rename("ref")
    old = set(coh[coh == COH[0]].index)
    for lab, xx in (("장애 표시 포함", x), ("장애 표시 제외", xc)):
        z = xx.join(ref, on=["site_id", "qi"], how="inner")
        z["fault"] = z.pr < FAULT * z.ref
        for grp, zz in (("전체 발전소", z), ("fold1 시작 전 가동", z[z.site_id.isin(old)]),
                        ("(참고) 4·5월만 전체", z[z.ts.dt.month.isin(SPRING)])):
            for yr, v in zz.groupby("year").fault.agg(["mean", "size"]).iterrows():
                SUM.append({"항목": "4 고장형 손실", "구분": f"{lab}|{grp}|{yr}", "지표": "비율%", "값": v["mean"] * 100})
                SUM.append({"항목": "4 고장형 손실", "구분": f"{lab}|{grp}|{yr}", "지표": "맑은 시각 수", "값": v["size"]})

    # ---- 5. 기온 하위 1/2
    if xc.temp.notna().any():
        med_t = xc.groupby(["site_id", "qi"]).temp.transform("median")
        st = slopes(quarterly(xc[xc.temp <= med_t], MIN_H // 2)).assign(대상="기온 하위 1/2")
        S.append(st)
        add("5 기온 하위 1/2", "OLS+계절", dist(st["OLS+계절"]))
        add("5 기온 하위 1/2", "YoY", dist(st["YoY"]))
        both = st.merge(s_all[["site_id", "OLS+계절", "YoY"]], on="site_id", suffixes=("", "_전체"))
        add("5 기온 하위 1/2", "− 전체 (같은 발전소)",
            {"발전소 수": len(both), "OLS+계절 차이 중앙값": (both["OLS+계절"] - both["OLS+계절_전체"]).median(),
             "YoY 차이 중앙값": (both["YoY"] - both["YoY_전체"]).median()})
        add("5 기온 하위 1/2", "맑은 시각 기온", {"전체 중앙값": xc.temp.median(),
                                           "하위 1/2 중앙값": xc.temp[xc.temp <= med_t].median()})

    sites_out = pd.concat(S, ignore_index=True)
    sites_out["시작 시기"] = sites_out.site_id.map(coh)
    sites_out.to_csv(OUT_SITES, index=False, encoding="utf-8-sig")
    D = pd.DataFrame(SUM)
    D.to_csv(OUT, index=False, encoding="utf-8-sig")

    def tab(item, cols=None, nd=2):
        t = D[D.항목 == item].pivot_table(index="구분", columns="지표", values="값", sort=False)
        if cols:
            t = t[[c for c in cols if c in t.columns]]
        return t.round(nd).to_string()

    dc = ["발전소 수", "중앙값", "25%", "75%", "음수 비율%"]
    n_q = q_all.groupby("site_id").size()
    print(f"\n유효 분기(맑은 시각 {MIN_H}개 이상) 발전소당 중앙값 {n_q.median():.0f}개, "
          f"분기당 맑은 시각 중앙값 {q_all.n.median():.0f}개")
    print("\n=== 1. 발전소별 PR 연간 기울기 분포 (%/년, 장애 표시 제외) ===\n" + tab("1 기울기 분포(%/년)", dc))
    print("\n=== 2. 가동 시작 시기별 (OLS+계절) ===\n" + tab("2 시작 시기별 (OLS+계절)", dc))
    print("\n(참고) YoY\n" + tab("2 시작 시기별 (YoY)", dc))
    print("\n=== 3. 시각대별 (OLS+계절) ===\n" + tab("3 시각대별 (OLS+계절)", dc + ["차이 중앙값"]))
    print("\n(참고) YoY\n" + tab("3 시각대별 (YoY)", dc))
    f4 = D[D.항목 == "4 고장형 손실"].copy()
    f4[["변형", "집단", "연도"]] = f4.구분.str.split("|", expand=True)
    t4 = f4.pivot_table(index="연도", columns=["변형", "집단", "지표"], values="값", sort=False)
    print("\n=== 4. 고장형 손실: PR < 분기 중앙값×0.5 인 맑은 시각 비율 (%) ===")
    for lab in ("장애 표시 포함", "장애 표시 제외"):
        t = t4[lab].xs("비율%", axis=1, level="지표").round(2)
        t["맑은 시각 수(전체)"] = t4[lab]["전체 발전소"]["맑은 시각 수"].astype(int)
        print(f"[{lab}]\n" + t.to_string())
    if (D.항목 == "5 기온 하위 1/2").any():
        print("\n=== 5. 기온 하위 1/2 시각만 (발전소×분기별 기온 중앙값 이하) ===\n"
              + tab("5 기온 하위 1/2", dc + ["OLS+계절 차이 중앙값", "YoY 차이 중앙값", "전체 중앙값", "하위 1/2 중앙값"]))
    else:
        print("\n5. 실측 기온 값 없음 → 생략")
    print(f"\n저장: {OUT} ({len(D)}행), {OUT_SITES} ({len(sites_out)}행) | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
