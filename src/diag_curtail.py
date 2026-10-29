"""진단 (학습 없음, 읽기 전용): [CUR] 봄 저수요일 한낮 과대예측 추세. 기준: 2026-10-29 실행 전 고정 (사용자 지시).

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet). 없으면 중단
    python src/diag_curtail.py

예측 = 저장된 E4 검증 예측. 세트 앙상블(시드 3개 중앙값, cv3_seedsets.ensemble)의 S1·S2 평균 (발전소 × 시각).
  먼저 세트별 mirror 묶음 W가 로그 cv3seed:E4:<세트>:<fold>와 1원 이내인지 확인 (다르면 중단).
봄 = ts의 월 3~5: fold1 → 2023년, fold2 → 2024년, fold3 → 2025년. 시각 = ts의 시 11~15.
묶음 = mirror (운영 구성). 묶음 실적·예측 = 그 시각 행이 있는 발전소의 합 (채점과 같음, 실적 = 저장 예측 파일의 energy).
묶음 설비용량 = 그 시각 묶음 가동 설비용량 = 행이 있는 발전소의 capacity_kw 합 ([BC]·cv3_bc.bundles와 같은 정의).
  가동 발전소가 fold1 106곳 → fold2 205곳 → fold3 253곳으로 달라, sites.csv 상수 합을 쓰면 연도 비교가 기울어진다.
잔차율 r = (묶음 실적 − 묶음 예측) ÷ 묶음 설비용량, (묶음, ts)마다. 음수 = 과대예측.
저수요일 = 대상일(ts − 1시간의 날짜)이 토·일이거나 holidays_kr.weekday_holidays()의 휴일. 평일 = 그 밖.
(1) 해마다 D = median(r | 평일) − median(r | 저수요일), G1·G2 행을 함께. 양수 = 저수요일에 더 과대예측.
(2) D를 맑은 시각만 / 전체로. 맑은 시각 = 그 (묶음, ts)에 행이 있는 묶음 발전소가 모두 [DG]와 같은 기준의 맑은 시각
    (diag_pr_trend.clear_hours: 그 발전소 A 관측소 실측 운량 ≤ 10, 태양고도 ≥ 30°)인 (묶음, ts).
    diag_residual_bias의 주 기준("묶음 전체 맑음")과 같다. 장애 표시 행은 빼지 않는다 (채점과 같음). 실측 운량은 진단에만 사용.
    표본 수(행 수)만 잔차 계산 전에 확인: 묶음 전체 맑음 행이 해·날 종류 칸마다 16~74개, 빈 칸 없음 → 이 기준 유지.
    (참고, 판정에 안 씀) 맑은 발전소만: (묶음, ts)마다 맑은 발전소만 합친 r = Σ(실적 − 예측) ÷ Σ 설비용량.
(3) 2025년 봄 저수요일 11~15시 (묶음, ts) 중 예측 > 실적인 행의 W = 0.10 × SMP(train/smp.csv) × k(=3) × (예측 − 실적)을
    대상일별로 합하고, 상위 3개 날짜의 합 ÷ 전체 합.
판정: (1) 2023 < 2024 < 2025 이고, (2) 세 해 모두 맑은 시각 D > 전체 D 이고, (3) < 50%이면 "실험 설계 검토".
  하나라도 아니면 "제외". 값을 계산할 수 없으면(행 없음) 그 조건은 충족하지 않은 것으로 본다.
함께 보고 (판정에 안 씀): 날 종류별 r 중앙값·행 수·날 수, 세트별(S1, S2) D, 2023·2024년의 (3).
  (해석 점검) 분모를 sites.csv capacity_kw의 mirror 묶음 합(상수, diag_hol과 같은 정의)으로 바꾼 전체 D.
출력은 집계만. 날짜 목록은 data/processed/diag_curtail_days.csv에만 저장. 결과: outputs/diag_curtail.csv.
experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, aggregate
from cv3 import FOLDS
from cv3_seedsets import SETS, ensemble, load_saved, pred_path
from rejudge_tiers import check_log
from diag_pr_trend import clear_hours
from holidays_kr import weekday_holidays

RUN_SETS = ["S1", "S2"]
YEAR = {"fold1": 2023, "fold2": 2024, "fold3": 2025}
SPRING, MID = [3, 4, 5], list(range(11, 16))
TOP, SHARE_MAX = 3, 0.5
HOL = list(weekday_holidays())
SUBSETS = ["전체", "맑은 시각", "(참고) 맑은 발전소만", "(해석 점검) 전체·상수 설비용량"]
MAIN = "S1·S2 평균"
OUT = f"{OUTD}/diag_curtail.csv"
OUT_DAYS = f"{P.PROC}/diag_curtail_days.csv"


def low_demand(ts: pd.Series) -> np.ndarray:
    """대상일(ts − 1시간의 날짜)이 토·일 또는 평일 휴일이면 True."""
    d = ts - pd.Timedelta(hours=1)
    return ((d.dt.weekday >= 5) | d.dt.date.isin(HOL)).to_numpy()


def bundle_frame(x: pd.DataFrame, kwh: np.ndarray, gcap: pd.Series) -> pd.DataFrame:
    """발전소 × 시각 → (묶음, ts): 실적·예측·가동 설비용량 합, 묶음 전체 맑음, 맑은 발전소만의 합, r, 날 종류.
    gcap = 묶음별 sites.csv 설비용량 합 (해석 점검용 상수 분모)."""
    c = x.clear.to_numpy()
    y = x.assign(fc=kwh, a_c=np.where(c, x.energy, 0.0), f_c=np.where(c, kwh, 0.0), cap_c=np.where(c, x.cap, 0.0))
    g = y.groupby(["group", "ts"], as_index=False).agg(
        actual=("energy", "sum"), forecast=("fc", "sum"), cap=("cap", "sum"), all_clear=("clear", "all"),
        a_c=("a_c", "sum"), f_c=("f_c", "sum"), cap_c=("cap_c", "sum"))
    g["r"] = (g.actual - g.forecast) / g.cap
    g["r_c"] = (g.a_c - g.f_c) / g.cap_c.where(g.cap_c > 0)
    g["r_k"] = (g.actual - g.forecast) / g.group.map(gcap)
    g["low"] = low_demand(g.ts)
    g["d"] = P.target_date(g.ts)
    return g


def d_stats(g: pd.DataFrame) -> list[dict]:
    """구분(전체·맑은 시각·맑은 발전소만)별 평일·저수요일 r 중앙값과 D = 평일 − 저수요일."""
    out = []
    for sub in SUBSETS:
        if sub == "전체":
            m, r = np.ones(len(g), bool), g.r.to_numpy()
        elif sub == "맑은 시각":
            m, r = g.all_clear.to_numpy(), g.r.to_numpy()
        elif sub == "(참고) 맑은 발전소만":
            m, r = g.cap_c.to_numpy() > 0, g.r_c.to_numpy()
        else:
            m, r = np.ones(len(g), bool), g.r_k.to_numpy()
        row = {"구분": sub}
        for lab, t in (("평일", ~g.low.to_numpy()), ("저수요일", g.low.to_numpy())):
            k = m & t
            row[f"r_{lab}"] = float(np.median(r[k])) if k.any() else np.nan
            row[f"n_{lab}"] = int(k.sum())
            row[f"days_{lab}"] = int(g.d[k].nunique())
        row["D"] = row["r_평일"] - row["r_저수요일"]
        out.append(row)
    return out


def over_w(g: pd.DataFrame, smp: pd.Series) -> pd.Series:
    """저수요일 (묶음, ts) 중 예측 > 실적인 행의 W(원)를 대상일별로 합 (큰 순서). 과대예측이 없는 날은 0."""
    x = g[g.low]
    w = PENALTY_RATE * x.ts.map(smp).to_numpy() * k_of(x.ts) * np.clip((x.forecast - x.actual).to_numpy(), 0, None)
    return pd.Series(w).groupby(x.d.to_numpy()).sum().sort_values(ascending=False, kind="stable")


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 220)
    miss = [pred_path("E4", s, f) for s in RUN_SETS for f in YEAR if not os.path.exists(pred_path("E4", s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 E4 예측 없음 (학습하지 않음): {miss}")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    gcap = cap.groupby(mirror.reindex(cap.index)).sum()
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    xc = clear_hours(sites)
    xc = xc[xc.ts.dt.month.isin(SPRING) & xc.hour.isin(MID)]
    ck = pd.MultiIndex.from_frame(xc[["site_id", "ts"]])
    print(f"맑은 시각 표 (봄 11~15시, 전 기간) {len(ck):,}행 | {time.time() - t0:.0f}초", flush=True)

    rows, top, days_out = [], [], []
    for name, _, _ in FOLDS:
        yr = YEAR[name]
        ens = {}
        for st in RUN_SETS:
            ens[st] = ensemble(load_saved("E4", st, name), SETS[st])
            w = settle(aggregate(ens[st], mirror), smp_df)["W"]
            exp = f"cv3seed:E4:{st}:{name}"
            check_log({0: w}, {0: exp}, log, f"E4 {st}")
            print(f"{name} [{st}] E4 W {w / 1e6:.6f}M = 로그 {exp} (1원 이내)", flush=True)
        base = ens["S1"][["site_id", "ts", "energy"]]
        assert base.equals(ens["S2"][["site_id", "ts", "energy"]]), "S1·S2 저장 예측의 행·실적이 다름"
        sel = (base.ts.dt.month.isin(SPRING) & base.ts.dt.hour.isin(MID)).to_numpy()
        x = base[sel].reset_index(drop=True)
        assert set(x.ts.dt.year) == {yr}, (name, sorted(set(x.ts.dt.year)))
        x["group"], x["cap"] = x.site_id.map(mirror), x.site_id.map(cap)
        x["clear"] = pd.MultiIndex.from_frame(x[["site_id", "ts"]]).isin(ck)
        k1, k2 = ens["S1"].kwh.to_numpy()[sel], ens["S2"].kwh.to_numpy()[sel]
        for pn, kwh in ((MAIN, (k1 + k2) / 2), ("S1", k1), ("S2", k2)):
            g = bundle_frame(x, kwh, gcap)
            for r in d_stats(g):
                rows.append({"예측": pn, "연도": yr, **r})
            if pn != MAIN:
                continue
            ow = over_w(g, smp)
            tot = float(ow.sum())
            top.append({"연도": yr, "저수요일 수": len(ow), "과대예측 W 합": tot, f"상위 {TOP}일 W 합": float(ow.iloc[:TOP].sum()),
                        f"상위 {TOP}일 비중": float(ow.iloc[:TOP].sum() / tot) if tot > 0 else np.nan,
                        "과대예측 W > 0인 날 수": int((ow > 0).sum()),
                        "발전소 수": int(x.site_id.nunique()), "가동 설비용량 중앙값 kW": float(g.cap.median())})
            days_out.append(pd.DataFrame({"연도": yr, "date": ow.index, "W_over": ow.to_numpy(),
                                          "rank": np.arange(1, len(ow) + 1)}))
        print(f"  {name} 봄 {len(x):,}행 계산 | {time.time() - t0:.0f}초", flush=True)

    T = pd.DataFrame(rows)
    TP = pd.DataFrame(top)
    pd.concat(days_out, ignore_index=True).to_csv(OUT_DAYS, index=False, encoding="utf-8-sig")
    pd.concat([T, TP.assign(예측=MAIN, 구분="(3) 저수요일 과대예측 W")], ignore_index=True).to_csv(
        OUT, index=False, encoding="utf-8-sig")

    pct = T.copy()
    for c in ("r_평일", "r_저수요일", "D"):
        pct[c] = pct[c] * 100
    show = pct[pct.예측 == MAIN].set_index(["구분", "연도"])[
        ["r_평일", "r_저수요일", "D", "n_평일", "n_저수요일", "days_평일", "days_저수요일"]]
    print(f"\n=== (1)(2) 봄 11~15시 잔차율 중앙값 (%, (실적 − 예측) ÷ 가동 설비용량, {MAIN}) ===\n"
          + show.round(3).to_string())
    print("\n(세트별 D, %p)\n" + pct.pivot_table(index=["구분", "연도"], columns="예측", values="D", sort=False)
          [[MAIN, "S1", "S2"]].round(3).to_string())
    print(f"\n=== (3) 봄 저수요일 11~15시 과대예측 W (원, {MAIN}) ===\n" + TP.set_index("연도").round(4).to_string())

    m = T[T.예측 == MAIN].set_index(["구분", "연도"]).D
    yrs = sorted(YEAR.values())
    d_all = [m[("전체", y)] for y in yrs]
    d_clr = [m[("맑은 시각", y)] for y in yrs]
    share = float(TP.set_index("연도").loc[2025, f"상위 {TOP}일 비중"])
    c1 = bool(d_all[0] < d_all[1] < d_all[2])        # NaN이면 False
    c2 = bool(all(c > a for c, a in zip(d_clr, d_all)))
    c3 = bool(share < SHARE_MAX)
    verdict = "실험 설계 검토" if (c1 and c2 and c3) else "제외"
    print("\n=== 판정 ===")
    print(f"(1) 전체 D 2023 {d_all[0] * 100:+.3f} → 2024 {d_all[1] * 100:+.3f} → 2025 {d_all[2] * 100:+.3f} %p : "
          f"{'충족' if c1 else '불충족'} (2023 < 2024 < 2025)")
    print("(2) 맑은 시각 D > 전체 D: " + ", ".join(f"{y} {c * 100:+.3f} vs {a * 100:+.3f}" for y, c, a in zip(yrs, d_clr, d_all))
          + f" : {'충족' if c2 else '불충족'} (세 해 모두)")
    print(f"(3) 2025년 상위 {TOP}일 비중 {share * 100:.1f}% : {'충족' if c3 else '불충족'} (< {SHARE_MAX * 100:.0f}%)")
    print(f"판정: {verdict}")
    print(f"\n저장: {OUT} (집계) | 날짜 목록: {OUT_DAYS} | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
