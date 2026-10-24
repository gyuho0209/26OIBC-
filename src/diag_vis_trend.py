"""진단 (학습 없음, 읽기 전용, 모델 예측 미사용): B 실측 시정(wb_vis) 3등분별 발전소 성능비(PR) 연간 기울기.
성능비 하락이 대기(연무) 쪽인지 보려는 것. 시정이 좋은 시각에도 같은 속도로 떨어지면 발전소 쪽 설명에 가깝다.

    python src/preprocess.py          # 선행: data/processed/generation.parquet
    python src/diag_vis_trend.py
    python src/diag_vis_trend.py --keep-broken   # (민감도) B 실측 깨짐 구간도 시정으로 사용

맑은 시각 = diag_pr_trend.clear_hours 그대로 (A 실측 운량 ≤ 10, 태양고도 ≥ 30°), 학습 구간 ts ≤ train_final.TRAIN_END,
  장애 표시(exclude_run) 행 제외 (diag_pr_trend 1·3·5와 같음).
시정 = 그 발전소 B 관측소(sites.wb_station) 실측 observed_wb.wb_vis (km, 같은 ts, 중복 키는 평균).
  B 실측 깨짐 구간 2021-06-01 ~ 2022-05-31(대상일 기준 아님, ts 기준)은 시정 없음으로 처리 (diag_pr_trend와 같은 이유).
  (확인) 깨짐 구간 여부별 B 실측 시정 ~ B 예보 시정(round 17, 같은 관측소·ts) 상관을 출력.
3등분 = 위 맑은 시각(시정 있는 행) 전체의 1/3·2/3 분위수 q1·q2로 낮음 ≤ q1 < 중간 ≤ q2 < 높음.
  값이 몰린 계단(16.1 km = 10마일 등)이 있어 등분 크기가 같지 않을 수 있음 → 행 수 출력.
기울기 = diag_pr_trend.slopes (분기 PR 중앙값 ~ 시간 + 분기 고정효과 OLS, %/년, 대상 = 8분기 이상 걸치고 유효 분기 6개 이상).
  분기 최소 맑은 시각: 등분·"시정 있는 전체"는 MIN_H_GRP(10, diag_pr_trend 3번 시각대별과 같음),
  (참고) "맑은 시각 전체(시정 무관)"는 MIN_H(20, diag_pr_trend 1번과 같음).
  요약 = 설비용량 가중 중앙값(diag_overpred.wmedian), 단순 중앙값, 음수 비율, 대상 발전소 수.
  같은 발전소 비교: 등분 기울기 − "시정 있는 전체" 기울기, 높음 − 낮음 (둘 다 있는 발전소의 중앙값).
참고: 등분별 연도·분기 구성(맑은 시각 비율), 연도별 시정 16.1 km(10마일 계단) 값 비율·16.1 km 초과 비율(측정 방식 변화 확인용). 판정 없음, experiment_log 기록 없음. 실측 기상은 진단에만 사용.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from train_final import TRAIN_END
from diag_pr_trend import clear_hours, quarterly, slopes, MIN_H, MIN_H_GRP
from diag_overpred import wmedian

BROKEN = (pd.Timestamp("2021-06-01 00:00", tz="Asia/Seoul"), pd.Timestamp("2022-06-01 00:00", tz="Asia/Seoul"))
BINS = ["낮음", "중간", "높음"]


def summ(s: pd.DataFrame, cap: pd.Series) -> dict:
    v = s.set_index("site_id")["OLS+계절"].dropna()
    return {"대상 발전소": len(v), "가중 중앙값 %/년": wmedian(v.to_numpy(), cap[v.index].to_numpy()) if len(v) else np.nan,
            "단순 중앙값 %/년": v.median(), "음수 비율 %": (v < 0).mean() * 100}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-broken", action="store_true", help="(민감도) B 실측 깨짐 구간 시정도 사용")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    x = clear_hours(sites)
    x = x[x.ts <= TRAIN_END]
    n_all = len(x)
    xc = x[~x.exclude_run].merge(sites[["site_id", "wb_station"]], on="site_id", how="left")

    ob = pd.read_parquet(f"{P.RAW}/train/observed_wb.parquet", columns=["wb_station", "ts", "wb_vis"])
    ob["ts"] = ob.ts.dt.as_unit("us")
    ob = ob.groupby(["wb_station", "ts"], as_index=False).wb_vis.mean()
    broken = (ob.ts >= BROKEN[0]) & (ob.ts < BROKEN[1])

    # ---- (확인) 깨짐 구간: 실측 시정 ~ 예보 시정(round 17) 상관
    fc = pd.read_parquet(f"{P.RAW}/train/forecast_wb.parquet", columns=["wb_station", "round", "ts", "wb_vis"])
    fc = fc[fc["round"] == 17].drop(columns="round")
    fc["ts"] = fc.ts.dt.as_unit("us")
    fc = fc.groupby(["wb_station", "ts"], as_index=False).wb_vis.mean()
    m = ob.merge(fc, on=["wb_station", "ts"], suffixes=("_obs", "_fc"))
    mb = (m.ts >= BROKEN[0]) & (m.ts < BROKEN[1])
    print("(확인) B 실측 시정 ~ B 예보 시정(round 17) 상관 (같은 관측소·ts, 행 수만 표시)")
    for lab, mm in (("깨짐 구간 2021-06~2022-05", m[mb]), ("그 밖", m[~mb])):
        print(f"  {lab}: {len(mm):,}행, 상관 {mm.wb_vis_obs.corr(mm.wb_vis_fc):.3f}")

    if a.keep_broken:
        print("\n[민감도] --keep-broken: 깨짐 구간 시정도 사용")
    else:
        ob = ob[~broken]
    xc = xc.merge(ob, on=["wb_station", "ts"], how="left")
    xv = xc[xc.wb_vis.notna()].copy()
    q1, q2 = xv.wb_vis.quantile([1 / 3, 2 / 3]).to_numpy()
    xv["bin"] = np.where(xv.wb_vis <= q1, BINS[0], np.where(xv.wb_vis <= q2, BINS[1], BINS[2]))
    print(f"\n맑은 시각(ts ≤ {TRAIN_END:%Y-%m-%d %H:%M}) {n_all:,}행 → 장애 표시 제외 {len(xc):,}행 → 시정 있음 {len(xv):,}행 "
          f"(깨짐 구간·결측으로 시정 없음 {len(xc) - len(xv):,}행)")
    print(f"3등분 경계 (km): q1 = {q1:.3f}, q2 = {q2:.3f} | 시정 분위수 (km): "
          + ", ".join(f"{p:.0%} {v:.2f}" for p, v in xv.wb_vis.quantile([0, .1, .5, .9, 1]).items()))

    # ---- 기울기
    rows, S = [], {}
    ref = slopes(quarterly(xc, MIN_H))
    rows.append({"구분": "(참고) 맑은 시각 전체, 시정 무관 (분기 최소 20)", "맑은 시각 행": len(xc), "시정 범위 km": "—", **summ(ref, cap)})
    S["전체"] = slopes(quarterly(xv, MIN_H_GRP))
    rows.append({"구분": "시정 있는 전체 (분기 최소 10)", "맑은 시각 행": len(xv),
                 "시정 범위 km": f"{xv.wb_vis.min():.1f}~{xv.wb_vis.max():.1f}", **summ(S["전체"], cap)})
    for b in BINS:
        d = xv[xv.bin == b]
        S[b] = slopes(quarterly(d, MIN_H_GRP))
        rows.append({"구분": f"시정 {b} (분기 최소 10)", "맑은 시각 행": len(d),
                     "시정 범위 km": f"{d.wb_vis.min():.1f}~{d.wb_vis.max():.1f}", **summ(S[b], cap)})
    print("\n=== 시정 3등분별 PR 연간 기울기 (OLS+계절, %/년) ===\n" + pd.DataFrame(rows).set_index("구분").round(3).to_string())

    pair = []
    for a, b in [(BINS[0], "전체"), (BINS[1], "전체"), (BINS[2], "전체"), (BINS[2], BINS[0])]:
        j = S[a][["site_id", "OLS+계절"]].merge(S[b][["site_id", "OLS+계절"]], on="site_id", suffixes=("_a", "_b"))
        dlt = j["OLS+계절_a"] - j["OLS+계절_b"]
        pair.append({"비교": f"{a} − {b}", "둘 다 있는 발전소": len(j), "차이 중앙값 %/년": dlt.median(),
                     "차이 가중 중앙값 %/년": wmedian(dlt.to_numpy(), cap[j.site_id].to_numpy()) if len(j) else np.nan})
    print("\n=== 같은 발전소 비교 ===\n" + pd.DataFrame(pair).set_index("비교").round(3).to_string())

    yr = pd.crosstab(xv.ts.dt.year, xv.bin, normalize="columns")[BINS] * 100
    qt = pd.crosstab(xv.qoy, xv.bin, normalize="columns")[BINS] * 100
    print("\n(참고) 등분별 연도 구성 (열 합 100%)\n" + yr.round(1).to_string())
    print("\n(참고) 등분별 분기 구성 (열 합 100%)\n" + qt.round(1).to_string())
    g = xv.groupby(xv.ts.dt.year).wb_vis
    yv = pd.DataFrame({"맑은 시각 행": g.size(), "16.1 km 값 비율 %": g.apply(lambda v: (v.round(1) == 16.1).mean() * 100),
                       "16.1 km 초과 비율 %": g.apply(lambda v: (v > 16.15).mean() * 100), "중앙값 km": g.median()})
    print("\n(참고) 연도별 시정 (맑은 시각)\n" + yv.round(2).to_string())


if __name__ == "__main__":
    main()
