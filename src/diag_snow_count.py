"""진단 (학습 없음): 눈 가설용 snow3 정의와 개수.

    python src/diag_snow_count.py

예보만 사용 (실측 기상은 평가 구간에 없음). 대상일 D의 snow3는 D−3 ~ D−1 대상일의 예보로 정한다
  (각 날 round 17, 없으면 round 10 → 최대 D−2 17:00 발행. leakcheck 기준 원천 시각 −1860분 ≤ 기준 −420분).
시각 단위 표시 (관측소 × 시각, B 관측소 우선):
  정의 a: wb_snow_prob ≥ 50
  정의 b: wb_temp ≤ 0 이면서 wb_precip_prob ≥ 50
  B 값이 없는 시각은 발전소의 A 관측소로 대체: wa_temp ≤ 0 이면서 wa_snow > 0
날짜 단위 (발전소 × 대상일): 그날 01~24시 중 한 시각이라도 표시 → 눈 날.
snow3(발전소, D) = D−3, D−2, D−1 중 하루라도 눈 날.
개수: 11~3월, 실적이 있는 발전소-일. 파일은 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from cv3 import FOLDS

WINTER = [11, 12, 1, 2, 3]
THRESH = 50


def best_round(path: str, st: str, cols: list[str]) -> pd.DataFrame:
    """(관측소, ts)별 round 17 값, 없으면 round 10 (셀 단위)."""
    f = pd.read_parquet(path, columns=[st, "round", "ts"] + cols)
    f["ts"] = f.ts.dt.as_unit("us")
    a = f[f["round"] == 17].set_index([st, "ts"])[cols]
    b = f[f["round"] == 10].set_index([st, "ts"])[cols]
    return a.combine_first(b)


def snow3_table(defn: str, sites: pd.DataFrame, part: str = "train") -> tuple[pd.DataFrame, dict]:
    """(대상일 × 발전소) bool snow3 표와 {A 대체 비율, 판단 불가 비율}."""
    B = best_round(f"{P.PROC}/forecast_wb_{part}.parquet", "wb_station", ["wb_temp", "wb_precip_prob", "wb_snow_prob"])
    A = best_round(f"{P.PROC}/forecast_wa_{part}.parquet", "wa_station", ["wa_temp", "wa_snow"])
    if defn == "a":
        fb = np.where(B.wb_snow_prob.isna(), np.nan, (B.wb_snow_prob >= THRESH).astype(float))
    elif defn == "b":
        fb = np.where(B.wb_temp.isna() | B.wb_precip_prob.isna(), np.nan,
                      ((B.wb_temp <= 0) & (B.wb_precip_prob >= THRESH)).astype(float))
    else:
        raise ValueError(defn)
    fa = np.where(A.wa_temp.isna() | A.wa_snow.isna(), np.nan, ((A.wa_temp <= 0) & (A.wa_snow > 0)).astype(float))
    ts = pd.DatetimeIndex(sorted(set(B.index.get_level_values(1)) | set(A.index.get_level_values(1))))
    FAs = pd.Series(fa, index=A.index).unstack(0).reindex(ts).reindex(columns=sites.wa_station).to_numpy()
    FBs = pd.Series(fb, index=B.index).unstack(0).reindex(ts).reindex(columns=sites.wb_station).to_numpy()
    H = np.where(np.isnan(FBs), FAs, FBs)                              # 시각별: B 있으면 B, 없으면 A
    stats = {"A 대체 비율%": (np.isnan(FBs) & ~np.isnan(FAs)).sum() / (~np.isnan(H)).sum() * 100,
             "판단 불가%": np.isnan(H).sum() / H.size * 100}
    day = pd.Index(P.target_date(pd.Series(ts)))
    D = pd.DataFrame(np.nan_to_num(H, nan=0.0), index=day, columns=sites.index).groupby(level=0).max()
    D.index = pd.to_datetime(D.index)
    D = D.asfreq("D", fill_value=0.0)
    snow3 = (D.shift(1) + D.shift(2) + D.shift(3)).fillna(0) > 0     # D−3~D−1만 (D 당일 제외)
    return snow3, stats


def fold_window(snow3: pd.DataFrame, start, end, months=WINTER) -> pd.DataFrame:
    d0, d1 = P.target_date(pd.Series([start]))[0], P.target_date(pd.Series([end]))[0]
    w = snow3.loc[str(d0):str(d1)]
    return w[w.index.month.isin(months)]


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    ids, cap = sites.index, sites.capacity_kw
    gen = pd.read_parquet(f"{P.RAW}/train/generation.parquet", columns=["site_id", "ts"])
    gen["d"] = P.target_date(gen.ts)
    present = gen.groupby(["d", "site_id"]).size().gt(0)
    rows = []
    for k in ("a", "b"):
        snow3, stats = snow3_table(k, sites)
        for name, start, end in FOLDS:
            win = fold_window(snow3, start, end)
            pres = present.reindex(pd.MultiIndex.from_product([win.index.date, ids]), fill_value=False) \
                          .to_numpy().reshape(len(win), len(ids))
            s3 = win.to_numpy() & pres
            capd = (s3 * cap.to_numpy()).sum(1) / np.maximum((pres * cap.to_numpy()).sum(1), 1)
            rows.append({"정의": k, "fold": name, "11~3월 날짜": len(win),
                         "snow3=1 날짜(발전소 1곳 이상)": int(s3.any(1).sum()),
                         "snow3=1 날짜(가동 용량 50% 이상)": int((capd >= 0.5).sum()),
                         "snow3=1 발전소-일": int(s3.sum()), "전체 발전소-일": int(pres.sum()),
                         "발전소-일 비중%": s3.sum() / max(pres.sum(), 1) * 100})
        print(f"정의 {k}: 시각별 판단 중 A 대체 사용 비율 {stats['A 대체 비율%']:.2f}%, "
              f"판단 불가(B·A 모두 없음) {stats['판단 불가%']:.2f}%")
    t = pd.DataFrame(rows).set_index(["정의", "fold"])
    print("\n=== snow3=1 개수 (11~3월, 실적 있는 발전소-일, D−3~D−1 예보) ===\n" + t.round(2).to_string())
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
