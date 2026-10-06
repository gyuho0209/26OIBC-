"""진단 (학습 없음): mirror 구성의 전제 확인 — 같은 A 예보 관측소(wa_station)를 쓰는 발전소끼리 E4 오차가 같은 방향으로 움직이는가.

    python src/cv3_seedsets.py              # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/diag_mirror_premise.py

오차 = (세트 안 시드 3개 중앙값 예측 − 실적) ÷ 설비용량 (이용률 기준).
낮 시간 = E4 예측 > 0인 행 (E4는 태양고도 ≤ 0이면 0). 장애 제외일(exclude·exclude_run) 행 제외.
발전소 쌍마다 공통 시각(10개 이상)에서 오차 상관계수와 부호 일치율(둘 다 0이 아닌 시각 중 부호가 같은 비율)을 구하고,
(a) 같은 관측소 쌍과 (b) 다른 관측소 쌍의 평균을 비교. 낮 전체와 11~15시를 따로.
판정 (실행 전에 고정, 세트·구간별): 세 fold 모두 (a) − (b) 상관 평균 차이 ≥ 0.1 → "전제 지지",
  세 fold 모두 < 0.05 → "전제 약함", 그 외 → "판단 보류".
한계: 같은 관측소 발전소는 지리적으로도 가까워 '같은 예보 효과'와 '거리 효과'를 구분하지 못한다.
출력만 하고 파일은 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from cv3_seedsets import SETS, FOLD_NAMES, ensemble

MIN_COMMON = 10


def pair_stats(E: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """E: ts × site 오차 (NaN = 없음). 쌍별 상관(공통 시각)과 부호 일치율. 공통 시각 < MIN_COMMON 이면 NaN."""
    X = E.to_numpy()
    M = ~np.isnan(X)
    Z = np.where(M, X, 0.0)
    Mf = M.astype(float)
    n = Mf.T @ Mf                                    # 쌍별 공통 시각 수
    sx = Z.T @ Mf                                    # [i, j] = 공통 시각에서 i의 합
    sxx = (Z * Z).T @ Mf
    sxy = Z.T @ Z
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sx.T / n
        vx = sxx - sx ** 2 / n
        corr = cov / np.sqrt(vx * vx.T)
        pos, neg = (Z > 0).astype(float), (Z < 0).astype(float)
        agree = (pos.T @ pos + neg.T @ neg) / ((pos + neg).T @ (pos + neg))
    corr[n < MIN_COMMON] = np.nan
    agree[n < MIN_COMMON] = np.nan
    return corr, agree


def verdict(d: pd.Series) -> str:
    if (d >= 0.1).all():
        return "전제 지지"
    if (d < 0.05).all():
        return "전제 약함"
    return "판단 보류"


def main() -> None:
    t0 = time.time()
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    gp = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude", "exclude_run"])
    gp["ts"] = gp.ts.dt.as_unit("us")
    bad = gp[gp.exclude | gp.exclude_run][["site_id", "ts"]].assign(drop=True)

    rows = []
    for s in ("S1", "S2"):
        for f in FOLD_NAMES:
            pv = ensemble(pd.read_parquet(f"{P.PROC}/cv3_seedpred_E4_{s}_{f}.parquet"), SETS[s])
            pv["ts"] = pv.ts.dt.as_unit("us")
            pv = pv.merge(bad, on=["site_id", "ts"], how="left")
            pv = pv[pv["drop"].isna() & (pv.kwh > 0)]
            pv["e"] = (pv.kwh - pv.energy) / pv.site_id.map(sites.capacity_kw)
            for win, m in (("낮 전체", slice(None)), ("11~15시", pv.ts.dt.hour.between(11, 15))):
                E = pv[m].pivot_table(index="ts", columns="site_id", values="e")
                st = sites.wa_station.reindex(E.columns).to_numpy()
                corr, agree = pair_stats(E)
                iu = np.triu_indices(len(st), 1)
                same = st[iu[0]] == st[iu[1]]
                c, a = corr[iu], agree[iu]
                rows.append({"세트": s, "fold": f, "구간": win, "발전소": len(st),
                             "같은 관측소 쌍": int(same.sum()), "다른 관측소 쌍": int((~same).sum()),
                             "상관(a) 같은": np.nanmean(c[same]), "상관(b) 다른": np.nanmean(c[~same]),
                             "상관 차이": np.nanmean(c[same]) - np.nanmean(c[~same]),
                             "부호일치(a)": np.nanmean(a[same]), "부호일치(b)": np.nanmean(a[~same])})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    print("\n판정 (세 fold 모두 차이 ≥ 0.1 → 지지 / 세 fold 모두 < 0.05 → 약함 / 그 외 보류):")
    for (s, w), g in t.groupby(["세트", "구간"], sort=False):
        print(f"  {s} {w}: fold별 차이 {g['상관 차이'].round(3).tolist()} → {verdict(g['상관 차이'])}")
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
