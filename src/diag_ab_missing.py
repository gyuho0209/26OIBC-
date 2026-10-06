"""진단 (학습 없음): 예보 A·B 빈칸 비율 — A·B 전용 모델 실험(cv3_ab_split) 전에 확인.

    python src/diag_ab_missing.py

대상: 낮 시간(태양고도 > 0) 발전소-시각 행. 학습 구간 전체·fold별 검증 구간은 실적이 있는 행,
      평가 구간은 253곳 × 채점 시각 8,760개.
round 간 대체(pipeline.prep_station: round r 우선, 없으면 다른 round) 후, A↔B 대체(site_frame) 전 값으로 센다.
  A 기본 = WA_BASE, A 파생 = wa_cloud_lead1·day·fleet / B 기본 = WB_BASE, B 운량·파생 = wb_cloud, lead1·day·fleet.
평가 구간은 예보만 읽는다 (실적·실측 없음). 파일은 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import features as FE
from cv3 import FOLDS
from validators import expected_ts

A_CTX = ["wa_cloud_lead1", "wa_cloud_day", "wa_cloud_fleet"]
B_CTX = ["wb_cloud_lead1", "wb_cloud_day", "wb_cloud_fleet"]


def rates(base: pd.DataFrame, fc: dict, r: int, sites: pd.DataFrame) -> dict:
    A, B = fc[r]
    d = base.merge(sites[["site_id", "lat", "lon", "wa_station", "wb_station"]], on="site_id", how="left")
    elev, _, _ = FE.solar(pd.DatetimeIndex(d.ts), d.lat.to_numpy(), d.lon.to_numpy())
    d = d[elev > 0]
    d = d.merge(A[["wa_station", "ts"] + P.WA_BASE + A_CTX], on=["wa_station", "ts"], how="left")
    d = d.merge(B[["wb_station", "ts"] + P.WB_BASE + B_CTX], on=["wb_station", "ts"], how="left")
    a_any, a_all = d[P.WA_BASE].isna().any(axis=1), d[P.WA_BASE].isna().all(axis=1)
    a_fill = a_any | d[A_CTX].isna().any(axis=1)
    b_any, b_cloud = d[P.WB_BASE].isna().any(axis=1), d.wb_cloud.isna()
    b_ctx = b_cloud | d[B_CTX].isna().any(axis=1)
    return {"행": len(d), "A 기본 1개 이상 빈칸%": a_any.mean() * 100, "A 기본 전부 빈칸%": a_all.mean() * 100,
            "A 기본·파생(lead1·day·fleet) 빈칸%": a_fill.mean() * 100,
            "B 기본 1개 이상 빈칸%": b_any.mean() * 100, "B 운량 빈칸%": b_cloud.mean() * 100,
            "B 운량·파생 빈칸%": b_ctx.mean() * 100}


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    rows = []
    fc = P.load_forecasts("train")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    spans = [("학습 구간 전체", gen.ts.min(), gen.ts.max())] + [(f"{n} 검증 구간", s, e) for n, s, e in FOLDS]
    for label, s, e in spans:
        base = gen[(gen.ts >= s) & (gen.ts <= e)][["site_id", "ts"]]
        for r in P.ROUNDS:
            rows.append({"구간": label, "round 프레임": r, **rates(base, fc, r, sites)})
    del fc
    fte = P.load_forecasts("test")
    idx = expected_ts().as_unit("us")
    base = pd.MultiIndex.from_product([sites.site_id, idx], names=["site_id", "ts"]).to_frame(index=False)
    for r in P.ROUNDS:
        rows.append({"구간": "평가 구간 (253곳 × 8,760시각)", "round 프레임": r, **rates(base, fte, r, sites)})
    t = pd.DataFrame(rows).set_index(["구간", "round 프레임"])
    print(t.round(3).to_string())
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
