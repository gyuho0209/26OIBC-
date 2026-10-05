"""11~15시 오차 분석 (보고 전용). cv3_tune.py 가 저장한 E4 fold별 예측 사용.

    python src/analyze_errors.py

오차 = 예측 − 실적 (+: 과대예측, −: 과소예측). 전체 발전소 합계 기준.
fold마다 가동 발전소 규모가 달라 '가동 설비용량 대비 %'로 정규화해 비교한다.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE

FOLDS = ["fold1", "fold2", "fold3"]
HOURS = [11, 12, 13, 14, 15]


def main() -> None:
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    smp = P.load_smp_train()
    rows = []
    for f in FOLDS:
        pv = pd.read_parquet(f"{P.PROC}/cv3_pred_E4_{f}.parquet")
        pv["cap"] = pv.site_id.map(sites.capacity_kw)
        g = pv.groupby("ts").agg(pred=("kwh", "sum"), act=("energy", "sum"), cap=("cap", "sum")).reset_index()
        g["fold"] = f
        rows.append(g)
    g = pd.concat(rows, ignore_index=True)
    g["hour"] = g.ts.dt.hour
    g["month"] = g.ts.dt.month
    g["err"] = g.pred - g.act
    g["err_pct"] = g.err / g.cap * 100
    g["W"] = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * g.err.abs()
    k3 = g[g.hour.isin(HOURS)]

    print("=== 1) 11~15시 × 월: 평균 오차 (가동 설비용량 대비 %, 3개 fold 합침. +과대 / −과소) ===")
    t = k3.pivot_table(index="hour", columns="month", values="err_pct", aggfunc="mean")
    t["전체"] = k3.groupby("hour").err_pct.mean()
    print(t.round(2).to_string())

    print("\n=== 2) 11~15시 × 월: 평균 절대오차 (%) ===")
    a = k3.assign(ae=k3.err_pct.abs()).pivot_table(index="hour", columns="month", values="ae", aggfunc="mean")
    a["전체"] = k3.err_pct.abs().groupby(k3.hour).mean()
    print(a.round(2).to_string())

    print("\n=== 3) 시각별 요약 (6~20시, 3개 fold 합침) ===")
    h = g[g.hour.between(6, 20)].groupby("hour").agg(
        평균오차pct=("err_pct", "mean"), 평균절대오차pct=("err_pct", lambda x: x.abs().mean()),
        과대예측비율=("err", lambda x: (x > 0).mean()), W합_백만=("W", lambda x: x.sum() / 1e6))
    h["편향비=평균/절대"] = h.평균오차pct / h.평균절대오차pct
    print(h.round(3).to_string())

    print("\n=== 4) fold별 11~15시 평균 오차 % (부호 일관성) ===")
    print(k3.pivot_table(index="fold", columns="hour", values="err_pct", aggfunc="mean").round(2).to_string())

    print("\n=== 5) 11~15시 W를 과대/과소 예측으로 나눈 비중 (fold별, %) ===")
    k3 = k3.assign(side=np.where(k3.err > 0, "과대", "과소"))
    s = k3.pivot_table(index="fold", columns="side", values="W", aggfunc="sum")
    print((s.div(s.sum(axis=1), axis=0) * 100).round(1).to_string())

    print("\n=== 6) 11~15시 월별 평균 오차 (fold3만, kWh, 현재 전체 규모 기준) ===")
    f3 = k3[k3.fold == "fold3"]
    print(f3.pivot_table(index="hour", columns="month", values="err", aggfunc="mean").round(0).to_string())


if __name__ == "__main__":
    main()
