"""진단 (학습 없음): '전국 같은 방향' 날을 과대예측 날과 과소예측 날로 나눠 특징 보기.

    python src/cv3_seedsets.py              # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/diag_sameday_split.py

날짜 분류는 diag_distance_daytype 와 같음: 관측소별 그날 평균 오차(낮 시간·장애 제외, 설비용량 가중)의 부호가
한쪽으로 80% 이상 몰린 날 = 같은 방향. 그 쪽 부호가 +면 '과대', −면 '과소'. 나머지 = 지역별로 다름.
(1) 일수와 W(mirror) 비중  (2) 월별 일수
(3) 17시 예보 운량 구간별 일수: 대상일 10~15시 round 17 예보 운량(A·B 전 지점 평균, 없으면 round 10. D-1 17:00 발행),
    맑음 < 30 ≤ 구름 < 70 ≤ 흐림
(4) 하루 중 전체 발전소 합계 오차 |Σ(예측 − 실적)|가 가장 큰 시각 (낮 시간·장애 제외)별 일수
값은 S1·S2 평균 (세트별 분류가 다를 수 있어 소수 일수가 생김). 파일은 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from cv3_seedsets import SETS, FOLD_NAMES, ensemble
from diag_distance_daytype import day_W, SAME_DAY_SHARE

M = 1e6
TY = ["같은 방향·과대", "같은 방향·과소", "지역별로 다름"]
CLOUD_LAB = ["맑음(<30)", "구름(30~70)", "흐림(≥70)"]


def day_cloud() -> pd.Series:
    """대상일별 10~15시 round 17 예보 운량 (A·B 전 지점 평균, 없으면 round 10). D-1 17:00 발행 → 예측 시점에 알 수 있음."""
    cl = []
    for src, st, col in (("wa", "wa_station", "wa_cloud"), ("wb", "wb_station", "wb_cloud")):
        x = pd.read_parquet(f"{P.RAW}/train/forecast_{src}.parquet", columns=[st, "round", "ts", col])
        x = x[x.ts.dt.hour.between(10, 15)].assign(d=lambda v: P.target_date(v.ts))
        x = x.groupby(["d", "round"])[col].mean().unstack("round")
        cl.append(x[17].fillna(x[10]))
    return pd.concat(cl, axis=1).mean(axis=1)


def load_clean(s: str, f: str, bad: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(모든 행 앙상블 예측, 낮 시간·장애 제외 행)."""
    raw = ensemble(pd.read_parquet(f"{P.PROC}/cv3_seedpred_E4_{s}_{f}.parquet"), SETS[s])
    raw["ts"] = raw.ts.dt.as_unit("us")
    pv = raw.merge(bad, on=["site_id", "ts"], how="left")
    return raw, pv[pv["drop"].isna() & (pv.kwh > 0)].drop(columns="drop").copy()


def bad_rows() -> pd.DataFrame:
    gp = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude", "exclude_run"])
    gp["ts"] = gp.ts.dt.as_unit("us")
    return gp[gp.exclude | gp.exclude_run][["site_id", "ts"]].assign(drop=True)


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    cap, sta = sites.capacity_kw, sites.wa_station
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    bad = bad_rows()
    cbin = pd.cut(day_cloud(), [-1, 30, 70, 101], labels=CLOUD_LAB).astype(str)

    recs = []
    for s in ("S1", "S2"):
        for f in FOLD_NAMES:
            raw, pv = load_clean(s, f, bad)
            pv["d"] = P.target_date(pv.ts)
            pv["st"] = pv.site_id.map(sta)
            pv["cap"] = pv.site_id.map(cap)
            pv["ek"] = pv.kwh - pv.energy
            sd = pv.groupby(["d", "st"]).agg(ek=("ek", "sum"), cap=("cap", "sum"))
            m = sd.ek / sd.cap
            sg = np.sign(m[m != 0])
            pos = (sg > 0).groupby(level="d").mean()
            neg = (sg < 0).groupby(level="d").mean()
            same = np.maximum(pos, neg) >= SAME_DAY_SHARE
            typ = pd.Series(np.where(~same, TY[2], np.where(pos >= neg, TY[0], TY[1])), index=pos.index)
            hr = pv.groupby("ts").ek.sum().abs()
            peak = hr.groupby(P.target_date(hr.index.to_series()).to_numpy()).idxmax().map(lambda t: t.hour)
            d = pd.DataFrame({"W": day_W(raw, mirror, smp)}).join(typ.rename("유형"), how="left").fillna({"유형": "분류 불가"})
            d["월"] = [x.month for x in d.index]
            d["운량"] = cbin.reindex(d.index).to_numpy()
            d["최대오차시"] = peak.reindex(d.index).to_numpy()
            d["세트"], d["fold"] = s, f
            recs.append(d)
    D = pd.concat(recs)

    g = D.groupby(["세트", "fold", "유형"]).agg(일수=("W", "size"), W=("W", "sum")).reset_index()
    g["W 비중%"] = g.W / g.groupby(["세트", "fold"]).W.transform("sum") * 100
    t1 = g.groupby(["fold", "유형"])[["일수", "W", "W 비중%"]].mean().reindex([(f, t) for f in FOLD_NAMES for t in TY])
    t1["W"] /= M
    print("=== (1) 일수와 W(mirror) 비중, S1·S2 평균 (W 백만원) ===\n" + t1.round(1).to_string())
    print("S1·S2 간 일수 최대 차이:", g.pivot_table(index=["fold", "유형"], columns="세트", values="일수")
          .diff(axis=1).iloc[:, -1].abs().max())

    def dist(col, cols):
        x = D[D.유형.isin(TY[:2])].groupby(["세트", "fold", "유형", col]).size().unstack(col, fill_value=0)
        x = x.reindex(columns=cols, fill_value=0).groupby(["fold", "유형"]).mean()
        return x.reindex([(f, t) for f in FOLD_NAMES for t in TY[:2]])
    print("\n=== (2) 월별 일수 (같은 방향 날, S1·S2 평균) ===\n" + dist("월", list(range(1, 13))).round(1).to_string())
    print("\n=== (3) 17시 예보 운량 구간별 일수 (같은 방향 날, S1·S2 평균) ===\n" + dist("운량", CLOUD_LAB).round(1).to_string())
    x = dist("최대오차시", list(range(6, 20)))
    x = x.loc[:, (x > 0).any()]
    print("\n=== (4) 하루 중 전체 합계 오차가 가장 큰 시각별 일수 (같은 방향 날, S1·S2 평균) ===\n" + x.round(1).to_string())
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
