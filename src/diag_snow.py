"""진단 (학습 없음): 눈 가설 — 최근 3일 안에 눈 예보가 있던 발전소-일(snow3=1)에서 E4가 과대예측하는가.

    python src/cv3_seedsets.py      # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/diag_snow.py

snow3: diag_snow_count.snow3_table 정의 a (wb_snow_prob ≥ 50, B 없으면 wa_temp ≤ 0 & wa_snow > 0),
       D−3 ~ D−1 대상일 예보만 (최대 D−2 17:00 발행).
대상: 11~3월 11~15시. 편향(%) = Σ(예측 − 실적) ÷ Σ설비용량 × 100. E4 S1·S2 세트 앙상블의 평균.
판정용은 장애 제외 행(exclude·exclude_run) '포함', 뺀 결과는 참고.
판정 (실행 전에 고정): 표본 조건 = fold마다 snow3=1 발전소-일 ≥ 300 그리고 snow3=1 날짜(발전소 1곳 이상) ≥ 20.
  표본 조건을 세 fold 모두 만족하고 편향 차이(snow3=1 − snow3=0)가 세 fold 모두 +3%p 이상 → "지지",
  +1%p 미만인 fold가 2개 이상 → "지지 안 됨", 그 외 → "판단 보류". 세트별 판정도 참고로 출력.
함께 출력: snow3=1 발전소-일의 W 비중 (발전소별 0.1·SMP·k·|오차| 합계 중 몫, fold 전체 행 기준 — 묶음 W는 행별로
  나눌 수 없어 근사), 참고로 '큰 눈 날'(가동 용량 50% 이상이 snow3=1) 의 snow3=1 행 편향 − snow3=0 행 편향.
파일은 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from cv3 import FOLDS
from cv3_seedsets import SETS, ensemble
from diag_snow_count import snow3_table, WINTER

MIN_SITE_DAYS, MIN_DATES = 300, 20
COLS = ["snow3=1 발전소-일", "snow3=1 날짜", "편향(snow3=1)", "편향(snow3=0)", "차이", "큰 눈 날짜",
        "편향(큰 눈 날 snow3=1)", "차이(큰 눈 날)", "W 비중%(snow3=1 발전소-일)"]


def bias(x: pd.DataFrame) -> float:
    return x.err.sum() / x.cap.sum() * 100 if len(x) else np.nan


def verdict(g: pd.DataFrame) -> tuple[str, bool]:
    sample = bool(((g["snow3=1 발전소-일"] >= MIN_SITE_DAYS) & (g["snow3=1 날짜"] >= MIN_DATES)).all())
    if sample and (g["차이"] >= 3).all():
        return "지지", sample
    if (g["차이"] < 1).sum() >= 2:
        return "지지 안 됨", sample
    return "판단 보류", sample


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    cap = sites.capacity_kw
    smp = P.load_smp_train()
    gp = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude", "exclude_run"])
    gp["ts"] = gp.ts.dt.as_unit("us")
    gp["bad"] = gp.exclude | gp.exclude_run
    snow3, _ = snow3_table("a", sites)
    s3 = snow3.stack().rename("snow3")
    s3.index = s3.index.set_names(["d", "site_id"])
    s3 = s3.reset_index()
    s3["d"] = s3.d.dt.date

    rows = []
    for s in ("S1", "S2"):
        for name, start, end in FOLDS:
            pv = ensemble(pd.read_parquet(f"{P.PROC}/cv3_seedpred_E4_{s}_{name}.parquet"), SETS[s])
            pv["ts"] = pv.ts.dt.as_unit("us")
            pv = pv.merge(gp[["site_id", "ts", "bad"]], on=["site_id", "ts"], how="left")
            pv["bad"] = pv.bad.fillna(False).astype(bool)
            pv["d"] = P.target_date(pv.ts)
            pv = pv.merge(s3, on=["d", "site_id"], how="left")
            pv["snow3"] = pv.snow3.fillna(False).astype(bool)
            pv["cap"] = pv.site_id.map(cap)
            pv["err"] = pv.kwh - pv.energy
            pv["wabs"] = PENALTY_RATE * pv.ts.map(smp).to_numpy() * k_of(pv.ts) * pv.err.abs().to_numpy()
            win = pv[pd.to_datetime(pv.d).dt.month.isin(WINTER).to_numpy()]
            sd = win.groupby(["d", "site_id"]).snow3.first()
            n_sd, n_dates = int(sd.sum()), int(sd.groupby(level="d").any().sum())
            cd = sd.reset_index().assign(cap=lambda x: x.site_id.map(cap))
            share = cd.groupby("d").apply(lambda x: (x.cap * x.snow3).sum() / x.cap.sum())
            big = set(share[share >= 0.5].index)
            k = win[win.ts.dt.hour.between(11, 15).to_numpy()]
            for incl, x in (("포함", k), ("제외", k[~k.bad])):
                b1, b0 = bias(x[x.snow3]), bias(x[~x.snow3])
                bb = bias(x[x.snow3 & x.d.isin(big)])
                rows.append({"세트": s, "fold": name, "장애 행": incl, "snow3=1 발전소-일": n_sd, "snow3=1 날짜": n_dates,
                             "편향(snow3=1)": b1, "편향(snow3=0)": b0, "차이": b1 - b0,
                             "큰 눈 날짜": len(big), "편향(큰 눈 날 snow3=1)": bb, "차이(큰 눈 날)": bb - b0,
                             "W 비중%(snow3=1 발전소-일)": pv.loc[pv.snow3, "wabs"].sum() / pv.wabs.sum() * 100})
    t = pd.DataFrame(rows)
    avg = t.groupby(["장애 행", "fold"], sort=False)[COLS].mean()
    print("=== 정의 a, 11~3월 11~15시, 편향 % (예측−실적)/설비용량, S1·S2 평균 ===")
    print("[판정용: 장애 제외 행 포함]\n" + avg.loc["포함"].round(3).to_string())
    print("\n[참고: 장애 제외 행 뺌]\n" + avg.loc["제외"].round(3).to_string())
    print("\nS1·S2 간 차이 최대(%p):",
          round(float(t.groupby(["장애 행", "fold"])["차이"].agg(lambda v: v.max() - v.min()).max()), 3))
    for label, g in (("S1·S2 평균", avg.loc["포함"]),
                     ("S1", t[(t.세트 == "S1") & (t["장애 행"] == "포함")].set_index("fold")),
                     ("S2", t[(t.세트 == "S2") & (t["장애 행"] == "포함")].set_index("fold"))):
        v, sample = verdict(g)
        print(f"판정({label}, 장애 행 포함): {v} | 표본 조건(발전소-일 ≥ {MIN_SITE_DAYS} & 날짜 ≥ {MIN_DATES}, "
              f"세 fold 모두) {sample} | fold별 차이 {g['차이'].round(2).tolist()}")
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
