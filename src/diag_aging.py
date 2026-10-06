"""진단 (학습 없음): '패널 노후화 때문에 이력이 긴 발전소를 맑은 날 과대예측한다'는 가설 확인.

    python src/cv3_seedsets.py      # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/diag_aging.py

대상: 17시 예보 운량(diag_sameday_split.day_cloud, 대상일 10~15시 round 17, D-1 17:00 발행) 30 미만(맑음) 날의
      11~15시, 장애 제외 행 제외. 참고로 흐림(70 이상) 날도 같은 표.
이력 길이 = fold 시작 시각 − 그 발전소의 첫 실적 시각 (일). fold 도중 실적이 시작된 발전소는 음수.
      fold에 실적이 있는 발전소를 이력 순으로 같은 개수씩 3등분 (짧음/중간/긺).
편향(%) = Σ(예측 − 실적) ÷ Σ설비용량 × 100 (해당 행).  W = 그룹을 한 묶음으로 본 0.1 × train SMP × k × |그룹 합계 오차|.
값은 E4 S1·S2 세트 앙상블의 평균.
판정 (실행 전에 고정, 맑은 날): 세 fold 모두 편향이 짧음 < 중간 < 긺 이고 긺 − 짧음 ≥ 1%p → "노후화 가설 지지",
      순서가 맞는 fold가 1개 이하 → "지지 안 됨", 그 외 → "판단 보류". 세트별 판정도 참고로 출력.
설계 한계: fold1·2의 '짧음'은 모두 fold 도중 시작한 신규 발전소라 신규 효과와 섞인다.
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
from cv3_seedsets import FOLD_NAMES
from diag_sameday_split import day_cloud, load_clean, bad_rows

M = 1e6
TER = ["짧음", "중간", "긺"]
WEATHER = (("맑음(<30)", lambda c: c < 30), ("흐림(≥70)", lambda c: c >= 70))


def verdict(b: dict) -> tuple[str, dict]:
    """b: fold → {짧음, 중간, 긺: 맑은 날 편향 %}."""
    order = {f: (v["짧음"] < v["중간"] < v["긺"]) for f, v in b.items()}
    strong = all(order[f] and (b[f]["긺"] - b[f]["짧음"] >= 1.0) for f in b)
    n_ord = sum(order.values())
    return ("노후화 가설 지지" if strong else ("지지 안 됨" if n_ord <= 1 else "판단 보류")), order


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    cap = sites.capacity_kw
    smp = P.load_smp_train()
    first = pd.read_parquet(f"{P.RAW}/train/generation.parquet", columns=["site_id", "ts"]).groupby("site_id").ts.min()
    bad = bad_rows()
    cloud = day_cloud()

    rows = []
    for s in ("S1", "S2"):
        for name, start, end in FOLDS:
            raw, _ = load_clean(s, name, bad)
            pv = raw.merge(bad, on=["site_id", "ts"], how="left")
            pv = pv[pv["drop"].isna() & pv.ts.dt.hour.between(11, 15)].copy()
            present = raw.site_id.unique()
            hist = ((start - first.reindex(present)).dt.total_seconds() / 86400).sort_values()
            ter = pd.Series(pd.qcut(np.arange(len(hist)), 3, labels=TER), index=hist.index)
            pv["ter"] = pv.site_id.map(ter)
            pv["cap"] = pv.site_id.map(cap)
            pv["err"] = pv.kwh - pv.energy
            pv["d"] = P.target_date(pv.ts)
            pv["cl"] = pv.d.map(cloud)
            for wx, cond in WEATHER:
                x = pv[cond(pv.cl)]
                for t in TER:
                    y = x[x.ter == t]
                    g = y.groupby("ts").err.sum().abs()
                    W = float((PENALTY_RATE * g.index.map(smp).to_numpy() * k_of(g.index) * g.to_numpy()).sum())
                    rows.append({"세트": s, "fold": name, "날씨": wx, "이력": t, "발전소": int((ter == t).sum()),
                                 "이력 범위(일)": f"{hist[ter == t].min():.0f}~{hist[ter == t].max():.0f}",
                                 "편향%": y.err.sum() / y.cap.sum() * 100, "W": W / M, "일수": y.d.nunique()})
    t = pd.DataFrame(rows)
    avg = t.groupby(["날씨", "fold", "이력"], sort=False).agg(
        발전소=("발전소", "first"), 이력범위=("이력 범위(일)", "first"), 일수=("일수", "mean"),
        편향=("편향%", "mean"), W=("W", "mean"))
    for wx, _ in WEATHER:
        print(f"=== {wx} 날 11~15시, 장애 제외 — S1·S2 평균 (편향 %, W 백만원) ===\n" + avg.loc[wx].round(3).to_string() + "\n")
    print("S1·S2 간 편향 최대 차이(%p):",
          round(float(t.groupby(["날씨", "fold", "이력"])["편향%"].agg(lambda v: v.max() - v.min()).max()), 3))
    clear = t[t.날씨 == "맑음(<30)"]
    for label, src in (("S1·S2 평균", avg.loc["맑음(<30)"]["편향"]),
                       ("S1", clear[clear.세트 == "S1"].set_index(["fold", "이력"])["편향%"]),
                       ("S2", clear[clear.세트 == "S2"].set_index(["fold", "이력"])["편향%"])):
        b = {f: src.loc[f].to_dict() for f in FOLD_NAMES}
        v, order = verdict(b)
        print(f"판정({label}): {v} | fold별 순서(짧<중<긺) {order} | 긺−짧음(%p) "
              f"{[round(b[f]['긺'] - b[f]['짧음'], 2) for f in FOLD_NAMES]}")
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
