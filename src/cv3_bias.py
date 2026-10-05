"""시각별 편향 보정 실험 (3구간, mirror, 시드 3개 앙상블 기준).

    python src/preprocess.py
    python src/cv3_bias.py

1단계 예측: E4를 시드 7·42·123으로 학습, 발전소별 예측의 중앙값 (fold별, 그 이전 데이터로만 학습).
보정값은 '이전 fold들의 오차'로만 정한다 (fold1 보정 없음, fold2 ← fold1, fold3 ← fold1+fold2).
  오차% = (묶음 예측 합계 − 묶음 실적 합계) / 묶음 가동 설비용량 × 100   (mirror G1·G2, 시각마다)
  a) 시각별      : 같은 시(hour)의 오차% 중앙값 b_h
  b) 시각×계절별 : 같은 (시, 계절)의 오차% 중앙값 b_hs   (봄 3~5, 여름 6~8, 가을 9~11, 겨울 12~2)
  보정 예측 = max(0, 묶음 예측 − b × 가동 설비용량 / 100)
  * 보정값 생성 시각: 이전 fold의 실적·예측 → 대상 fold 시작 전에 확정된 정보만 사용.
판정: fold1은 보정이 없어 동일하므로 fold2·fold3 으로 판정
      (두 fold 모두 W 감소 & 평균 ΔW < 0 → 채택, 단 |평균 ΔW| < 2백만 원이면 '차이 없음').
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, penalty_by_hour
from validate import log_experiment
from cv3 import FOLDS, E4, model_fold

SEEDS = [7, 42, 123]
SEASON = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
          6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}
NO_DIFF = 2e6
K3 = [11, 12, 13, 14, 15]


def group_sums(pv: pd.DataFrame, comp: pd.Series, cap: pd.Series) -> pd.DataFrame:
    x = pv.assign(group=pv.site_id.map(comp), cap=pv.site_id.map(cap))
    g = x.groupby(["group", "ts"]).agg(actual=("energy", "sum"), forecast=("kwh", "sum"),
                                      cap=("cap", "sum")).reset_index()
    g["hour"] = g.ts.dt.hour
    g["season"] = g.ts.dt.month.map(SEASON)
    g["err_pct"] = (g.forecast - g.actual) / g.cap * 100
    return g


def main() -> None:
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)

    # ---- 시드 3개 앙상블 (fold별)
    G = {}
    for name, start, end in FOLDS:
        preds, base = [], None
        for sd in SEEDS:
            pv = model_fold({**E4, "params": {"seed": sd}}, F, gen_raw, start, end, smp)
            if base is None:
                base = pv[["site_id", "ts", "energy"]]
            else:
                assert (pv.site_id.values == base.site_id.values).all() and (pv.ts.values == base.ts.values).all()
            preds.append(pv.kwh.to_numpy())
        pe = base.assign(kwh=np.median(np.vstack(preds), axis=0))
        pe.to_parquet(f"{P.PROC}/cv3_pred_E4ens3_{name}.parquet", index=False)
        G[name] = group_sums(pe, mirror, cap)
        print(f"  {name}: 시드 3개 앙상블 완료", flush=True)
    del F

    # ---- 보정 (이전 fold 오차로만)
    folds = [f[0] for f in FOLDS]
    res, bias_tables, k3err = {}, {}, []
    for i, f in enumerate(folds):
        g = G[f]
        variants = {"보정 없음": g.forecast.to_numpy()}
        if i > 0:
            prev = pd.concat([G[p] for p in folds[:i]], ignore_index=True)
            bh = prev.groupby("hour").err_pct.median()
            bhs = prev.groupby(["hour", "season"]).err_pct.median()
            bias_tables[f] = (bh, bhs)
            b_a = g.hour.map(bh).fillna(0).to_numpy()
            b_b = pd.MultiIndex.from_frame(g[["hour", "season"]]).map(bhs.to_dict().get)
            b_b = np.array([0.0 if v is None or pd.isna(v) else v for v in b_b])
            variants["a) 시각별"] = np.clip(g.forecast - b_a * g.cap / 100, 0, None).to_numpy()
            variants["b) 시각×계절"] = np.clip(g.forecast - b_b * g.cap / 100, 0, None).to_numpy()
        for v, fc in variants.items():
            d = g[["group", "ts", "actual"]].assign(forecast=fc)
            res[(v, f)] = settle(d, smp_df)
            e = (fc - g.actual) / g.cap * 100
            m = g.hour.isin(K3)
            k3err.append({"fold": f, "보정": v, "11~15시 평균오차%": e[m].mean(),
                          "11~15시 평균절대오차%": e[m].abs().mean(),
                          **{f"{h}시": e[g.hour == h].mean() for h in K3}})

    # ---- 출력
    print("\n=== 학습된 보정값 (오차% 중앙값, +면 그만큼 낮춤) ===")
    for f, (bh, bhs) in bias_tables.items():
        print(f"[{f}에 적용 ← {', '.join(folds[:folds.index(f)])} 오차]")
        print("  시각별(6~19시):", bh.loc[6:19].round(2).to_dict())
        print("  시각×계절(11~15시):\n" + bhs.unstack("season").loc[K3, ["봄", "여름", "가을", "겨울"]].round(2).to_string())

    t = pd.DataFrame([{"보정": v, "fold": f, "W": r["W"] / 1e6, "WR": r["W"] / r["R"] * 100}
                      for (v, f), r in res.items()])
    w = t.pivot(index="보정", columns="fold", values="W")
    wr = t.pivot(index="보정", columns="fold", values="WR")
    out = w[folds].copy()
    out["평균W(f2,f3)"] = w[["fold2", "fold3"]].mean(axis=1)
    out["평균W/R%(f2,f3)"] = wr[["fold2", "fold3"]].mean(axis=1)
    out["평균W/R%(3fold)"] = wr[folds].mean(axis=1)
    d = w[["fold2", "fold3"]].sub(w.loc["보정 없음", ["fold2", "fold3"]], axis=1)
    out["감소(f2,f3)"] = (d < 0).sum(axis=1)
    out["평균ΔW(f2,f3)"] = d.mean(axis=1)

    def verdict(row, name):
        if name == "보정 없음":
            return "기준"
        if abs(row["평균ΔW(f2,f3)"]) * 1e6 < NO_DIFF:
            return "차이 없음(유지)"
        return "채택" if row["감소(f2,f3)"] == 2 and row["평균ΔW(f2,f3)"] < 0 else "기각"
    out["판정"] = [verdict(r, n) for n, r in out.iterrows()]
    print("\n=== mirror, 시드 3개 앙상블, W (백만원) ===\n" + out.round(3).to_string())
    print("\n=== 11~15시 평균 오차 (설비용량 대비 %, +과대/−과소) ===")
    print(pd.DataFrame(k3err).set_index(["fold", "보정"]).round(2).to_string())
    log_experiment([(f"cv3bias:{v}:{f}", f"3구간 {f} | E4 시드3 앙상블 + 편향보정 {v} | 구성 mirror",
                     r["S"], r["W"], r["R"], r["AE"]) for (v, f), r in res.items()])


if __name__ == "__main__":
    main()
