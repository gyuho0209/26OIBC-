"""예보 불확실성 피처 실험 (3구간, mirror, 시드 3개 앙상블).

    python src/preprocess.py
    python src/cv3_bias.py   # 선행: 기준(E4 시드3 앙상블) fold별 예측 저장
    python src/cv3_unc.py

  기준 : E4 시드 7·42·123 중앙값 (cv3_pred_E4ens3_<fold>.parquet 재사용)
  a) ab : |A 운량 − B 운량| (round 17)
  b) rd : round 17 − round 10 (A·B 운량 원값, B 강수확률 원값·ts/ts-1 평균)
          ※ E4에는 이미 ts/ts-1 평균 운량·UV·기온의 r17−r10 차이(_d)가 있음
  c) sp : 같은 시각 전체 지점 운량 표준편차, 대상일 10~15시 운량 표준편차 (A·B, round 17)
  d) a+b+c
판정 (CLAUDE.md): 3개 중 2개 이상 W 감소 & 평균 W 감소 → 채택, 단 |평균 ΔW| < 2백만 원이면 '차이 없음(유지)'.
피처 중요도: fold3 세 시드 모델의 gain 비율(%) 평균, 상위 10개.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import aggregate, log_experiment
from cv3 import FOLDS, E4

SEEDS = [7, 42, 123]
NO_DIFF = 2e6
EXPS = [("a) A·B 운량차", {**E4, "unc": ["ab"]}),
        ("b) r17−r10 차이", {**E4, "unc": ["rd"]}),
        ("c) 주변 불확실성", {**E4, "unc": ["sp"]}),
        ("d) a+b+c", {**E4, "unc": ["ab", "rd", "sp"]})]


def fold_ensemble(cfg, F, gen_raw, start, end, smp, want_imp):
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    preds, imps = [], []
    for sd in SEEDS:
        kwh, models, feats = P.train_predict({**cfg, "params": {"seed": sd}}, F, PR, tr_mask, smp,
                                             return_models=True)
        preds.append(kwh)
        if want_imp:
            g = pd.Series(models[0].feature_importance("gain"), index=feats)
            imps.append(g / g.sum() * 100)
    day = PR[17][["site_id", "ts"]].assign(kwh=np.median(np.vstack(preds), axis=0))
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = va.merge(day, on=["site_id", "ts"], how="left")
    va["kwh"] = va.kwh.fillna(0.0)
    return va, (pd.concat(imps, axis=1).mean(axis=1) if imps else None)


def main() -> None:
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    folds = [f[0] for f in FOLDS]

    res = {}
    for f in folds:
        pv = pd.read_parquet(f"{P.PROC}/cv3_pred_E4ens3_{f}.parquet")
        res[("기준 E4", f)] = settle(aggregate(pv, mirror), smp_df)
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    for c in sum(P.UNC.values(), []):
        if c in F[17]:
            print(f"  {c}: NaN {F[17][c].isna().mean()*100:.2f}%  평균 {F[17][c].mean():.2f}")

    imps = {}
    for exp, cfg in EXPS:
        for name, start, end in FOLDS:
            pv, imp = fold_ensemble(cfg, F, gen_raw, start, end, smp, want_imp=(name == "fold3"))
            r = settle(aggregate(pv, mirror), smp_df)
            res[(exp, name)] = r
            if imp is not None:
                imps[exp] = imp
            print(f"  {exp:16s} {name}: W={r['W']/1e6:8.2f}M", flush=True)

    t = pd.DataFrame([{"실험": e, "fold": f, "W": r["W"] / 1e6, "WR": r["W"] / r["R"] * 100}
                      for (e, f), r in res.items()])
    w = t.pivot(index="실험", columns="fold", values="W")[folds]
    wr = t.pivot(index="실험", columns="fold", values="WR")[folds]
    out = w.copy()
    out["평균 W"] = w.mean(axis=1)
    out["평균 W/R %"] = wr.mean(axis=1)
    d = w.sub(w.loc["기준 E4"], axis=1)
    out["감소 fold"] = (d < 0).sum(axis=1)
    out["평균 ΔW"] = out["평균 W"] - out.loc["기준 E4", "평균 W"]

    def verdict(n, r):
        if n == "기준 E4":
            return "기준"
        if abs(r["평균 ΔW"]) * 1e6 < NO_DIFF:
            return "차이 없음(유지)"
        return "채택" if r["감소 fold"] >= 2 and r["평균 ΔW"] < 0 else "기각"
    out["판정"] = [verdict(n, r) for n, r in out.iterrows()]
    order = ["기준 E4"] + [e for e, _ in EXPS]
    print("\n=== mirror, 시드 3개 앙상블, W (백만원) ===\n" + out.loc[order].round(3).to_string())

    new = set(sum(P.UNC.values(), []))
    for exp, _ in EXPS:
        imp = imps[exp].sort_values(ascending=False)
        top = imp.head(10)
        print(f"\n[{exp}] 피처 중요도 상위 10 (gain %, fold3 세 시드 평균) — 새 피처 합계 {imp[imp.index.isin(new)].sum():.1f}%")
        print("  " + ", ".join(f"{k}{'*' if k in new else ''} {v:.1f}" for k, v in top.items()))
        nn = imp[imp.index.isin(new)]
        print("  새 피처 순위: " + ", ".join(f"{k} {int((imp.index == k).argmax()) + 1}위({v:.2f})" for k, v in nn.items()))
    log_experiment([(f"cv3unc:{e}:{f}", f"3구간 {f} | E4 시드3 앙상블 + 불확실성 피처 {e} | 구성 mirror",
                     r["S"], r["W"], r["R"], r["AE"]) for (e, f), r in res.items() if e != "기준 E4"])


if __name__ == "__main__":
    main()
