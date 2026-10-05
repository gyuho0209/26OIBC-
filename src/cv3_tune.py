"""3구간 검증: 시드 앙상블·하이퍼파라미터 (mirror 구성 기준).

    python src/preprocess.py
    python src/cv3_tune.py

기준: E4 (seed 42, num_leaves 127, lr 0.06, min_data_in_leaf 200, 600 rounds)
A. 시드 앙상블: E4를 시드 5개로 학습 → 발전소별 예측의 중앙값. 시드별 단일 모델 W도 함께 (잡음 크기 확인용)
B. 하이퍼파라미터: 한 번에 하나씩 변경
     num_leaves 63 / 255, learning_rate 0.03 (600 rounds), learning_rate 0.03 + 1200 rounds(학습량 동일),
     min_data_in_leaf 100 / 400
채택 규칙: 3개 fold 중 2개 이상에서 W 감소 & 평균 W 감소. 표에는 W/R fold 평균도 함께 표시.
E4 기준 fold별 발전소 예측은 data/processed/cv3_pred_E4_<fold>.parquet 로 저장 (오차 분석용).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold

SEEDS = [42, 7, 123, 2024, 31337]
HP = [("leaves63", {"num_leaves": 63}, None),
      ("leaves255", {"num_leaves": 255}, None),
      ("lr0.03", {"learning_rate": 0.03}, None),
      ("lr0.03x1200", {"learning_rate": 0.03}, 1200),
      ("min100", {"min_data_in_leaf": 100}, None),
      ("min400", {"min_data_in_leaf": 400}, None)]


def main() -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)

    res = {}                                            # (실험, fold) → settle 결과

    def score(exp, fold, pv):
        r = settle(aggregate(pv, mirror), smp_df)
        res[(exp, fold)] = r
        print(f"  {exp:14s} {fold}: W={r['W']/1e6:8.2f}M  W/R={r['W']/r['R']*100:.3f}%", flush=True)

    # ---- A. 시드
    for name, start, end in FOLDS:
        preds = []
        for sd in SEEDS:
            cfg = {**E4, "params": {"seed": sd}}
            pv = model_fold(cfg, F, gen_raw, start, end, smp)
            preds.append(pv.kwh.to_numpy())
            exp = "E4" if sd == 42 else f"E4 seed{sd}"
            score(exp, name, pv)
            if sd == 42:
                pv.to_parquet(f"{P.PROC}/cv3_pred_E4_{name}.parquet", index=False)
        score("E4 시드5 중앙값", name, pv.assign(kwh=np.median(np.vstack(preds), axis=0)))
        score("E4 시드5 평균", name, pv.assign(kwh=np.mean(np.vstack(preds), axis=0)))

    # ---- B. 하이퍼파라미터 (한 번에 하나씩)
    for exp, params, n_rounds in HP:
        cfg = {**E4, "params": params, **({"n_rounds": n_rounds} if n_rounds else {})}
        for name, start, end in FOLDS:
            score(exp, name, model_fold(cfg, F, gen_raw, start, end, smp))

    # ---- 표와 판정
    folds = [f[0] for f in FOLDS]
    t = pd.DataFrame([{"실험": e, "fold": f, "W": r["W"] / 1e6, "WR": r["W"] / r["R"] * 100}
                      for (e, f), r in res.items()])
    w = t.pivot(index="실험", columns="fold", values="W")[folds]
    wr = t.pivot(index="실험", columns="fold", values="WR")[folds]
    out = w.copy()
    out["평균 W"] = w.mean(axis=1)
    out["평균 W/R %"] = wr.mean(axis=1)
    base = out.loc["E4"]
    d = w.sub(w.loc["E4"], axis=1)
    out["감소 fold"] = (d < 0).sum(axis=1)
    out["평균 ΔW"] = out["평균 W"] - base["평균 W"]
    out["판정"] = np.where(out.index == "E4", "기준",
                         np.where((out["감소 fold"] >= 2) & (out["평균 ΔW"] < 0), "채택", "기각"))
    order = ["E4"] + [f"E4 seed{s}" for s in SEEDS[1:]] + ["E4 시드5 중앙값", "E4 시드5 평균"] + [h[0] for h in HP]
    print("\n=== mirror 구성, fold별 W (백만원) / W/R ===\n" + out.loc[order].round(3).to_string())
    single = w.loc[["E4"] + [f"E4 seed{s}" for s in SEEDS[1:]]]
    print("\n단일 모델 시드 간 W 표준편차(백만원):", single.std().round(2).to_dict(),
          "| 범위:", (single.max() - single.min()).round(2).to_dict())
    log_experiment([(f"cv3tune:{e}:{f}", f"3구간 {f} | {e} | 구성 mirror", r["S"], r["W"], r["R"], r["AE"])
                    for (e, f), r in res.items()])


if __name__ == "__main__":
    main()
