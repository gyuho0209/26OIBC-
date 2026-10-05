"""2단계 피처·가중치 실험. 검증 구간·채점은 validate.py와 동일.

    python src/preprocess.py
    python src/exp_features.py

공통: L1 손실, clean=clear, 학습 기간 = CUTOFF 이전 전체, 예보 대체 규칙(17→10, A→B) 적용.
C(253곳 한 묶음)는 '참고 기준'으로 함께 계산한다.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, penalty_by_hour
from validate import CUTOFF, VAL_END, aggregate, log_experiment

CONFIGS = [
    ("E0 B+예보대체", dict(mode="per_round")),
    ("E1 +ts·ts-1 평균", dict(mode="per_round", m2=True)),
    ("E2 +청천일사(Haurwitz)", dict(mode="per_round", m2=True, cs=True)),
    ("E3 +같은날 문맥·전체지점 평균", dict(mode="per_round", m2=True, cs=True, ctx=True)),
    ("E4 E3, round10·17 한 모델", dict(mode="both", m2=True, cs=True, ctx=True)),
]


def evaluate(val: pd.DataFrame, kwh: np.ndarray, sites: pd.DataFrame, smp_df: pd.DataFrame):
    pv = val.assign(kwh=kwh)
    cur = sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"})
    one = pd.Series("ALL", index=sites.site_id)
    a2 = aggregate(pv, cur)
    r2, r1 = settle(a2, smp_df), settle(aggregate(pv, one), smp_df)
    hb = penalty_by_hour(a2, smp_df)
    r2["k3share"] = float(hb.loc[11:15, "share%"].sum())
    r2["W_ref1"] = r1["W"]
    return pv, r2


def main() -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    val = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    val["ts"] = val.ts.dt.as_unit("us")
    val = val[(val.ts >= CUTOFF) & (val.ts <= VAL_END)].reset_index(drop=True)

    fc = P.load_forecasts("train")
    TR = P.train_frames(gen[gen.ts < CUTOFF], sites, fc, smp)
    PR = {r: P.site_frame(val, sites, fc, r) for r in P.ROUNDS}
    mask = ~TR[17].exclude.to_numpy()
    print(f"학습 {mask.sum():,}행 / 검증 {len(val):,}행", flush=True)

    results, rows = [], []
    def run(name, cfg):
        kwh = P.train_predict(cfg, TR, PR, mask, smp)
        pv, r = evaluate(val, kwh, sites, smp_df)
        results.append({"실험": name, "W": r["W"], "W_참고(1묶음)": r["W_ref1"], "S": r["S"],
                        "AE_MWh": r["AE"] / 1e3, "11~15시%": r["k3share"], "cfg": cfg})
        rows.append((f"feat:{name}", json.dumps(cfg, ensure_ascii=False), r["S"], r["W"], r["R"], r["AE"]))
        print(f"{name:32s} W={r['W']/1e6:8.2f}M  참고(1묶음)={r['W_ref1']/1e6:8.2f}M  "
              f"11~15시 {r['k3share']:.1f}%", flush=True)
        return pv, r

    preds = {}
    for name, cfg in CONFIGS:
        preds[name] = run(name, {**cfg, "weight": "smpkcap"})[0]
    best = min(results, key=lambda x: x["W"])
    pv_rel, _ = run(f"W {best['실험'].split()[0]} + 상대SMP 가중", {**best["cfg"], "weight": "relsmpkcap"})
    preds["rel"] = pv_rel

    t = pd.DataFrame(results).set_index("실험").drop(columns="cfg")
    t["ΔW vs E0"] = t.W - t.W.iloc[0]
    for c in ["W", "W_참고(1묶음)", "S", "ΔW vs E0"]:
        t[c] = t[c] / 1e6
    print("\n(단위: 백만원)\n" + t.round(2).to_string())
    log_experiment(rows)

    final = min(results, key=lambda x: x["W"])
    key = final["실험"] if final["실험"] in preds else "rel"
    preds[key].to_parquet(f"{P.PROC}/val_pred_best_stage1.parquet", index=False)
    with open(f"{P.PROC}/best_stage1_cfg.json", "w", encoding="utf-8") as f:
        json.dump({"name": final["실험"], "cfg": final["cfg"]}, f, ensure_ascii=False, indent=1)
    print(f"\n최선: {final['실험']}  cfg={final['cfg']}")


if __name__ == "__main__":
    main()
