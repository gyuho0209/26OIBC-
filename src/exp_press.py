"""기압 재투입 실험. E4 설정에 기압 피처를 더해 검증 W 비교.

    python src/preprocess.py
    python src/exp_press.py

  E4          : 기준 (재현 확인)
  E4+press    : 기압 원값·ts/ts-1 평균 (관측소별 학습구간 0.1~99.9% 밖은 NaN)
  E4+press_d24: 24시간 기압 변화량만 (관측소별 고정 오프셋에 불변)
채택 규칙(사용자 지정): E4 대비 W가 1백만 원 이상 줄면 기준 모델로 채택.
"""
from __future__ import annotations
import json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from exp_features import evaluate
from validate import CUTOFF, VAL_END, log_experiment

E4 = dict(mode="both", m2=True, cs=True, ctx=True, weight="smpkcap")
CONFIGS = [("E4", E4),
           ("E4+press", {**E4, "press": "raw"}),
           ("E4+press_d24", {**E4, "press": "d24"})]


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
    for c in ("wa_ground_press", "wa_ground_press_d24"):
        print(f"  {c} NaN 비율: 학습 {TR[17][c].isna().mean()*100:.2f}% / 검증 {PR[17][c].isna().mean()*100:.2f}%")

    rows, res = [], {}
    for name, cfg in CONFIGS:
        kwh = P.train_predict(cfg, TR, PR, mask, smp)
        pv, r = evaluate(val, kwh, sites, smp_df)
        res[name] = r
        rows.append((f"press:{name}", json.dumps(cfg, ensure_ascii=False), r["S"], r["W"], r["R"], r["AE"]))
        print(f"{name:14s} W={r['W']/1e6:8.2f}M  참고(1묶음)={r['W_ref1']/1e6:8.2f}M  "
              f"ΔW vs E4={(r['W']-res['E4']['W'])/1e6:+.2f}M", flush=True)
        if name != "E4":
            pv.to_parquet(f"{P.PROC}/val_pred_{name}.parquet", index=False)
    log_experiment(rows)


if __name__ == "__main__":
    main()
