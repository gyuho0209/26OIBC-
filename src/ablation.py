"""B 모델 변경 요소 분해 (ablation). 검증 구간·채점은 validate.py와 동일.

    python src/preprocess.py
    python src/ablation.py

요소 4개
  loss   : l2 | l1
  weight : none | cap | smpkcap   (학습 가중치. smp는 train/smp.csv만 사용)
  clean  : none | clear | run     (clear = 맑은 날 종일 0 제외, run = clear ∪ 3일+ 연속 0 구간 제외)
  period : 2y | all               (검증 직전 2년 | CUTOFF 이전 전체)
기준점 A0 = baseline 설정(l2, none, none, 2y)에서 기압 제외·예보 clip만 적용한 것.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
from scoring import settle, k_of
from validate import (RAW, PROC, CUTOFF, VAL_END, ROUNDS, fit, aggregate, log_experiment)

A0 = dict(loss="l2", weight="none", clean="none", period="2y")
B = dict(loss="l1", weight="smpkcap", clean="clear", period="all")
CONFIGS = [
    ("A0", A0),
    ("A0+L1", {**A0, "loss": "l1"}),
    ("A0+w=cap", {**A0, "weight": "cap"}),
    ("A0+w=smp·k·cap", {**A0, "weight": "smpkcap"}),
    ("A0+clean=clear", {**A0, "clean": "clear"}),
    ("A0+clean=run", {**A0, "clean": "run"}),
    ("A0+period=all", {**A0, "period": "all"}),
    ("B", B),
    ("B-L1(→l2)", {**B, "loss": "l2"}),
    ("B-weight(→none)", {**B, "weight": "none"}),
    ("B-clean(→none)", {**B, "clean": "none"}),
    ("B-period(→2y)", {**B, "period": "2y"}),
    ("B+clean=run", {**B, "clean": "run"}),
]


def desc(c: dict) -> str:
    return f"loss={c['loss']}, w={c['weight']}, clean={c['clean']}, period={c['period']}"


def main() -> None:
    sites = pd.read_csv(f"{RAW}/sites.csv")
    smp_tr = pd.read_csv(f"{RAW}/train/smp.csv", parse_dates=["ts"])
    smp_tr["ts"] = smp_tr.ts.dt.tz_convert("Asia/Seoul")
    smp = smp_tr.set_index("ts").smp
    gen = pd.read_parquet(f"{PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    val = pd.read_parquet(f"{RAW}/train/generation.parquet")        # 검증 실적은 raw 그대로
    val["ts"] = val.ts.dt.as_unit("us")
    val = val[(val.ts >= CUTOFF) & (val.ts <= VAL_END)].reset_index(drop=True)
    fa = pd.read_parquet(f"{PROC}/forecast_wa_train.parquet")
    fb = pd.read_parquet(f"{PROC}/forecast_wb_train.parquet")

    # 라운드별 피처 행렬을 한 번만 만든다
    tr_all = gen[gen.ts < CUTOFF]
    TR, VA = {}, {}
    for r in ROUNDS:
        d = F.build(tr_all, sites, fa, fb, r)
        d = d[d.elev > 0].reset_index(drop=True)
        d["y"] = (d.energy / d.cap).clip(0, 1.2).astype("float32")
        d["smpk"] = d.ts.map(smp).to_numpy() * k_of(d.ts)
        TR[r] = d
        VA[r] = F.build(val, sites, fa, fb, r)

    cur = sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"})
    one = pd.Series("ALL", index=sites.site_id)
    rows, table = [], []
    for name, c in CONFIGS:
        preds = []
        for r in ROUNDS:
            d = TR[r]
            m = np.ones(len(d), bool)
            if c["period"] == "2y":
                m &= (d.ts >= CUTOFF - pd.DateOffset(years=2)).to_numpy()
            if c["clean"] == "clear":
                m &= ~d.exclude.to_numpy()
            elif c["clean"] == "run":
                m &= ~d.exclude_run.to_numpy()
            x = d[m]
            w = {"none": None, "cap": x.cap.to_numpy(),
                 "smpkcap": (x.smpk * x.cap).to_numpy()}[c["weight"]]
            mdl = fit(x[F.FEATS].astype("float32"), x.y,
                      objective={"l2": "regression", "l1": "l1"}[c["loss"]], weight=w)
            v = VA[r]
            p = np.where(v.elev.to_numpy() > 0, mdl.predict(v[F.FEATS].astype("float32")), 0.0)
            preds.append(np.clip(p, 0, None) * v.cap.to_numpy())
        pv = val.assign(kwh=np.mean(preds, axis=0))
        r2 = settle(aggregate(pv, cur), smp_tr)
        r1 = settle(aggregate(pv, one), smp_tr)
        rows.append((f"abl:{name}", desc(c), r2["S"], r2["W"], r2["R"], r2["AE"]))
        table.append({"실험": name, "W(2묶음)": r2["W"], "W(1묶음)": r1["W"],
                      "S": r2["S"], "AE_MWh": r2["AE"] / 1e3, "학습행": len(x)})
        print(f"{name:18s} W={r2['W']/1e6:8.2f}M  W1={r1['W']/1e6:8.2f}M  "
              f"AE={r2['AE']/1e3:8.1f}MWh  rows={len(x):,}", flush=True)
        if name in ("B", "B+clean=run"):
            pv.to_parquet(f"{PROC}/val_pred_{name.replace('+', '_').replace('=', '-')}.parquet", index=False)

    t = pd.DataFrame(table).set_index("실험")
    t["ΔW vs A0"] = t["W(2묶음)"] - t.loc["A0", "W(2묶음)"]
    t["ΔW vs B"] = t["W(2묶음)"] - t.loc["B", "W(2묶음)"]
    print("\n(단위: 백만원)")
    out = t.copy()
    for col in ["W(2묶음)", "W(1묶음)", "S", "ΔW vs A0", "ΔW vs B"]:
        out[col] = out[col] / 1e6
    print(out.round(2).to_string())
    log_experiment(rows)


if __name__ == "__main__":
    main()
