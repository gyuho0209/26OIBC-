"""3구간 시간순 검증 (expanding window).

    python src/preprocess.py
    python src/cv3.py

fold1: 2022-06 ~ 2023-05, fold2: 2023-06 ~ 2024-05, fold3: 2024-06 ~ 2025-05 (ts 우측닫힘 기준 01:00 ~ 익월 00:00)
각 fold는 그 이전 데이터로만 학습. SMP는 train/smp.csv. 실적은 raw 발전량.
fold 기간에 실적 행이 하나도 없는 발전소는 계산에서 빠진다 (제외 수 출력).
구성: current_group, mirror (mirror는 오차를 보지 않는 구조적 분할이라 어느 fold에 써도 누설 없음)

채택 규칙 (CLAUDE.md 전략): 후보가 기준보다 3개 fold 중 2개 이상에서 W가 줄고, 3개 fold 평균 W도 줄면 채택.

실험
  A          : baseline.py 설정 그대로 (raw, L2, 직전 2년, 기압 포함)
  E4         : 현재 기준 모델
  E4-vis     : E4에서 wb_vis 계열 피처 제외
  E4-viscoarse: wb_vis를 학습·평가 모두 마일 계단값으로 통일
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import aggregate, load_baseline_module, log_experiment

TZ = "Asia/Seoul"
FOLDS = [("fold1", pd.Timestamp("2022-06-01 01:00", tz=TZ), pd.Timestamp("2023-06-01 00:00", tz=TZ)),
         ("fold2", pd.Timestamp("2023-06-01 01:00", tz=TZ), pd.Timestamp("2024-06-01 00:00", tz=TZ)),
         ("fold3", pd.Timestamp("2024-06-01 01:00", tz=TZ), pd.Timestamp("2025-06-01 00:00", tz=TZ))]
E4 = dict(mode="both", m2=True, cs=True, ctx=True, weight="smpkcap")
BL_PARAMS = dict(objective="regression")


def baseline_fold(bl, sites, gen_raw, fa, fb, start, end, smp):
    """A: baseline.py features·FEATS·하이퍼파라미터 (시드 고정), 학습 = start 직전 2년."""
    s = sites[["site_id", "current_group", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]]
    tr = gen_raw[(gen_raw.ts >= start - pd.DateOffset(years=2)) & (gen_raw.ts < start)]
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    preds = []
    for r in P.ROUNDS:
        d = bl.features(tr, s, fa, fb, None, r)
        d = d[d.elev > 0]
        y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
        m = P.fit(d[bl.FEATS].astype("float32"), y, objective="regression")
        v = bl.features(va, s, fa, fb, None, r)
        p = np.where(v.elev.to_numpy() > 0, m.predict(v[bl.FEATS].astype("float32")), 0.0)
        preds.append(np.clip(p, 0, None) * v.cap.to_numpy())
    return va.assign(kwh=np.mean(preds, axis=0))


def model_fold(cfg, F, gen_raw, start, end, smp):
    """E4 계열: F = {r: elev>0 site_frame(전체 학습 구간, exclude·y 포함)}. 야간 예측은 0."""
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    kwh = P.train_predict(cfg, F, PR, tr_mask, smp)
    day = PR[17][["site_id", "ts"]].assign(kwh=kwh)
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = va.merge(day, on=["site_id", "ts"], how="left")
    va["kwh"] = va.kwh.fillna(0.0)
    return va


def main() -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    comps = {"current": sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"}),
             "mirror": pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group}

    print("fold별 실적 없는 발전소(계산 제외):")
    for name, start, end in FOLDS:
        present = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].site_id.unique()
        cap = sites.set_index("site_id").capacity_kw
        print(f"  {name}: 제외 {253 - len(present)}곳 / 포함 {len(present)}곳 "
              f"(포함 용량 {cap[present].sum():,.0f} kW)")

    W = {}                                       # (실험, 구성, fold) → W

    def score(exp, fold, pv):
        for cname, cmap in comps.items():
            r = settle(aggregate(pv, cmap), smp_df)
            W[(exp, cname, fold)] = r
        print(f"  {exp:14s} {fold}: current W={W[(exp,'current',fold)]['W']/1e6:8.2f}M  "
              f"mirror W={W[(exp,'mirror',fold)]['W']/1e6:8.2f}M", flush=True)

    # ---- A: baseline 설정
    bl = load_baseline_module()
    fa = pd.read_parquet(f"{P.RAW}/train/forecast_wa.parquet", columns=["wa_station", "round", "ts"] + bl.WA_COLS)
    fb = pd.read_parquet(f"{P.RAW}/train/forecast_wb.parquet", columns=["wb_station", "round", "ts"] + bl.WB_COLS)
    for name, start, end in FOLDS:
        score("A", name, baseline_fold(bl, sites, gen_raw, fa, fb, start, end, smp))
    del fa, fb

    # ---- E4 계열
    for vis, exps in [(None, [("E4", E4), ("E4-vis", {**E4, "drop": ["wb_vis"]})]),
                      ("coarse", [("E4-viscoarse", E4)])]:
        fc = P.load_forecasts("train", vis=vis)
        F = P.train_frames(gen, sites, fc, smp)
        del fc
        for exp, cfg in exps:
            for name, start, end in FOLDS:
                score(exp, name, model_fold(cfg, F, gen_raw, start, end, smp))
        del F

    # ---- 표와 채택 판정
    folds = [f[0] for f in FOLDS]
    rows = []
    for (exp, cname, fold), r in W.items():
        rows.append({"실험": exp, "구성": cname, "fold": fold, "W": r["W"] / 1e6, "S": r["S"]})
    t = pd.DataFrame(rows).pivot_table(index=["실험", "구성"], columns="fold", values="W")
    t["평균"] = t[folds].mean(axis=1)
    print("\n=== fold별 W (백만원) ===\n" + t.round(2).to_string())

    def judge(cand, ref):
        d = t.loc[cand, folds] - t.loc[ref, folds]
        n_better = int((d < 0).sum())
        dm = t.loc[cand, "평균"] - t.loc[ref, "평균"]
        ok = n_better >= 2 and dm < 0
        return n_better, dm, ok, d
    print("\n=== 채택 판정 (3개 중 2개 이상 W 감소 & 평균 W 감소) ===")
    checks = [(("E4", "current"), ("A", "current"), "a) baseline 설정 → E4 (current)"),
              (("E4", "mirror"), ("A", "mirror"), "a) baseline 설정 → E4 (mirror)"),
              (("E4", "mirror"), ("E4", "current"), "b) current → mirror (E4)"),
              (("E4-vis", "mirror"), ("E4", "mirror"), "wb_vis 제외 (mirror)"),
              (("E4-viscoarse", "mirror"), ("E4", "mirror"), "wb_vis 거친 해상도 (mirror)"),
              (("E4-vis", "current"), ("E4", "current"), "wb_vis 제외 (current)"),
              (("E4-viscoarse", "current"), ("E4", "current"), "wb_vis 거친 해상도 (current)")]
    for cand, ref, label in checks:
        n, dm, ok, d = judge(cand, ref)
        print(f"  {label:32s} fold별 ΔW {[round(x, 2) for x in d]}  감소 {n}/3  평균 ΔW {dm:+.2f}  → "
              f"{'채택' if ok else '기각'}")

    log_experiment([(f"cv3:{exp}:{cname}:{fold}", f"3구간 검증 {fold} | {exp} | 구성 {cname}",
                     r["S"], r["W"], r["R"], r["AE"]) for (exp, cname, fold), r in W.items()])


if __name__ == "__main__":
    main()
