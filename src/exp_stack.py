"""묶음 합계 보정 실험 (2단계 모델).

    python src/exp_features.py   # 선행: best_stage1_cfg.json, val_pred_best_stage1.parquet
    python src/exp_stack.py

1단계: 발전소별 이용률 모델 (best_stage1_cfg)
2단계: 묶음별 [1단계 예측 합계 / 가동 용량] + 묶음 단위 피처 → 묶음 실적 이용률을 L1으로 다시 맞힘.
  - 2단계 학습 데이터는 1단계의 시간순 out-of-fold 예측:
      2022-06~2023-05 는 2022-06 이전으로 학습한 1단계로, 2023-06~2024-05 는 2023-06 이전으로 학습한 1단계로 예측
  - 묶음 구성이 3단계에서 바뀔 수 있으므로 current_group, 전체 한 묶음, 무작위 2분할 4개를 섞어 학습
  - 가중치: train SMP × k × 가동 용량
묶음 단위 피처 생성 시각: 모두 1단계 피처(전일 17시 이전 발행 예보, 결정적 값)의 용량가중 평균 → 사용 가능.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, penalty_by_hour
from validate import CUTOFF, VAL_END, aggregate, log_experiment

FOLDS = [pd.Timestamp("2022-06-01 01:00", tz="Asia/Seoul"),
         pd.Timestamp("2023-06-01 01:00", tz="Asia/Seoul")]
GW = ["elev", "cosz", "ghi_cs", "wa_cloud_m2", "wb_cloud_m2", "wb_uv_idx_m2",
      "wb_precip_prob_m2", "wa_cloud_fleet", "wb_cloud_fleet"]          # 용량가중 평균할 열
S2_FEATS = ["cf1", "cap_active", "hour", "doy_sin", "doy_cos"] + [c + "_g" for c in GW]
S2_PARAMS = dict(num_leaves=31, min_data_in_leaf=100, learning_rate=0.05)
S2_ROUNDS = 400
N_RANDOM = 4


def partitions(sites: pd.DataFrame) -> dict[str, pd.Series]:
    ids = sites.site_id
    out = {"cur": sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"}),
           "all": pd.Series("ALL", index=ids)}
    rng = np.random.default_rng(P.SEED)
    for i in range(N_RANDOM):
        out[f"rnd{i}"] = pd.Series(np.where(rng.random(len(ids)) < 0.5, "G1", "G2"), index=ids)
    return out


def group_table(d: pd.DataFrame, part: pd.Series, tag: str) -> pd.DataFrame:
    """발전소 행 [site_id, ts, cap, energy, kwh, GW..., hour, doy_*] → 묶음×시각 표."""
    x = d.assign(group=tag + ":" + d.site_id.map(part))
    for c in GW:
        x[c + "_w"] = x[c].astype("float64") * x.cap
    agg = x.groupby(["group", "ts"]).agg(
        cap_active=("cap", "sum"), pred=("kwh", "sum"), act=("energy", "sum"),
        hour=("hour", "first"), doy_sin=("doy_sin", "first"), doy_cos=("doy_cos", "first"),
        **{c + "_g": (c + "_w", "sum") for c in GW}).reset_index()
    for c in GW:
        agg[c + "_g"] = agg[c + "_g"] / agg.cap_active
    agg["cf1"] = agg.pred / agg.cap_active
    agg["y2"] = agg.act / agg.cap_active
    return agg


def main() -> None:
    with open(f"{P.PROC}/best_stage1_cfg.json", encoding="utf-8") as f:
        spec = json.load(f)
    cfg = spec["cfg"]
    print(f"1단계 설정: {spec['name']} {cfg}", flush=True)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    fc = P.load_forecasts("train")
    TR = P.train_frames(gen[gen.ts < CUTOFF], sites, fc, smp)
    excl = TR[17].exclude.to_numpy()
    ts = TR[17].ts

    # ---- 1단계 out-of-fold (시간순)
    oof = []
    for i, start in enumerate(FOLDS):
        end = FOLDS[i + 1] if i + 1 < len(FOLDS) else CUTOFF
        sel = ((ts >= start) & (ts < end)).to_numpy()
        tr_mask = (ts < start).to_numpy() & ~excl
        PRf = {r: TR[r][sel].reset_index(drop=True) for r in P.ROUNDS}
        kwh = P.train_predict(cfg, TR, PRf, tr_mask, smp)
        oof.append(PRf[17].assign(kwh=kwh))
        print(f"  OOF {start.date()} ~ {end.date()}: 학습 {tr_mask.sum():,} / 예측 {sel.sum():,}행", flush=True)
    oof = pd.concat(oof, ignore_index=True)
    oof = oof[~oof.exclude]                                  # 장애일은 묶음 합계에서도 제외

    parts = partitions(sites)
    tr2 = pd.concat([group_table(oof, p, k) for k, p in parts.items()], ignore_index=True)
    tr2 = tr2[tr2.cap_active > 0]
    w2 = tr2.ts.map(smp).to_numpy() * k_of(tr2.ts) * tr2.cap_active.to_numpy()
    m2 = P.fit(tr2[S2_FEATS].astype("float32"), tr2.y2.clip(0, 1.2), w2,
               params=S2_PARAMS, n_rounds=S2_ROUNDS)
    print(f"2단계 학습 {len(tr2):,}행 (묶음 구성 {len(parts)}종)", flush=True)

    # ---- 검증: 1단계 예측(저장본) + 검증 프레임의 묶음 피처
    pv = pd.read_parquet(f"{P.PROC}/val_pred_best_stage1.parquet")
    pv["ts"] = pv.ts.dt.as_unit("us")
    fr = P.site_frame(pv[["site_id", "ts", "energy"]], sites, fc, 17)
    fr["kwh"] = pv.kwh.to_numpy()
    day = fr[fr.elev > 0]

    rows, report = [], []
    for name, key in [("current_group", "cur"), ("한 묶음(참고 기준)", "all")]:
        part = parts[key]
        base = aggregate(pv, part)                           # 1단계 단순 합계
        g = group_table(day, part, key)
        g["fc2"] = np.clip(m2.predict(g[S2_FEATS].astype("float32")), 0, None) * g.cap_active
        g["group"] = g.group.str.split(":").str[1]
        st = base.merge(g[["group", "ts", "fc2"]], on=["group", "ts"], how="left")
        st["forecast"] = st.fc2.fillna(st.forecast)          # 야간 등은 1단계 값(0) 유지
        r1, r2 = settle(base, smp_df), settle(st, smp_df)
        hb = penalty_by_hour(st, smp_df)
        report.append((name, r1["W"], r2["W"], float(hb.loc[11:15, "share%"].sum())))
        rows.append((f"stack:{name}", f"1단계={spec['name']} + 묶음 합계 L1 보정", r2["S"], r2["W"], r2["R"], r2["AE"]))
        print(f"{name:20s} 1단계 합계 W={r1['W']/1e6:8.2f}M → 2단계 보정 W={r2['W']/1e6:8.2f}M "
              f"(Δ {(r2['W']-r1['W'])/1e6:+.2f}M)", flush=True)
    log_experiment(rows)
    imp = pd.Series(m2.feature_importance("gain"), index=S2_FEATS).sort_values(ascending=False)
    print("\n2단계 피처 중요도(gain 비율 %):", (imp / imp.sum() * 100).round(1).head(8).to_dict())


if __name__ == "__main__":
    main()
