"""2단계 로컬 검증: 2024-06-01 ~ 2025-05-31 (ts 2024-06-01 01:00 ~ 2025-06-01 00:00).

    python src/preprocess.py   # 선행
    python src/validate.py

실험
  A. baseline.py 방식 그대로 (raw 데이터, L2, 검증 직전 2년, current_group)
  B. 정제 데이터 + L1(MAE) 손실 + 가중치 train SMP×k×설비용량, current_group
  C. B 예측을 253곳 하나로 묶었을 때의 W (이론적 하한)
SMP는 train/smp.csv만 사용 (검증 구간도 학습 구간 안에 있음).
검증 구간 실적은 raw 발전량 그대로 쓰고, 그 시각에 행이 있는 발전소만 합산한다.
"""
from __future__ import annotations
import csv, datetime, importlib.util, os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import settle, penalty_by_hour, k_of
import features as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, PROC, OUTD = (os.path.join(ROOT, p) for p in ("data/raw", "data/processed", "outputs"))
SEED = 42
CUTOFF = pd.Timestamp("2024-06-01 01:00", tz="Asia/Seoul")
VAL_END = pd.Timestamp("2025-06-01 00:00", tz="Asia/Seoul")
ROUNDS = (10, 17)
# baseline.py 의 LGBMRegressor 설정을 네이티브 API 이름으로 옮긴 것 (sklearn 미설치)
LGB_PARAMS = dict(learning_rate=0.06, num_leaves=127, min_data_in_leaf=200,
                  bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                  verbose=-1, num_threads=0, seed=SEED, deterministic=True,
                  force_row_wise=True)
N_ROUNDS = 600


def fit(X, y, objective="regression", weight=None):
    ds = lgb.Dataset(X, y, weight=weight, free_raw_data=True)
    return lgb.train({**LGB_PARAMS, "objective": objective}, ds, num_boost_round=N_ROUNDS)


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("baseline", f"{RAW}/baseline.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def aggregate(d: pd.DataFrame, group_map: pd.Series) -> pd.DataFrame:
    """발전소별 [site_id, ts, energy, kwh] → 집합별 [group, ts, actual, forecast]."""
    d = d.assign(group=d.site_id.map(group_map))
    return (d.groupby(["group", "ts"], as_index=False)
              .agg(actual=("energy", "sum"), forecast=("kwh", "sum")))


def exp_baseline(sites, gen_raw, val_raw):
    """A: baseline.py 의 features·FEATS·하이퍼파라미터를 그대로 사용 (시드만 고정)."""
    bl = load_baseline_module()
    s = sites[["site_id", "current_group", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]]
    train_from = CUTOFF - pd.DateOffset(years=2)               # baseline: 평가 직전 2년
    tr = gen_raw[(gen_raw.ts >= train_from) & (gen_raw.ts < CUTOFF)]
    cols_a, cols_b = ["wa_station", "round", "ts"] + bl.WA_COLS, ["wb_station", "round", "ts"] + bl.WB_COLS
    fa = pd.read_parquet(f"{RAW}/train/forecast_wa.parquet", columns=cols_a)
    fb = pd.read_parquet(f"{RAW}/train/forecast_wb.parquet", columns=cols_b)
    preds = []
    for r in ROUNDS:
        d = bl.features(tr, s, fa, fb, None, r)
        d = d[d.elev > 0]
        y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
        m = fit(d[bl.FEATS].astype("float32"), y)
        v = bl.features(val_raw, s, fa, fb, None, r)
        p = np.where(v.elev.to_numpy() > 0, m.predict(v[bl.FEATS].astype("float32")), 0.0)
        preds.append(np.clip(p, 0, None) * v.cap.to_numpy())
        print(f"  A round={r} 학습 {len(d):,}행")
    return val_raw.assign(kwh=np.mean(preds, axis=0))


def exp_l1(sites, gen_proc, val_raw, smp_tr):
    """B: 정제 데이터 + L1 손실 + 가중치 SMP×k×설비용량. 학습은 CUTOFF 이전 전체."""
    tr = gen_proc[(gen_proc.ts < CUTOFF) & ~gen_proc.exclude]
    fa = pd.read_parquet(f"{PROC}/forecast_wa_train.parquet")
    fb = pd.read_parquet(f"{PROC}/forecast_wb_train.parquet")
    smp = smp_tr.set_index("ts").smp
    preds = []
    for r in ROUNDS:
        d = F.build(tr, sites, fa, fb, r)
        d = d[d.elev > 0]
        y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
        # 학습 가중치: 학습 구간 SMP(train/smp.csv) × k × 설비용량 (kWh 오차 스케일)
        w = d.ts.map(smp).to_numpy() * k_of(d.ts) * d.cap.to_numpy()
        m = fit(d[F.FEATS].astype("float32"), y, objective="l1", weight=w)
        v = F.build(val_raw, sites, fa, fb, r)
        p = np.where(v.elev.to_numpy() > 0, m.predict(v[F.FEATS].astype("float32")), 0.0)
        preds.append(np.clip(p, 0, None) * v.cap.to_numpy())
        print(f"  B round={r} 학습 {len(d):,}행")
    return val_raw.assign(kwh=np.mean(preds, axis=0))


def log_experiment(rows):
    os.makedirs(OUTD, exist_ok=True)
    path = f"{OUTD}/experiment_log.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "experiment", "change", "val_S", "val_W", "val_R", "val_AE_kwh"])
        for r in rows:
            w.writerow([datetime.date.today().isoformat(), *r])


def main() -> None:
    sites = pd.read_csv(f"{RAW}/sites.csv")
    smp_tr = pd.read_csv(f"{RAW}/train/smp.csv", parse_dates=["ts"])
    smp_tr["ts"] = smp_tr.ts.dt.tz_convert("Asia/Seoul")
    gen_raw = pd.read_parquet(f"{RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen_proc = pd.read_parquet(f"{PROC}/generation.parquet")
    gen_proc["ts"] = gen_proc.ts.dt.as_unit("us")
    val_raw = gen_raw[(gen_raw.ts >= CUTOFF) & (gen_raw.ts <= VAL_END)].reset_index(drop=True)
    print(f"검증 {val_raw.ts.min()} ~ {val_raw.ts.max()}, {len(val_raw):,}행, {val_raw.site_id.nunique()}곳")

    cur = sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"})
    one = pd.Series("ALL", index=sites.site_id)

    pa = exp_baseline(sites, gen_raw, val_raw)
    pb = exp_l1(sites, gen_proc, val_raw, smp_tr)
    os.makedirs(PROC, exist_ok=True)
    pa.to_parquet(f"{PROC}/val_pred_A.parquet", index=False)
    pb.to_parquet(f"{PROC}/val_pred_B.parquet", index=False)

    res = {
        "A baseline (current_group)": (pa, cur, "baseline.py 그대로, raw, L2, 직전 2년"),
        "B L1+SMP·k 가중 (current_group)": (pb, cur, "정제+L1+가중치 SMP·k·cap, 전체 기간"),
        "C B 예측, 253곳 한 묶음 (하한)": (pb, one, "B 예측 단일 집합 W (이론적 하한)"),
        "A 예측, 253곳 한 묶음 (참고)": (pa, one, "A 예측 단일 집합 W (참고)"),
    }
    rows, hours = [], {}
    for name, (p, gmap, desc) in res.items():
        agg = aggregate(p, gmap)
        r = settle(agg, smp_tr)
        rows.append((name, desc, r["S"], r["W"], r["R"], r["AE"]))
        hours[name] = penalty_by_hour(agg, smp_tr)
        print(f"{name:34s} S={r['S']/1e6:10.2f}M  W={r['W']/1e6:8.2f}M  "
              f"W/R={r['W']/r['R']*100:5.2f}%  AE={r['AE']/1e3:9.1f}MWh")
    print("\n시간대별 페널티 비중(%)")
    print(pd.DataFrame({k: v["share%"] for k, v in hours.items()}).round(1).to_string())
    log_experiment(rows)


if __name__ == "__main__":
    main()
