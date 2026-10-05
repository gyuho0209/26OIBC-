"""전처리: data/raw → data/processed.

    python src/preprocess.py

출력
- forecast_wa_{train,test}.parquet, forecast_wb_{train,test}.parquet
    · 물리적 범위로 clip, 중복 기온(max/min) 열 제거
    · 기압(wa_ground_press): 관측소별 학습 구간(train 예보) 0.1~99.9% 범위 밖 → NaN (학습·평가 동일 범위)
    · B 예보 대상일 2021-11-29 제외 (정각이 아닌 ts, 강수열 결측이 몰린 날)
- generation.parquet : [site_id, ts, energy, exclude, exclude_run]
    · 음수 → 0
    · exclude=True : '예보상 맑은 낮인데 하루 발전량이 0'인 발전소-일 (학습에서 제외)
    · exclude_run=True : exclude ∪ 'RUN_MIN_DAYS일 이상 연속 종일 0' 구간
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")

# 물리적 범위 (하한, 상한). None은 제한 없음.
CLIP_WA = {"wa_cloud": (0, 100), "wa_humidity": (0, 100), "wa_rain": (0, None),
           "wa_snow": (0, None), "wa_wind_speed": (0, 60), "wa_wind_dir": (0, 360),
           "wa_temp": (-40, 50)}
CLIP_WB = {"wb_cloud": (0, 100), "wb_rel_hum": (0, 100), "wb_uv_idx": (0, 15),
           "wb_vis": (0, 80), "wb_wind_speed": (0, 200), "wb_wind_gust_spd": (0, 300),
           "wb_wind_dir": (0, 360), "wb_ceiling": (0, None),
           **{c: (0, 100) for c in ["wb_precip_prob", "wb_rain_prob", "wb_snow_prob", "wb_ice_prob"]},
           **{c: (0, None) for c in ["wb_total_liq", "wb_rain", "wb_snow", "wb_ice"]}}
DROP_WA = ["wa_temp_max", "wa_temp_min"]
PRESS_Q = (0.001, 0.999)    # 관측소별 기압 허용 분위 범위
WB_BAD_DAYS = [pd.Timestamp("2021-11-29").date()]

CLEAR_CLOUD_MAX = 50.0     # 10~15시 평균 예보운량(A·B 평균, %) 이하면 '맑음'
CLEAR_HOURS = range(10, 16)
RUN_MIN_DAYS = 3           # 이 일수 이상 연속 종일 0이면 장애 구간으로 통째 제외


def target_date(ts: pd.Series) -> pd.Series:
    """우측닫힘 ts의 대상일 (00:00은 전날 24시)."""
    return (ts - pd.Timedelta(hours=1)).dt.date


def clip(d: pd.DataFrame, rules: dict, name: str) -> pd.DataFrame:
    for c, (lo, hi) in rules.items():
        if c not in d:
            continue
        n = int((d[c] < (lo if lo is not None else -np.inf)).sum()
                + (d[c] > (hi if hi is not None else np.inf)).sum())
        if n:
            print(f"  [{name}] {c}: {n}건 clip({lo}, {hi})")
        d[c] = d[c].clip(lo, hi)
    return d


def press_bounds() -> pd.DataFrame:
    """관측소별 학습 구간 기압 분위 범위 (train 예보, 두 round 합쳐서)."""
    p = pd.read_parquet(f"{RAW}/train/forecast_wa.parquet", columns=["wa_station", "wa_ground_press"])
    return p.groupby("wa_station").wa_ground_press.quantile(list(PRESS_Q)).unstack()


def mask_press(fa: pd.DataFrame, b: pd.DataFrame, name: str) -> pd.DataFrame:
    lo = fa.wa_station.map(b[PRESS_Q[0]])
    hi = fa.wa_station.map(b[PRESS_Q[1]])
    bad = (fa.wa_ground_press < lo) | (fa.wa_ground_press > hi)
    fa.loc[bad, "wa_ground_press"] = np.nan
    by = fa.loc[bad, "wa_station"].value_counts()
    print(f"  [wa_{name}] 기압 범위 밖 → NaN {int(bad.sum())}행 / {len(fa):,} "
          f"(WA034 {int(by.get('WA034', 0))}행, 상위: {by.head(3).to_dict()})")
    return fa


def forecasts() -> dict[str, pd.DataFrame]:
    out = {}
    pb = press_bounds()
    for part in ("train", "test"):
        fa = pd.read_parquet(f"{RAW}/{part}/forecast_wa.parquet").drop(columns=DROP_WA)
        fa = clip(fa, CLIP_WA, f"wa_{part}")
        fa = mask_press(fa, pb, part)
        fb = pd.read_parquet(f"{RAW}/{part}/forecast_wb.parquet")
        bad = target_date(fb.ts).isin(WB_BAD_DAYS) | (fb.ts.dt.minute != 0)
        if bad.any():
            print(f"  [wb_{part}] 제외 {int(bad.sum())}행 (대상일 {WB_BAD_DAYS}, 비정각 ts)")
        fb = clip(fb.loc[~bad].copy(), CLIP_WB, f"wb_{part}")
        fa.to_parquet(f"{OUT}/forecast_wa_{part}.parquet", index=False)
        fb.to_parquet(f"{OUT}/forecast_wb_{part}.parquet", index=False)
        out[f"wa_{part}"], out[f"wb_{part}"] = fa, fb
    return out


def generation(fa: pd.DataFrame, fb: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    g = pd.read_parquet(f"{RAW}/train/generation.parquet")
    neg = g.energy < 0
    print(f"  [generation] 음수 {int(neg.sum())}건 → 0")
    g["energy"] = g.energy.clip(lower=0)
    g["d"] = target_date(g.ts)

    day = g.groupby(["site_id", "d"]).agg(e=("energy", "sum"), n=("energy", "size")).reset_index()
    zero = day[(day.e == 0) & (day.n == 24)]

    # 대상일 10~15시 예보운량: round=17 (전일 17시 발행) 기준, 없으면 round=10
    def daily_cloud(f, st, col):
        x = f[f.ts.dt.hour.isin(CLEAR_HOURS)].assign(d=lambda v: target_date(v.ts))
        x = x.groupby([st, "d", "round"])[col].mean().unstack("round")
        return x[17].fillna(x[10]).rename(col)
    ca = daily_cloud(fa, "wa_station", "wa_cloud")
    cb = daily_cloud(fb, "wb_station", "wb_cloud")
    z = (zero.merge(sites[["site_id", "wa_station", "wb_station"]], on="site_id")
             .merge(ca.reset_index(), on=["wa_station", "d"], how="left")
             .merge(cb.reset_index(), on=["wb_station", "d"], how="left"))
    z["cloud"] = z[["wa_cloud", "wb_cloud"]].mean(axis=1)
    z["clear"] = z.cloud <= CLEAR_CLOUD_MAX
    excl = z.loc[z.clear, ["site_id", "d"]].assign(exclude=True)

    # 연속 RUN_MIN_DAYS일 이상 종일 0인 구간 = 장애로 보고 날씨와 무관하게 통째로 제외
    zd = zero.assign(dt=pd.to_datetime(zero.d)).sort_values(["site_id", "dt"])
    zd["run"] = (zd.groupby("site_id").dt.diff() != pd.Timedelta("1D")).cumsum()
    zd["run_len"] = zd.groupby("run").dt.transform("size")
    excl_run = zd.loc[zd.run_len >= RUN_MIN_DAYS, ["site_id", "d"]].assign(exclude_run=True)

    g = g.merge(excl, on=["site_id", "d"], how="left").merge(excl_run, on=["site_id", "d"], how="left")
    g["exclude"] = g.exclude.fillna(False).astype(bool)            # 기준1: 맑은 날 종일 0
    g["exclude_run"] = g.exclude_run.fillna(False).astype(bool) | g.exclude   # 기준1 ∪ 기준2
    print(f"  [generation] 종일 0인 발전소-일 {len(zero)}개 중 맑은 날 {len(excl)}개 제외 "
          f"({excl.site_id.nunique()}곳, {int(g.exclude.sum()):,}행), "
          f"흐린 날·예보없음 {int((~z.clear).sum())}개 유지")
    n_run = g.loc[g.exclude_run].groupby(["site_id", "d"]).ngroups
    print(f"  [generation] + 연속 {RUN_MIN_DAYS}일 이상 0 구간: 합계 {n_run}개 발전소-일 "
          f"({g.loc[g.exclude_run].site_id.nunique()}곳, {int(g.exclude_run.sum()):,}행) → exclude_run")
    g = g.drop(columns="d")
    g.to_parquet(f"{OUT}/generation.parquet", index=False)
    return g


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    sites = pd.read_csv(f"{RAW}/sites.csv")
    f = forecasts()
    generation(f["wa_train"], f["wb_train"], sites)


if __name__ == "__main__":
    main()
