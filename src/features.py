"""피처 생성.

각 피처의 '생성 시각'(예측시점 = 대상일 전일 17:00 KST 기준 사용 가능 여부):
- 예보 round=10 변수 : 대상일 전일 10:00 KST 발행 → 사용 가능
- 예보 round=17 변수 : 대상일 전일 17:00 KST 발행 → 사용 가능 (주최 측 답변 전까지 허용으로 간주)
- 태양 고도·방위·cosz, 연중일, 시각 : 시각으로부터 계산되는 결정적 값 → 언제든 사용 가능
- 설비용량, 위경도 : 정적 메타(sites.csv) → 사용 가능
- 발전량·실측기상·SMP : 피처로 쓰지 않음 (발전량은 타깃, SMP는 학습 가중치로만 사용)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# 기압(wa_ground_press)은 평가 구간 WA034 이상값(<950 hPa) 때문에 제외.
WA_COLS = ["wa_cloud", "wa_temp", "wa_humidity", "wa_rain", "wa_wind_speed"]
WB_COLS = ["wb_cloud", "wb_temp", "wb_rel_hum", "wb_uv_idx", "wb_precip_prob",
           "wb_total_liq", "wb_vis", "wb_wind_speed", "wb_dew_point"]
GEO_COLS = ["elev", "azim", "cosz", "doy_sin", "doy_cos", "hour", "cap", "lat", "lon"]
FEATS = WA_COLS + WB_COLS + GEO_COLS


def solar(ts: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray):
    """태양 고도·방위 (NOAA 근사, 도). baseline.py와 동일. ts 우측닫힘 → 구간 중앙(-30분)."""
    doy = ts.dayofyear.to_numpy()
    hour = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g)
                       - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    decl = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g)
            - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
            - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    tst = (hour - 0.5) * 60 + eqtime + 4 * (lon - 135.0)
    ha = np.radians(tst / 4.0 - 180.0)
    la = np.radians(lat)
    cosz = np.clip(np.sin(la)*np.sin(decl) + np.cos(la)*np.cos(decl)*np.cos(ha), -1, 1)
    elev = 90.0 - np.degrees(np.arccos(cosz))
    az = np.degrees(np.arctan2(-np.sin(ha),
                               np.tan(decl)*np.cos(la) - np.sin(la)*np.cos(ha))) % 360
    return elev.astype("float32"), az.astype("float32"), cosz.astype("float32")


def build(base: pd.DataFrame, sites: pd.DataFrame, fa: pd.DataFrame,
          fb: pd.DataFrame, r: int) -> pd.DataFrame:
    """base[site_id, ts, ...]에 round=r 예보와 태양기하를 붙인다."""
    d = base.merge(sites[["site_id", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]],
                   on="site_id", how="left")
    # 예보 round=r : 전일 r시 발행
    d = d.merge(fa.loc[fa["round"] == r, ["wa_station", "ts"] + WA_COLS],
                on=["wa_station", "ts"], how="left")
    d = d.merge(fb.loc[fb["round"] == r, ["wb_station", "ts"] + WB_COLS],
                on=["wb_station", "ts"], how="left")
    ts = pd.DatetimeIndex(d.ts)
    # 결정적 계산값
    d["elev"], d["azim"], d["cosz"] = solar(ts, d.lat.to_numpy(), d.lon.to_numpy())
    doy = ts.dayofyear.to_numpy()
    d["doy_sin"] = np.sin(2*np.pi*doy/365.25).astype("float32")
    d["doy_cos"] = np.cos(2*np.pi*doy/365.25).astype("float32")
    d["hour"] = ts.hour.to_numpy().astype("int8")
    # 정적 메타
    d["cap"] = d.capacity_kw.astype("float32")
    return d
