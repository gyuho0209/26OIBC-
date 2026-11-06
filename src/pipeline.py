"""2단계 공통 파이프라인: 예보 정리 → 피처 → 1단계(발전소별) 학습·예측.

피처 생성 시각 (예측시점 = 대상일 D 전일 17:00 KST)
- round r 예보값 (r=10, 17)        : D-1 r:00 발행 → 사용 가능
- 대체값: round 17 결측 → round 10 : D-1 10:00 발행 → 사용 가능 (반대 방향도 동일 시점 이전)
- 대체값: A 결측 → B (같은 round)  : 같은 발행 시각 → 사용 가능
- *_m2 (ts와 ts-1 예보 평균)        : ts-1이 D 01:00의 직전(D-1 24:00)이면 D-2 발행분 → 더 이른 정보, 사용 가능
- *_lead1 (ts+1 예보)               : 같은 대상일 안에서만 계산 (D+1 예보는 D 발행이라 금지) → 사용 가능
- *_day (대상일 10~15시 평균 예보운량) : 같은 발행분 → 사용 가능
- *_fleet (같은 시각 전체 지점 평균)  : 같은 발행분 → 사용 가능
- *_cloud_nbr (같은 시각, 같은 제공사 반경 50 km 안 다른 지점의 _m2 운량 평균), *_cloud_nbrdiff (자기 _m2 − nbr)
                                     : 같은 발행분 → 사용 가능. 지점 위치는 sites.csv 소속 발전소 좌표 중앙값(정적 메타)
                                       load_forecasts(..., nbr=True)일 때만 계산 (cfg "nbr" 실험 전용, cv3_nbr).
                                       기본(E4·train_final 경로)은 지점 간 거리를 계산하지 않고 NaN으로 둔다
- wa_ground_press(_m2) : round r 예보 기압 (관측소별 학습구간 0.1~99.9% 밖은 NaN, 전처리)
- wa_ground_press_d24  : 기압(ts) − 기압(ts−24h). ts−24h는 전날 대상일 예보(D-2 발행) → 사용 가능.
                         관측소별 고정 오프셋(2026-01-24 정의 변경 의심)에 영향받지 않음
- 예보 불확실성 (모두 round 17 = D-1 17:00 발행분, 또는 round 10 = D-1 10:00 발행분과의 차이 → 사용 가능)
    cloud_abdiff        : |A 운량 − B 운량| (같은 시각)
    *_d0, *_prob*_d     : round 17 − round 10 (운량 원값, 강수확률 원값·ts/ts-1 평균)
    *_cloud_fstd        : 같은 시각 전체 지점 운량의 표준편차
    *_cloud_dstd        : 같은 지점, 대상일 10~15시 운량의 표준편차
- ghi_cs (Haurwitz 청천일사량)       : 태양고도만으로 계산하는 순수 수식 → 언제든 사용 가능
- 태양기하·달력·설비용량·위경도      : 결정적 값/정적 메타 → 사용 가능
- is_weekend (대상일 = ts−1h 날짜가 토·일이면 1) : ts만으로 계산하는 달력 값 → 사용 가능. 공휴일 미사용 (cfg "weekend")
- SMP : 피처로 쓰지 않음. 학습 가중치로만 train/smp.csv 사용.
학습 목표: 기본 = 이용률(0~1.2, E4·train_final). cfg "target": "cs"면 청천 기준 비율 r = 이용률 ÷ max(ghi_cs/1000, 0.05)
  (0~3, 가중치 × 분모, 예측은 r̂ × 분모를 0~1.2로 자름. 실험 전용, cv3_cstarget). 분모 ghi_cs는 태양 계산 값 → 사용 가능.
  cfg "target": "cskt"면 분모만 max(ghi_cs/1000 × kt, 0.05), kt = gfs_kt(NaN이면 1 → cs와 같음). 나머지는 cs와 같다
  ([P6], cv3_p6). gfs_kt는 GFS 사각형 하나의 값(원천 시각 −665분, 모든 발전소에 같은 값)이라 피처에 있어야 한다(누출 검사 범위).
위 생성 시각은 leakcheck.assert_no_leak 으로 자동 검사한다 (train_predict 시작 시, 기준 cfg["cutoff"] 기본 "17:00").
  관측소 단위 원천 시각: prep_station → 발전소 단위: site_src / src_maps → 프레임 dict의 "src" 키.
원천 종류(평가 구간에 제공되는 데이터인지)는 site_kind / kind_maps 에 열 이름별로 등록하고,
  같은 지점(check_no_leak)에서 leakcheck.assert_kinds 로 검사한다. 실험 열은 cfg["extra_kind"].
[P8] 교사 전용 예외: cfg["teacher_obs"] = {"cols": obs_ 실측 열, "before": fold 시작}가 있을 때만 그 열(종류 observed_weather)을
  누출 검사에서 빼고, 학습·예측 프레임이 모두 before 이전 행인지 확인한다. 학생·G2·제출 경로 cfg에는 이 키가 없다 (cv3_p8).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

import features as F
import leakcheck as LC
from scoring import k_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, PROC = os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "processed")
SEED = 42
ROUNDS = (10, 17)
ALT = {17: 10, 10: 17}

WA_BASE = ["wa_cloud", "wa_temp", "wa_humidity", "wa_rain", "wa_wind_speed"]
WB_BASE = list(F.WB_COLS)
FC_BASE = WA_BASE + WB_BASE
PRESS = "wa_ground_press"
# A 결측 시 B로 대체 (열, 배율). 풍속 B는 km/h → m/s
A2B = {"wa_cloud": ("wb_cloud", 1.0), "wa_temp": ("wb_temp", 1.0),
       "wa_humidity": ("wb_rel_hum", 1.0), "wa_rain": ("wb_total_liq", 1.0),
       "wa_wind_speed": ("wb_wind_speed", 1 / 3.6)}

GEO = list(F.GEO_COLS)
CAL = ["is_weekend"]                                 # 실험용 달력 피처 (cfg "weekend"), E4에는 없음
M2 = [c + "_m2" for c in FC_BASE]
CS = ["ghi_cs", "ghi_cs_clr_a", "ghi_cs_clr_b"]
CTX = ["wa_cloud_lead1", "wb_cloud_lead1", "wa_cloud_day", "wb_cloud_day",
       "wa_cloud_fleet", "wb_cloud_fleet"]
PRESS_FEATS = {"raw": [PRESS, PRESS + "_m2"], "d24": [PRESS + "_d24"]}
UNC_ST = ["wa_cloud_fstd", "wb_cloud_fstd", "wa_cloud_dstd", "wb_cloud_dstd"]
# A·B 전용 모델: A↔B 대체 전 빈칸 판단에 쓰는 열과 표시 열 (표시 열은 피처가 아님)
A_SRC_COLS = list(A2B) + [a + "_m2" for a in A2B] + ["wa_cloud_lead1", "wa_cloud_day", "wa_cloud_fleet"]
B_SRC_COLS = ["wb_cloud", "wb_cloud_m2", "wb_cloud_lead1", "wb_cloud_day", "wb_cloud_fleet"]
SRC_FLAGS = ["a_src_missing", "b_src_missing"]
UNC = {"ab": ["cloud_abdiff"],
       "rd": ["wa_cloud_d0", "wb_cloud_d0", "wb_precip_prob_d0", "wb_precip_prob_m2_d"],
       "sp": UNC_ST}
# 지역 문맥 (2026-10-08 사양 고정): 같은 제공사 다른 관측소 중 반경 NBR_KM 안의 _m2 운량 단순 평균과 자기 값과의 차이
NBR_KM = 50.0
NBR = ["wa_cloud_nbr", "wb_cloud_nbr", "wa_cloud_nbrdiff", "wb_cloud_nbrdiff"]
FC_ALL = FC_BASE + M2 + ["wa_cloud_lead1", "wb_cloud_lead1", "wa_cloud_day",
                         "wb_cloud_day", "wa_cloud_fleet", "wb_cloud_fleet",
                         PRESS, PRESS + "_m2", PRESS + "_d24"] + NBR

LGB_PARAMS = dict(learning_rate=0.06, num_leaves=127, min_data_in_leaf=200,
                  bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                  verbose=-1, num_threads=0, seed=SEED, deterministic=True,
                  force_row_wise=True)
N_ROUNDS = 600
CS_FLOOR, CS_RATIO_MAX = 0.05, 3.0                   # 청천 기준 목표(cfg "target": "cs"): 분모 하한, 목표 r 상한


def target_date(ts):
    return (ts - pd.Timedelta(hours=1)).dt.date


# ---------------------------------------------------------------- 예보 정리
_NBR_CACHE: dict = {}


def station_neighbors(st: str, stations: list) -> np.ndarray:
    """지점 × 지점 이웃 행렬(0/1): 같은 제공사(st 열), 반경 NBR_KM 안, 자기 제외.
    지점 위치 = sites.csv에서 그 지점에 속한 발전소 좌표(lat, lon)의 중앙값. 지점 사이 상대 거리만 쓰고 원래 위치는 복원하지 않음.
    sites.csv에 없는 지점(합성 테스트 등)은 이웃 없음 → nbr = NaN."""
    key = (st, tuple(stations))
    if key not in _NBR_CACHE:
        s = pd.read_csv(os.path.join(RAW, "sites.csv"))
        pos = s.groupby(st)[["lat", "lon"]].median().reindex(stations)
        la, lo = np.radians(pos.lat.to_numpy()), np.radians(pos.lon.to_numpy())
        a = (np.sin((la[:, None] - la[None, :]) / 2) ** 2
             + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2)
        D = 6371.0 * 2 * np.arcsin(np.sqrt(a))
        W = (D <= NBR_KM) & ~np.eye(len(stations), dtype=bool)        # NaN 거리는 False
        _NBR_CACHE[key] = W.astype("float64")
    return _NBR_CACHE[key]


def prep_station(f: pd.DataFrame, st: str, cols: list[str], r: int,
                 nbr: bool = False) -> tuple[pd.DataFrame, dict]:
    """지점×시각 연속 격자에 round r 예보를 놓고, 결측은 다른 round로 채운 뒤 파생열 생성.
    nbr=False(기본)면 지역 문맥 열(_nbr, _nbrdiff)은 NaN이고 station_neighbors(지점 간 거리)를 부르지 않는다.
    반환: (프레임, {열: 원천 시각 최댓값(대상일 0시 기준 분)})."""
    grid = pd.date_range(f.ts.min(), f.ts.max(), freq="h").as_unit("us")
    stations = sorted(f[st].unique())
    idx = pd.MultiIndex.from_product([stations, grid], names=[st, "ts"])
    main = f[f["round"] == r].set_index([st, "ts"])[cols].reindex(idx)
    alt = f[f["round"] == ALT[r]].set_index([st, "ts"])[cols].reindex(idx)
    d = main.combine_first(alt).reset_index()       # 셀 단위로 round r 우선, 없으면 다른 round
    g = d.groupby(st, sort=False)
    for c in cols:                                   # ts와 ts-1 평균 (우측닫힘 1시간 누적에 맞춤)
        prev = g[c].shift(1)
        d[c + "_m2"] = np.where(prev.isna(), d[c], (d[c] + prev) / 2)
    cloud = cols[0]
    day = target_date(d.ts)
    d[cloud + "_lead1"] = d.groupby([d[st], day], sort=False)[cloud].shift(-1)   # 같은 대상일 안에서만
    mid = d[cloud].where(d.ts.dt.hour.between(10, 15))
    d[cloud + "_day"] = mid.groupby([d[st], day]).transform("mean")
    d[cloud + "_fleet"] = d.groupby("ts")[cloud + "_m2"].transform("mean")
    d[cloud + "_fstd"] = d.groupby("ts")[cloud].transform("std")           # 같은 시각 지점 간 표준편차
    d[cloud + "_dstd"] = mid.groupby([d[st], day]).transform("std")         # 대상일 10~15시 표준편차
    if nbr:                                          # 지역 문맥(cfg "nbr" 실험만): 같은 ts, 반경 NBR_KM 안 다른 지점 _m2 평균
        W = station_neighbors(st, stations)
        m2 = d[cloud + "_m2"].to_numpy(dtype="float64").reshape(len(stations), len(grid))   # d는 지점 순 × 시각 순
        ok = ~np.isnan(m2)
        den = W @ ok
        d[cloud + "_nbr"] = np.where(den > 0, (W @ np.where(ok, m2, 0.0)) / np.maximum(den, 1.0), np.nan).ravel()
        d[cloud + "_nbrdiff"] = d[cloud + "_m2"] - d[cloud + "_nbr"]
    else:                                            # E4 경로: 지점 간 거리 계산 없음 (열 순서 유지용 NaN)
        d[cloud + "_nbr"] = np.nan
        d[cloud + "_nbrdiff"] = np.nan
    if PRESS in cols:                                # 격자가 연속 1시간이라 shift(24) = ts-24h
        d[PRESS + "_d24"] = d[PRESS] - g[PRESS].shift(24)
    assert (d[st].to_numpy() == np.repeat(np.array(stations, dtype=object), len(grid))).all()
    return d, _station_src(d, main, alt, cols, r, (len(stations), len(grid)))


def _shift2(a: np.ndarray, k: int) -> np.ndarray:
    """(관측소 × 시각) 배열을 시각 축으로 k칸 이동, 빈 칸은 NaN. k>0: ts−k 값, k<0: ts+|k| 값."""
    out = np.full(a.shape, np.nan)
    if k > 0:
        out[:, k:] = a[:, :-k]
    else:
        out[:, :k] = a[:, -k:]
    return out


def _station_src(d, main, alt, cols, r, shape) -> dict:
    """prep_station 각 열의 원천 시각(대상일 0시 기준 분) 최댓값. 값 계산에는 관여하지 않는다.
    기본 열: 그 칸에 실제로 들어간 예보의 발행 시각 (round r, 빈칸을 ALT[r]로 채웠으면 ALT[r] 발행 시각).
    파생 열: 계산에 쓴 칸들 중 가장 늦은 원천 시각. 이전 대상일의 칸은 1440분(하루)을 빼서 현재 대상일 기준으로."""
    R = lambda a: np.asarray(a, dtype="float64").reshape(shape)
    day = R((d.ts.dt.tz_localize(None) - pd.Timedelta(hours=1)).to_numpy().astype("datetime64[D]").astype(np.int64))
    hour = R(d.ts.dt.hour.to_numpy())
    val = {c: R(d[c].to_numpy(dtype="float64")) for c in d.columns if c not in (d.columns[0], "ts")}
    S = {}
    for c in cols:
        s = R(np.where(main[c].notna().to_numpy(), LC.issue_minutes(r),
                       np.where(alt[c].notna().to_numpy(), LC.issue_minutes(ALT[r]), np.nan)))
        S[c] = s
        prev_s = _shift2(s, 1) - 1440 * (day - _shift2(day, 1))           # ts−1 칸 (전날 대상일이면 −1440)
        S[c + "_m2"] = np.where(np.isnan(_shift2(val[c], 1)), s, np.fmax(s, prev_s))
    cloud = cols[0]
    s = S[cloud]
    S[cloud + "_lead1"] = np.where(_shift2(day, -1) == day, _shift2(s, -1), np.nan)   # 같은 대상일의 ts+1만
    mid = (hour >= 10) & (hour <= 15) & ~np.isnan(val[cloud])
    key = [np.repeat(np.arange(shape[0]), shape[1]), day.ravel()]
    dmax = R(pd.Series(np.where(mid, s, np.nan).ravel()).groupby(key).transform("max").to_numpy())
    S[cloud + "_day"] = S[cloud + "_dstd"] = dmax                         # 대상일 10~15시 칸들
    m2 = np.where(~np.isnan(val[cloud + "_m2"]), S[cloud + "_m2"], np.nan)
    S[cloud + "_fleet"] = np.broadcast_to(pd.DataFrame(m2).max(axis=0).to_numpy(), shape)   # 같은 ts 전 관측소
    S[cloud + "_nbr"] = S[cloud + "_fleet"]           # 같은 ts 이웃 지점의 _m2 → 전 관측소 최댓값으로 보수적으로
    S[cloud + "_nbrdiff"] = np.fmax(S[cloud + "_m2"], S[cloud + "_nbr"])
    raw = np.where(~np.isnan(val[cloud]), s, np.nan)
    S[cloud + "_fstd"] = np.broadcast_to(pd.DataFrame(raw).max(axis=0).to_numpy(), shape)
    if PRESS in cols:
        S[PRESS + "_d24"] = np.fmax(S[PRESS], _shift2(S[PRESS], 24) - 1440)  # ts−24h = 전날 대상일
    out = {}
    for c, s in S.items():
        has = ~np.isnan(val[c])
        if (has & np.isnan(s)).any():
            raise AssertionError(f"원천 시각 계산 누락: {c}")
        out[c] = int(s[has].max()) if has.any() else None
    return out


# 2025-04~09 B 예보 시정의 거친 해상도 (마일 단위 계단값, km)
VIS_COARSE_KM = np.array([0.0, 0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10]) * 1.609344


def coarsen_vis(v: pd.Series) -> pd.Series:
    """wb_vis를 가장 가까운 거친 계단값으로 (10마일 초과는 10마일). NaN 유지."""
    x = v.to_numpy(dtype="float64")
    idx = np.abs(np.nan_to_num(x)[:, None] - VIS_COARSE_KM[None, :]).argmin(axis=1)
    return pd.Series(np.where(np.isnan(x), np.nan, VIS_COARSE_KM[idx]), index=v.index)


def load_forecasts(part: str, vis: str | None = None, nbr: bool = False) -> dict:
    """{r: (A_station_frame, B_station_frame), "src": {r: {열: 원천 시각}}, "nbr": nbr}. vis="coarse"면 wb_vis를 거친 해상도로 통일.
    nbr=True일 때만 지역 문맥 열을 계산한다 (cfg "nbr" 실험 전용). 기본은 지점 간 거리를 계산하지 않음."""
    fa = pd.read_parquet(f"{PROC}/forecast_wa_{part}.parquet")
    fb = pd.read_parquet(f"{PROC}/forecast_wb_{part}.parquet")
    if vis == "coarse":
        fb["wb_vis"] = coarsen_vis(fb.wb_vis)
    out, src = {}, {}
    for r in ROUNDS:
        (A, sa), (B, sb) = (prep_station(fa, "wa_station", WA_BASE + [PRESS], r, nbr=nbr),
                            prep_station(fb, "wb_station", WB_BASE, r, nbr=nbr))
        out[r], src[r] = (A, B), {**sa, **sb}
    out["src"] = src
    out["nbr"] = bool(nbr)
    return out


# ---------------------------------------------------------------- 청천일사 (Haurwitz)
def _cosz(doy, hour, lat, lon):
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g)
                       - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    decl = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g)
            - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
            - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    ha = np.radians((hour * 60 + eqtime + 4 * (lon - 135.0)) / 4.0 - 180.0)
    la = np.radians(lat)
    return np.sin(la)*np.sin(decl) + np.cos(la)*np.cos(decl)*np.cos(ha)


def ghi_clear_hourly(ts: pd.DatetimeIndex, lat, lon) -> np.ndarray:
    """우측닫힘 1시간 평균 청천 GHI (W/m²). Haurwitz: 1098·cosz·exp(-0.057/cosz). 10분 간격 6점 평균."""
    doy = ts.dayofyear.to_numpy().astype("float64")
    h_end = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0
    acc = np.zeros(len(ts))
    for off in (55, 45, 35, 25, 15, 5):
        cz = _cosz(doy, h_end - off / 60.0, lat, lon)
        acc += np.where(cz > 0.01, 1098.0 * cz * np.exp(-0.057 / np.maximum(cz, 0.01)), 0.0)
    return (acc / 6).astype("float32")


# ---------------------------------------------------------------- 발전소 단위 피처
def site_frame(base: pd.DataFrame, sites: pd.DataFrame, fc: dict, r: int) -> pd.DataFrame:
    """base[site_id, ts, ...] + round r 예보(대체 규칙 적용) + 파생 피처."""
    A, B = fc[r]
    d = base.merge(sites[["site_id", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]],
                   on="site_id", how="left")
    d = d.merge(A, on=["wa_station", "ts"], how="left").merge(B, on=["wb_station", "ts"], how="left")
    # A·B 전용 모델용 빈칸 표시 (피처 아님): A↔B 대체 '전'에 A 기본·파생 / B 운량·파생이 비었는지
    d["a_src_missing"] = d[A_SRC_COLS].isna().any(axis=1)
    d["b_src_missing"] = d[B_SRC_COLS].isna().any(axis=1)
    for a, (b, s) in A2B.items():                       # A 없으면 B
        for suf in ("", "_m2"):
            d[a + suf] = d[a + suf].fillna(d[b + suf] * s)
    for c in ("lead1", "day", "fleet", "nbr", "nbrdiff"):
        d[f"wa_cloud_{c}"] = d[f"wa_cloud_{c}"].fillna(d[f"wb_cloud_{c}"])
    ts = pd.DatetimeIndex(d.ts)
    lat, lon = d.lat.to_numpy(), d.lon.to_numpy()
    d["elev"], d["azim"], d["cosz"] = F.solar(ts, lat, lon)
    doy = ts.dayofyear.to_numpy()
    d["doy_sin"] = np.sin(2*np.pi*doy/365.25).astype("float32")
    d["doy_cos"] = np.cos(2*np.pi*doy/365.25).astype("float32")
    d["hour"] = ts.hour.to_numpy().astype("int8")
    d["is_weekend"] = ((ts - pd.Timedelta(hours=1)).dayofweek >= 5).astype("int8")   # 대상일(ts−1h) 토·일
    d["cap"] = d.capacity_kw.astype("float32")
    d["ghi_cs"] = ghi_clear_hourly(ts, lat, lon)
    d["ghi_cs_clr_a"] = d.ghi_cs * (1 - d.wa_cloud_m2 / 100)
    d["ghi_cs_clr_b"] = d.ghi_cs * (1 - d.wb_cloud_m2 / 100)
    d["cloud_abdiff"] = (d.wa_cloud - d.wb_cloud).abs()
    keep = ["site_id", "ts", "elev"] + [c for c in base.columns if c not in ("site_id", "ts")]
    cols = list(dict.fromkeys(keep + FC_ALL + GEO + CAL + CS + UNC_ST + ["cloud_abdiff"] + SRC_FLAGS))
    out = d[cols].copy()
    # 한 번에 float32로 (열마다 바꾸면 블록이 조각나 both_frame에서 PerformanceWarning). 값·열 순서는 같음
    out = out.astype({c: "float32" for c in FC_ALL + CS + UNC_ST + ["cloud_abdiff"]})
    return out


def both_frame(f17: pd.DataFrame, f10: pd.DataFrame) -> pd.DataFrame:
    """round 17 프레임 + round 10 예보열(_r10) + 차이(_d). 두 프레임은 같은 base 순서."""
    extra = f10[FC_ALL + [c for c in SRC_FLAGS if c in f10]].add_suffix("_r10").reset_index(drop=True)
    d = pd.concat([f17.reset_index(drop=True), extra], axis=1)
    new = {}                                         # 차이 열은 모아서 한 번에 붙임 (열 하나씩 넣으면 조각화 경고)
    for c in ("wa_cloud_m2", "wb_cloud_m2", "wb_uv_idx_m2", "wa_temp_m2", "wb_precip_prob_m2"):
        new[c + "_d"] = d[c] - d[c + "_r10"]
    for c in ("wa_cloud", "wb_cloud", "wb_precip_prob"):
        new[c + "_d0"] = d[c] - d[c + "_r10"]
    return pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)


def site_src(s: dict) -> dict:
    """관측소 단위 원천 시각(한 round) → site_frame 열 이름별 원천 시각. site_frame의 대체·파생 규칙을 그대로 따른다."""
    m = dict(s)
    for a, (b, _) in A2B.items():                       # A 없으면 B로 채움 → 둘 중 늦은 쪽
        for suf in ("", "_m2"):
            m[a + suf] = LC.mx(s.get(a + suf), s.get(b + suf))
    for c in ("lead1", "day", "fleet", "nbr", "nbrdiff"):
        m[f"wa_cloud_{c}"] = LC.mx(s.get(f"wa_cloud_{c}"), s.get(f"wb_cloud_{c}"))
    m["ghi_cs_clr_a"], m["ghi_cs_clr_b"] = m["wa_cloud_m2"], m["wb_cloud_m2"]
    m["cloud_abdiff"] = LC.mx(m["wa_cloud"], m["wb_cloud"])
    for c in GEO + CAL + ["ghi_cs"]:
        m[c] = LC.STATIC
    return m


def src_maps(fsrc: dict) -> dict:
    """{10: round 10 프레임 열별, 17: round 17 프레임 열별, "both": both_frame 열별} 원천 시각."""
    m10, m17 = site_src(fsrc[10]), site_src(fsrc[17])
    both = dict(m17)
    both.update({c + "_r10": m10[c] for c in FC_ALL})
    for c in ("wa_cloud_m2", "wb_cloud_m2", "wb_uv_idx_m2", "wa_temp_m2", "wb_precip_prob_m2"):
        both[c + "_d"] = LC.mx(m17[c], m10[c])
    for c in ("wa_cloud", "wb_cloud", "wb_precip_prob"):
        both[c + "_d0"] = LC.mx(m17[c], m10[c])
    return {10: m10, 17: m17, "both": both}


def _kinds(*vals) -> tuple:
    """원천 종류 합집합 (leakcheck에 적힌 순서)."""
    s = {k for v in vals for k in LC.kinds_of(v)}
    order = LC.ALLOWED_KINDS + LC.FORBIDDEN_KINDS
    return tuple(sorted(s, key=lambda k: order.index(k) if k in order else len(order)))


def site_kind() -> dict:
    """site_frame 열 이름별 원천 종류. site_src와 같은 대체·파생 규칙, round와 무관. 파생 열은 재료의 종류를 모두 적는다."""
    A, B = ("forecast_A",), ("forecast_B",)
    geo = _kinds("solar_calc", "calendar", "site_static")   # 태양 위치·청천일사 = 수식(ts, 위경도)
    m = {}
    for kind, cols in ((A, WA_BASE), (B, WB_BASE)):  # 관측소 단위 (prep_station)
        for c in cols:
            m[c] = m[c + "_m2"] = kind
        cloud = cols[0]
        for s in ("lead1", "day", "fleet", "fstd", "dstd"):
            m[f"{cloud}_{s}"] = kind
        for s in ("nbr", "nbrdiff"):                 # 지점 위치 = sites.csv 소속 발전소 좌표 중앙값
            m[f"{cloud}_{s}"] = _kinds(kind, "site_static")
    for c in (PRESS, PRESS + "_m2", PRESS + "_d24"):  # 전처리: 관측소별 학습 구간 0.1~99.9% 밖 → NaN
        m[c] = ("forecast_A", "train_stat")
    for a, (b, _) in A2B.items():                    # A 없으면 B로 채움 → 둘 다
        for suf in ("", "_m2"):
            m[a + suf] = _kinds(m[a + suf], m[b + suf])
    for c in ("lead1", "day", "fleet", "nbr", "nbrdiff"):
        m[f"wa_cloud_{c}"] = _kinds(m[f"wa_cloud_{c}"], m[f"wb_cloud_{c}"])
    for c in ("elev", "azim", "cosz", "ghi_cs"):
        m[c] = geo
    for c in ("doy_sin", "doy_cos", "hour", *CAL):
        m[c] = ("calendar",)
    for c in ("cap", "lat", "lon"):
        m[c] = ("site_static",)
    m["ghi_cs_clr_a"], m["ghi_cs_clr_b"] = _kinds(geo, m["wa_cloud_m2"]), _kinds(geo, m["wb_cloud_m2"])
    m["cloud_abdiff"] = _kinds(m["wa_cloud"], m["wb_cloud"])
    for c in ("energy", "y"):                        # 피처 아님(타깃). 피처로 넣으면 금지 종류로 실패
        m[c] = ("actual_energy",)
    return m


def kind_maps() -> dict:
    """{10:, 17:, "both":} 열별 원천 종류. src_maps와 같은 구조."""
    m = site_kind()
    both = dict(m)
    both.update({c + "_r10": m[c] for c in FC_ALL})
    for c in ("wa_cloud_m2", "wb_cloud_m2", "wb_uv_idx_m2", "wa_temp_m2", "wb_precip_prob_m2"):
        both[c + "_d"] = m[c]
    for c in ("wa_cloud", "wb_cloud", "wb_precip_prob"):
        both[c + "_d0"] = m[c]
    return {10: m, 17: dict(m), "both": both}


def kind_map_for(cfg: dict) -> dict:
    """cfg 모델 행렬의 열별 원천 종류 (cfg["extra_kind"]로 등록한 실험 열 포함)."""
    key = "both" if cfg.get("mode") == "both" else 17
    return {**kind_maps()[key], **dict(cfg.get("extra_kind", {}))}


OBS_PREFIX = "obs_"                                  # [P8] 교사 전용 실측 기상 열 이름 앞머리
OBS_KIND = ("observed_weather",)                     # 금지 종류 그대로. 교사 예외 플래그로만 검사에서 빠진다


def teacher_obs_cols(cfg: dict) -> list[str]:
    """[P8] 교사 전용 예외 플래그 cfg["teacher_obs"] = {"cols": 실측 열, "before": fold 시작}가 있을 때만 그 열 목록, 없으면 [].
    빼는 열은 모두 obs_로 시작하고 원천 종류가 정확히 ("observed_weather",)여야 한다. 아니면 AssertionError.
    학생·G2·제출 경로의 cfg에는 이 키가 없어 누출 검사가 지금과 같다."""
    t = cfg.get("teacher_obs")
    if t is None:
        return []
    cols = list(t.get("cols", []))
    if not cols or "before" not in t:
        raise AssertionError("[교사 예외] teacher_obs에 cols·before가 없음")
    kinds = kind_map_for(cfg)
    bad = [c for c in cols if not c.startswith(OBS_PREFIX) or LC.kinds_of(kinds.get(c)) != OBS_KIND]
    if bad:
        raise AssertionError(f"[교사 예외] obs_로 시작하고 종류가 observed_weather인 열만 뺄 수 있음: {bad}")
    return cols


def check_no_leak(feats: list[str], cfg: dict, TR: dict, PR: dict | None = None, where: str = "") -> None:
    """학습(TR)·예측(PR) 프레임의 원천 시각으로 feats를 검사. 기준 = cfg["cutoff"] (기본 "17:00").
    TR에는 "src"가 반드시 있어야 하고, PR은 TR을 잘라 만든 경우 "src"가 없어도 된다 (같은 예보).
    원천 시각 검사 뒤 원천 종류(kind_maps + cfg["extra_kind"])도 학습·예측 데이터마다 검사한다.
    [P8] cfg["teacher_obs"]가 있을 때만 그 실측 열을 검사에서 뺀다(teacher_obs_cols). 나머지 열은 그대로 검사한다."""
    allow = set(teacher_obs_cols(cfg))
    feats = [f for f in feats if f not in allow]
    cutoff = cfg.get("cutoff", "17:00")
    extra = dict(cfg.get("extra_src", {}))           # cfg["extra"]로 붙인 열의 원천 시각
    extra_kind = dict(cfg.get("extra_kind", {}))     # cfg["extra"]로 붙인 열의 원천 종류
    keys = ["both"] if cfg.get("mode") == "both" else list(ROUNDS)
    kinds = kind_maps()
    for name, D in (("학습", TR), ("예측", PR)):
        if D is None or "src" not in D:
            if name == "학습":
                raise AssertionError("학습 프레임에 원천 시각(src)이 없음 → pipeline.train_frames로 만들 것")
            if D is None:
                continue
        else:
            for k in keys:
                LC.assert_no_leak(feats, {**D["src"][k], **extra}, cutoff, where=f"{where} {name} 데이터 [{k}]")
        for k in keys:
            LC.assert_kinds(feats, {**kinds[k], **extra_kind}, where=f"{where} {name} 데이터 [{k}]")


def feats_for(cfg: dict) -> list[str]:
    f = FC_BASE + GEO
    if cfg.get("m2"):
        f += M2
    if cfg.get("cs"):
        f += CS
    if cfg.get("ctx"):
        f += CTX
    if cfg.get("nbr"):                              # 지역 문맥 (반경 NBR_KM), mode both면 _r10도 추가됨
        f += NBR
    if cfg.get("press"):
        f += PRESS_FEATS[cfg["press"]]
    if cfg.get("mode") == "both":
        f += [c + "_r10" for c in f if c in FC_ALL]
        f += [c + "_d" for c in ("wa_cloud_m2", "wb_cloud_m2", "wb_uv_idx_m2", "wa_temp_m2")]
    for k in cfg.get("unc", []):                     # 불확실성 피처 (round 17 기준, _r10 복제 없음)
        if k == "rd" and cfg.get("mode") != "both":
            raise ValueError("unc=rd 는 mode=both 필요")
        f += UNC[k]
    if cfg.get("weekend"):                           # 주말 여부 (달력, _r10 복제 없음)
        f += CAL
    f += list(cfg.get("extra", []))                  # 실험에서 프레임에 직접 붙인 열 (예: 발전소 특성)
    drop = set(cfg.get("drop", []))                  # 예: ["wb_vis"] → wb_vis, _m2, _r10 모두 제외
    if drop:
        f = [c for c in f if c.replace("_r10", "").removesuffix("_m2") not in drop]
    if cfg.get("source"):                            # "A" / "B": 그 제공사 예보 피처 + 공통 피처만
        f = source_feats(f, cfg["source"], extra=cfg.get("extra", []))
    if cfg.get("b_keep") is not None:                # A 중심: wb_*는 지정 변수 계열만 (wb_ 아닌 열은 그대로)
        f = b_keep_feats(f, cfg["b_keep"])
    if cfg.get("drop_cols"):                         # 열 이름을 직접 지정해 제외 (예: E4-noBr10). 새 열은 추가하지 않음
        miss = sorted(set(cfg["drop_cols"]) - set(f))
        if miss:
            raise ValueError(f"drop_cols에 피처 목록에 없는 열: {miss}")
        f = [c for c in f if c not in set(cfg["drop_cols"])]
    return f


def b_keep_feats(f: list[str], keep) -> list[str]:
    """wb_* 피처 중 keep 변수(예: wb_cloud)와 그 파생 열(이름이 '<변수>_'로 시작: _m2, _r10, _d, _lead1 …)만 남김.
    ghi_cs_clr_b 등 wb_로 시작하지 않는 열은 건드리지 않는다. 새 열은 추가하지 않는다 (f의 부분집합)."""
    return [c for c in f if not c.startswith("wb_") or any(c == k or c.startswith(k + "_") for k in keep)]


def source_feats(f: list[str], src: str, extra=()) -> list[str]:
    """A 전용: wa_* · ghi_cs_clr_a + 공통(GEO, ghi_cs). B 전용: wb_* · ghi_cs_clr_b + 공통. 실험용 extra 열은 유지."""
    pre, clr = {"A": ("wa_", "ghi_cs_clr_a"), "B": ("wb_", "ghi_cs_clr_b")}[src]
    common = set(GEO) | {"ghi_cs"}
    return [c for c in f if c in common or c.startswith(pre) or c == clr or c in extra]


# ---------------------------------------------------------------- 학습 가중치
def weights(d: pd.DataFrame, kind: str, smp: pd.Series) -> np.ndarray | None:
    """train/smp.csv 기반. smpkcap = SMP·k·cap, relsmpkcap = (SMP / 해당 월 평균 SMP)·k·cap."""
    if kind == "none":
        return None
    p = d.ts.map(smp).to_numpy()
    if kind == "relsmpkcap":
        mm = smp.groupby(smp.index.strftime("%Y-%m")).mean()
        p = p / d.ts.dt.strftime("%Y-%m").map(mm).to_numpy()
    return p * k_of(d.ts) * d.cap.to_numpy()


def recency_weight(ts: pd.Series, half_life_days: float) -> np.ndarray:
    """최근 데이터 가중치 0.5^(경과일 / 반감기). 경과일 = 학습 행 중 가장 늦은 시각 − 그 행 시각
    (CV는 fold 시작 직전, 최종 학습은 학습 끝). 학습 구간 안의 시각만 쓰므로 미래 정보 없음."""
    age = (ts.max() - ts).dt.total_seconds().to_numpy() / 86400.0
    return 0.5 ** (age / half_life_days)


def train_weights(x: pd.DataFrame, cfg: dict, smp: pd.Series) -> np.ndarray | None:
    """학습 가중치 = weights(cfg["weight"]) × (cfg["recency_hl"]가 있으면) 최근 데이터 가중치. 없으면 기존과 같음."""
    w = weights(x, cfg.get("weight", "smpkcap"), smp)
    hl = cfg.get("recency_hl")
    if hl:
        r = recency_weight(x.ts, hl)
        w = r if w is None else w * r
    return w


def cs_denom(d: pd.DataFrame) -> np.ndarray:
    """청천 기준 목표의 분모 max(ghi_cs / 1000, CS_FLOOR). ghi_cs는 태양 위치만으로 계산 → 언제든 사용 가능."""
    return np.maximum(d.ghi_cs.to_numpy(dtype="float64") / 1000.0, CS_FLOOR)


def cskt_denom(d: pd.DataFrame) -> np.ndarray:
    """[P6] 목표 분모 d' = max(ghi_cs / 1000 × kt, CS_FLOOR). kt = gfs_kt(GFS 사각형 청천 비율, 원천 시각 −665분,
    한 시각에 모든 발전소가 같은 값), NaN이면 1 → cs_denom과 비트 단위로 같다. 하한은 곱한 뒤 한 번만 적용한다."""
    kt = d.gfs_kt.to_numpy(dtype="float64")
    kt = np.where(np.isnan(kt), 1.0, kt)
    return np.maximum(d.ghi_cs.to_numpy(dtype="float64") / 1000.0 * kt, CS_FLOOR)


TARGET_DENOM = {"cs": cs_denom, "cskt": cskt_denom}      # cfg "target" → 분모 함수. 없는 값 = 이용률 목표 (지금까지와 같음)


def fit(X, y, w=None, objective="l1", params=None, n_rounds=N_ROUNDS):
    ds = lgb.Dataset(X, y, weight=w, free_raw_data=True)
    return lgb.train({**LGB_PARAMS, **(params or {}), "objective": objective}, ds,
                     num_boost_round=n_rounds)


def frame_pairs(cfg: dict, TR: dict, PR: dict) -> list:
    """train_predict가 학습·예측에 쓰는 (학습 프레임, 예측 프레임) 쌍. mode both면 1쌍, 아니면 round별 2쌍."""
    if cfg.get("mode") == "both":
        return [(both_frame(TR[17], TR[10]), both_frame(PR[17], PR[10]))]
    return [(TR[r], PR[r]) for r in ROUNDS]


def require_nbr_frames(feats: list[str], TR: dict, PR: dict | None = None) -> None:
    """지역 문맥 피처를 쓰면 프레임이 load_forecasts(..., nbr=True)로 만들어졌는지 확인. 아니면 ValueError.
    기본 경로 프레임의 nbr 열은 NaN이라, 확인 없이 학습하면 조용히 빈 피처로 학습되기 때문.
    PR이 TR을 잘라 만든 것("src" 없음)이면 TR 확인으로 충분."""
    used = sorted(set(feats) & set(NBR + [c + "_r10" for c in NBR]))
    if not used:
        return
    for name, D in (("학습", TR), ("예측", PR)):
        if D is not None and ("src" in D or name == "학습") and not D.get("nbr"):
            raise ValueError(f"{name} 프레임에 지역 문맥 열이 계산돼 있지 않음 (load_forecasts(..., nbr=True) 필요): {used}")


def train_predict(cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray,
                  smp: pd.Series, return_models: bool = False):
    """1단계. TR/PR = {10: frame, 17: frame[, "src": 원천 시각]} (TR은 elev>0 & y 포함). 반환: PR 행 순서의 kWh 예측.
    학습 전에 모든 피처의 원천 시각이 cfg["cutoff"](기본 대상일 전일 17:00) 이하인지, 원천 종류가 허용 종류인지 검사한다."""
    feats = feats_for(cfg)
    denom = TARGET_DENOM.get(cfg.get("target"))      # 청천 기준 목표 cs·cskt (실험 전용). 키 없으면 이용률 목표
    cs = denom is not None
    if cs and "ghi_cs" not in feats:
        raise ValueError("target=cs는 분모 ghi_cs가 피처(cs=True)에 있어야 함 (누출 검사 범위)")
    if cfg.get("target") == "cskt" and "gfs_kt" not in feats:
        raise ValueError("target=cskt는 분모 gfs_kt가 피처에 있어야 함 (누출 검사 범위)")
    require_nbr_frames(feats, TR, PR)
    check_no_leak(feats, cfg, TR, PR, where="train_predict")
    if cfg.get("teacher_obs") is not None:           # [P8] 교사: 학습·예측 프레임 모두 fold 시작 이전 행만
        before = cfg["teacher_obs"]["before"]
        for name, D in (("학습", TR), ("예측", PR)):
            for r in ROUNDS:
                if len(D[r]) and (D[r].ts >= before).any():
                    raise AssertionError(f"[교사 예외] {name} 프레임 round {r}에 fold 시작({before}) 이후 행이 있음")
    pairs = frame_pairs(cfg, TR, PR)
    preds, models = [], []
    for tr, pr in pairs:
        x = tr[tr_mask]
        y, w = x.y, train_weights(x, cfg, smp)
        if cs:                                       # |ŷ − y| = d·|r̂ − r| → 가중치 × d면 가중 L1이 이용률 L1과 같음
            d = denom(x)
            y = np.clip(x.y.to_numpy() / d, 0.0, CS_RATIO_MAX)
            w = d if w is None else w * d
        m = fit(x[feats].astype("float32"), y, w, objective=cfg.get("objective", "l1"),
                params=cfg.get("params"), n_rounds=cfg.get("n_rounds", N_ROUNDS))
        p = m.predict(pr[feats].astype("float32"))
        if cs:
            p = np.clip(p * denom(pr), 0.0, 1.2)
        p = np.where(pr.elev.to_numpy() > 0, p, 0.0)
        preds.append(np.clip(p, 0, None) * pr.cap.to_numpy())
        models.append(m)
    if return_models:
        return np.mean(preds, axis=0), models, feats
    return np.mean(preds, axis=0)


# ---------------------------------------------------------------- 공통 로딩
def load_smp_train() -> pd.Series:
    s = pd.read_csv(f"{RAW}/train/smp.csv", parse_dates=["ts"])
    s["ts"] = s.ts.dt.tz_convert("Asia/Seoul").dt.as_unit("us")
    return s.set_index("ts").smp


def train_frames(gen: pd.DataFrame, sites: pd.DataFrame, fc: dict,
                 smp: pd.Series) -> dict:
    """학습용 프레임: elev>0 행만, y=이용률(0~1.2), exclude 플래그 유지. "src" = 열별 원천 시각."""
    out = {}
    for r in ROUNDS:
        d = site_frame(gen, sites, fc, r)
        d = d[d.elev > 0].reset_index(drop=True)
        d["y"] = (d.energy / d.cap).clip(0, 1.2).astype("float32")
        out[r] = d
    out["src"] = src_maps(fc["src"])
    out["nbr"] = bool(fc.get("nbr", False))          # 지역 문맥 열 계산 여부 (require_nbr_frames)
    return out


def predict_frames(base: pd.DataFrame, sites: pd.DataFrame, fc: dict) -> dict:
    """예측용 프레임 (모든 행, 야간 포함). "src" = 열별 원천 시각 → train_predict가 예측 데이터도 검사."""
    out = {r: site_frame(base, sites, fc, r) for r in ROUNDS}
    out["src"] = src_maps(fc["src"])
    out["nbr"] = bool(fc.get("nbr", False))
    return out
