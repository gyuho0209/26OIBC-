"""[GFS] G1 피처 6개: 받아 둔 GFS 저장본으로 한 시각에 모든 발전소가 같은 값을 만든다. 규칙: CLAUDE.md [GFS], docs/PLAN_gfs_20261103.md 9장.

피처 생성 시각 (원천 시각 = 대상일 D 0시 기준 분, 예측 시점 기준 D-1 17:00 = −420):
  모든 열의 재료는 D-1 00 UTC GFS 실행의 DSWRF다. 공개는 D-1 12:55 KST 무렵 → −665분 (NCEP 생산 시각표의 최근 30일 평균, PLAN 2장).
  gfs_sw          : 그 ts의 사각형 평균 시간 평균 H̄(ts)
  gfs_sw_lead1    : 같은 대상일의 H̄(ts+1). ts 20은 f036을 받지 않아 NaN
  gfs_sw_day·_dmax·_dmin : 대상일 ts 10~15 H̄의 평균·최대·최소. 그 대상일의 모든 행에 같은 값
  gfs_kt          : min(H̄(ts) ÷ max(G(ts), 50), 3.0). G = 사각형의 고정 중심(36.0°N, 127.5°E)의 청천 일사 (수식, 언제든 계산 가능)
원천 종류: external_gfs, gfs_kt는 solar_calc 추가. 실적·실측·SMP·대회 예보는 쓰지 않는다.

R2: 값은 ts로만 정해지므로 한 시각의 모든 발전소가 같다. 발전소 좌표·발전소별 청천값을 쓰지 않고, 이 모듈은 발전소 자료를 읽지 않는다.
런타임 외부 호출 없음: 저장본(data/external/gfs/, src/fetch_gfs.py로 받음)만 읽는다.
NaN: 실행 2021-03-23 전 대상일, 늦은 실행 4일(gfs_grib.LATE_RUNS)의 대상일, h가 6~20 밖인 시각.

[G2] 권역 청천 비율 6개 (규칙: CLAUDE.md [G2], docs/PLAN_gfs_20261103.md 10장). 원천 시각·실행은 위와 같다 (−665분, D-1 00 UTC).
  gfs_kt_<권역>   : min(H̄_r(ts) ÷ max(G_r(ts), 50), 3.0). H̄_r = 권역 안 격자점 단순 평균, G_r = 그 권역 고정 중심의 청천 일사 (수식)
원천 종류: external_gfs, solar_calc. 권역 경계는 행정구역 지리로만 정했고 발전소 분포를 보고 바꾸지 않는다.
값은 ts로만 정해지고 권역마다 별도 열이다. 발전소별로 권역을 고르지 않는다. NaN 위치는 gfs_kt와 같다.

[G3] 전운량 7개 (규칙: CLAUDE.md [G3]). 재료는 D-1 00 UTC 실행의 TCDC entire atmosphere 평균 줄로, G1과 같은 실행·같은 파일이다 (−665분).
  gfs_tcdc        : 그 ts의 시간 평균 전운량(%)의 사각형 525점 평균. 격자점마다 차분한 뒤 0~100으로 자른다
  gfs_tcdc_<권역> : 같은 값의 G2 권역 격자점 단순 평균
원천 종류: external_gfs (청천 일사로 나누지 않아 solar_calc 없음). 값은 ts로만 정해지고 권역마다 별도 열이다. 발전소별로 권역을 고르지 않는다. NaN 위치는 gfs_kt와 같다.
"""
from __future__ import annotations
import datetime as dt, hashlib, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from gfs_grib import F_FIRST, F_LAST, FIRST_RUN, LAST_RUN, LATE_RUNS, LAT_N, LAT_S, LON_E, LON_W, TCDC_MAX, run_days, window_start

OUT = os.path.join(P.ROOT, "data", "external", "gfs")
RUNS = os.path.join(OUT, "runs")
MANIFEST_SHA256 = "55449808E53C1A519128B6B0F99D3A8BF1580E6A40A60E10F426EEF14B779673"
N_RUNS = 1891
GFS_SRC_MIN = -665                   # D-1 12:55 KST
GFS_FEATS = ["gfs_sw", "gfs_sw_lead1", "gfs_sw_day", "gfs_sw_dmax", "gfs_sw_dmin", "gfs_kt"]
GFS_KINDS = {f: ("external_gfs",) for f in GFS_FEATS} | {"gfs_kt": ("external_gfs", "solar_calc")}
H_FIRST, H_LAST = F_FIRST + 1 - 15, F_LAST - 15     # ts 6~20
HOURS = list(range(H_FIRST, H_LAST + 1))
DAY_HOURS = (10, 15)                 # 일 요약 구간 (F1과 같음)
LAT_C, LON_C = 36.0, 127.5           # 사각형 33~39°N·125~130°E의 고정 중심
KT_FLOOR, KT_MAX = P.CS_FLOOR * 1000.0, P.CS_RATIO_MAX    # 50 W/m², 3.0 (cs 목표와 같은 값)
# [G2] 권역 표 (PLAN 10-2). rects = (위도 시작, 위도 끝, 경도 시작, 경도 끝), 양 끝 포함. center = 격자점 범위의 가운데. n = 격자점 수
G2_REGIONS = {
    "gfs_kt_sudo": {"rects": ((37.0, 38.25, 126.25, 127.5),), "center": (37.625, 126.875), "n": 36},                                       # 서울·인천·경기
    "gfs_kt_gangwon": {"rects": ((37.25, 38.5, 127.75, 129.25),), "center": (37.875, 128.5), "n": 42},                                     # 강원
    "gfs_kt_chungcheong": {"rects": ((36.25, 36.75, 126.0, 128.0), (37.0, 37.0, 127.75, 128.0)), "center": (36.625, 127.0), "n": 29},      # 대전·세종·충남·충북
    "gfs_kt_honam": {"rects": ((34.25, 36.0, 126.0, 127.75),), "center": (35.125, 126.875), "n": 64},                                      # 광주·전북·전남
    "gfs_kt_yeongnam": {"rects": ((34.75, 36.0, 128.0, 129.5), (36.25, 37.0, 128.25, 129.5)), "center": (35.875, 128.75), "n": 66},        # 부산·대구·울산·경북·경남
    "gfs_kt_jeju": {"rects": ((33.0, 33.75, 126.0, 127.0),), "center": (33.375, 126.5), "n": 20},                                          # 제주
}
G2_FEATS = list(G2_REGIONS)
G2_KINDS = {f: ("external_gfs", "solar_calc") for f in G2_FEATS}
G2_N_POINTS = 257
# 권역 표 점검 전용 (피처에 쓰지 않는다). 시·도청 소재지 17곳, 좌표는 일반 지리 지식. 발전소 자료와 무관
G2_CAPITALS = {"서울": (37.566, 126.978, "gfs_kt_sudo"), "인천": (37.456, 126.705, "gfs_kt_sudo"), "수원": (37.275, 127.009, "gfs_kt_sudo"),
               "춘천": (37.885, 127.730, "gfs_kt_gangwon"), "대전": (36.351, 127.385, "gfs_kt_chungcheong"), "세종": (36.480, 127.289, "gfs_kt_chungcheong"),
               "홍성": (36.659, 126.673, "gfs_kt_chungcheong"), "청주": (36.635, 127.491, "gfs_kt_chungcheong"), "광주": (35.160, 126.851, "gfs_kt_honam"),
               "전주": (35.820, 127.109, "gfs_kt_honam"), "무안": (34.816, 126.463, "gfs_kt_honam"), "대구": (35.871, 128.601, "gfs_kt_yeongnam"),
               "안동": (36.568, 128.729, "gfs_kt_yeongnam"), "창원": (35.238, 128.692, "gfs_kt_yeongnam"), "부산": (35.179, 129.075, "gfs_kt_yeongnam"),
               "울산": (35.539, 129.311, "gfs_kt_yeongnam"), "제주": (33.489, 126.498, "gfs_kt_jeju")}


def hourly_box(A: np.ndarray) -> np.ndarray:
    """A = (f020~f035, 위도, 경도) 구간 평균 → ts 6~20의 사각형 평균 H̄. 격자점마다 차분 → 0 미만은 0 → 단순 평균."""
    A = np.asarray(A, dtype="float64")
    out = np.empty(len(HOURS))
    for i, h in enumerate(HOURS):
        f = 15 + h
        n, k = f - window_start(f), f - F_FIRST
        x = A[k] if n == 1 else n * A[k] - (n - 1) * A[k - 1]
        out[i] = np.clip(x, 0, None).mean()
    return out


def kt_ratio(sw: np.ndarray, ghi: np.ndarray) -> np.ndarray:
    """청천 비율. 좌표를 인자로 받지 않는다 (G는 고정 중심에서 계산해 넘긴다)."""
    return np.minimum(sw / np.maximum(ghi, KT_FLOOR), KT_MAX)


def manifest_sha() -> str:
    with open(os.path.join(OUT, "manifest.csv"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def load_table() -> pd.DataFrame:
    """저장본 → 표 (색인 = 대상일 datetime.date, 열 = ts 시 6~20, 값 = H̄). 저장본이 어긋나면 ValueError."""
    if not os.path.exists(os.path.join(OUT, "manifest.csv")):
        raise ValueError("GFS 저장본 없음: python src/fetch_gfs.py 후 --verify")
    got = manifest_sha()
    if got != MANIFEST_SHA256:
        raise ValueError(f"manifest.csv SHA256이 다름: {got}")
    days = run_days()
    if len(days) != N_RUNS:
        raise ValueError(f"실행 수 {len(days)} ≠ {N_RUNS}")
    rows = np.empty((len(days), len(HOURS)))
    for i, run in enumerate(days):
        with np.load(os.path.join(RUNS, f"{run:%Y%m%d}.npz")) as z:
            rows[i] = hourly_box(z["values"])
    if not np.isfinite(rows).all():
        raise ValueError("저장본에 NaN이 있음")
    return pd.DataFrame(rows, index=[d + dt.timedelta(days=1) for d in days], columns=HOURS)


def time_index(ts) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """(대상일, h, 끝 예보 시간 f). 대상일 = (ts − 1시간)의 날짜, h = ts의 시(0시는 24), f = 15 + h."""
    ts = pd.DatetimeIndex(ts)
    day = (ts - pd.Timedelta(hours=1)).tz_localize(None).normalize()
    h = np.where(ts.hour == 0, 24, ts.hour)
    return day, h, 15 + h


def has_run(day: pd.DatetimeIndex) -> np.ndarray:
    """그 대상일의 실행을 받아 쓰는지. 실행 범위 밖과 늦은 실행 4일은 False."""
    run = day - pd.Timedelta(days=1)
    late = pd.DatetimeIndex(sorted(LATE_RUNS))
    return np.asarray((run >= pd.Timestamp(FIRST_RUN)) & (run <= pd.Timestamp(LAST_RUN)) & ~run.isin(late))


def gfs_columns(ts, table: pd.DataFrame) -> dict:
    """ts별 6개 열 (입력 행 순서). 유일한 ts마다 한 번만 계산해 나눠 주므로 같은 ts는 항상 같은 값이다."""
    ts = pd.DatetimeIndex(ts)
    u = ts.unique()
    day, h, _ = time_index(u)
    pos = pd.DatetimeIndex(pd.to_datetime(list(table.index))).get_indexer(day)
    v = table.to_numpy(dtype="float64")
    n = len(u)
    out = {k: np.full(n, np.nan) for k in GFS_FEATS}
    ok = pos >= 0
    cur = ok & (h >= H_FIRST) & (h <= H_LAST)
    out["gfs_sw"][cur] = v[pos[cur], h[cur] - H_FIRST]
    nxt = ok & (h + 1 >= H_FIRST) & (h + 1 <= H_LAST)
    out["gfs_sw_lead1"][nxt] = v[pos[nxt], h[nxt] + 1 - H_FIRST]
    mid = v[:, DAY_HOURS[0] - H_FIRST:DAY_HOURS[1] - H_FIRST + 1]
    out["gfs_sw_day"][ok], out["gfs_sw_dmax"][ok], out["gfs_sw_dmin"][ok] = mid.mean(axis=1)[pos[ok]], mid.max(axis=1)[pos[ok]], mid.min(axis=1)[pos[ok]]
    out["gfs_kt"][cur] = kt_ratio(out["gfs_sw"][cur], P.ghi_clear_hourly(u[cur], LAT_C, LON_C).astype("float64"))
    inv = u.get_indexer(ts)
    return {k: x[inv].astype("float32") for k, x in out.items()}


def expected_nan(ts) -> dict:
    """설계상 NaN이어야 하는 위치 (열별 bool, 입력 행 순서)."""
    day, h, _ = time_index(ts)
    run = has_run(day)
    cur = run & (h >= H_FIRST) & (h <= H_LAST)
    nxt = run & (h + 1 >= H_FIRST) & (h + 1 <= H_LAST)
    return {"gfs_sw": ~cur, "gfs_kt": ~cur, "gfs_sw_lead1": ~nxt, "gfs_sw_day": ~run, "gfs_sw_dmax": ~run, "gfs_sw_dmin": ~run}


def check_missing(frame: pd.DataFrame, where: str) -> None:
    """결측 위치가 설계와 정확히 같은지. 다르면 AssertionError."""
    want = expected_nan(frame.ts)
    for c in GFS_FEATS:
        got = frame[c].isna().to_numpy()
        if not np.array_equal(got, want[c]):
            raise AssertionError(f"[GFS 결측 위치 불일치] {where} {c}: 설계와 다른 행 {int((got != want[c]).sum()):,}개")


def attach_gfs(FR: dict, table: pd.DataFrame, where: str) -> dict:
    """FR[17]에 6개 열을 붙이고(행 순서 유지) {열: 원천 시각}을 돌려준다. attach_fx처럼 FR[17]만 쓰며 both_frame이 그대로 가져간다."""
    if not (FR[17].site_id.equals(FR[10].site_id) and FR[17].ts.equals(FR[10].ts)):
        raise AssertionError("round 17·10 프레임 행이 다름")
    dup = sorted(set(GFS_FEATS) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    add = pd.DataFrame(gfs_columns(FR[17].ts, table), index=FR[17].index)[GFS_FEATS]
    FR[17] = pd.concat([FR[17], add], axis=1)
    check_missing(FR[17], where)
    return {k: GFS_SRC_MIN for k in GFS_FEATS}


def add_to_cfg(cfg: dict, TR: dict, PR: dict) -> dict:
    """F1 cfg → G1 cfg. TR[17]·PR[17]에 GFS 열을 붙이고 원천 시각·종류를 등록한다 (cv3_gfs·train_final 공용)."""
    table = load_table()
    src = attach_gfs(TR, table, "학습 프레임")
    attach_gfs(PR, table, "예측 프레임")
    return {**cfg, "extra": list(cfg["extra"]) + GFS_FEATS, "extra_src": {**cfg["extra_src"], **src}, "extra_kind": {**cfg["extra_kind"], **GFS_KINDS}}


# ---------------------------------------------------------------- [G2] 권역 청천 비율
def grid_axes() -> tuple[np.ndarray, np.ndarray]:
    """저장본 격자 축. 행 0 = 39.0°N (위도 내림차순), 열 0 = 125.0°E (경도 오름차순)."""
    return LAT_N - 0.25 * np.arange(int((LAT_N - LAT_S) / 0.25) + 1), LON_W + 0.25 * np.arange(int((LON_E - LON_W) / 0.25) + 1)


def region_masks() -> dict:
    """권역별 (위도, 경도) bool 배열."""
    lat, lon = grid_axes()
    out = {}
    for k, r in G2_REGIONS.items():
        m = np.zeros((len(lat), len(lon)), dtype=bool)
        for a, b, c, d in r["rects"]:
            m |= np.outer((lat >= a) & (lat <= b), (lon >= c) & (lon <= d))
        out[k] = m
    return out


def check_regions() -> str:
    """권역 표 점검: 겹침 없음, 점 수, 고정 중심 = 범위 가운데, 시·도청 소재지 17곳. 어긋나면 ValueError."""
    lat, lon = grid_axes()
    masks = region_masks()
    if (np.sum(list(masks.values()), axis=0) > 1).any():
        raise ValueError("권역이 겹침")
    for k, m in masks.items():
        rows, cols = np.nonzero(m)
        mid = ((lat[rows].min() + lat[rows].max()) / 2, (lon[cols].min() + lon[cols].max()) / 2)
        if int(m.sum()) != G2_REGIONS[k]["n"] or mid != G2_REGIONS[k]["center"]:
            raise ValueError(f"{k}: 점 수 {int(m.sum())}, 범위 가운데 {mid}가 표와 다름")
    total = sum(int(m.sum()) for m in masks.values())
    if total != G2_N_POINTS:
        raise ValueError(f"점 수 합 {total} ≠ {G2_N_POINTS}")
    bad = []
    for city, (la, lo, want) in G2_CAPITALS.items():
        i, j = int(np.abs(lat - la).argmin()), int(np.abs(lon - lo).argmin())
        got = [k for k, m in masks.items() if m[i, j]]
        if got != [want]:
            bad.append(f"{city}→{got}")
    if bad:
        raise ValueError(f"시·도청 소재지 불일치: {bad}")
    return f"겹침 없음, 점 수 합 {total}, 시·도청 소재지 {len(G2_CAPITALS)}곳 일치"


def hour_grid(A: np.ndarray, h: int) -> np.ndarray:
    """ts 시 h의 격자점별 시간 평균 (hourly_box와 같은 차분, 0 미만은 0)."""
    f = 15 + h
    n, k = f - window_start(f), f - F_FIRST
    return np.clip(A[k] if n == 1 else n * A[k] - (n - 1) * A[k - 1], 0, None)


def hourly_regions(A: np.ndarray, masks: dict | None = None) -> np.ndarray:
    """A = (f020~f035, 위도, 경도) 구간 평균 → (ts 6~20, 권역 G2_FEATS 순서)의 권역 평균 H̄_r."""
    A = np.asarray(A, dtype="float64")
    masks = region_masks() if masks is None else masks
    out = np.empty((len(HOURS), len(G2_FEATS)))
    for i, h in enumerate(HOURS):
        x = hour_grid(A, h)
        for j, k in enumerate(G2_FEATS):
            out[i, j] = x[masks[k]].mean()
    return out


def load_region_tables() -> dict:
    """저장본 → {열: 표 (색인 = 대상일 datetime.date, 열 = ts 시 6~20, 값 = H̄_r)}. 저장본이 어긋나면 ValueError."""
    if not os.path.exists(os.path.join(OUT, "manifest.csv")):
        raise ValueError("GFS 저장본 없음: python src/fetch_gfs.py 후 --verify")
    got = manifest_sha()
    if got != MANIFEST_SHA256:
        raise ValueError(f"manifest.csv SHA256이 다름: {got}")
    check_regions()
    days = run_days()
    if len(days) != N_RUNS:
        raise ValueError(f"실행 수 {len(days)} ≠ {N_RUNS}")
    masks = region_masks()
    rows = np.empty((len(days), len(HOURS), len(G2_FEATS)))
    for i, run in enumerate(days):
        with np.load(os.path.join(RUNS, f"{run:%Y%m%d}.npz")) as z:
            rows[i] = hourly_regions(z["values"], masks)
    if not np.isfinite(rows).all():
        raise ValueError("저장본에 NaN이 있음")
    index = [d + dt.timedelta(days=1) for d in days]
    return {k: pd.DataFrame(rows[:, :, j], index=index, columns=HOURS) for j, k in enumerate(G2_FEATS)}


def region_columns(ts, tables: dict) -> dict:
    """ts별 권역 비율 6개 (입력 행 순서). 유일한 ts마다 한 번만 계산하므로 같은 ts는 항상 같은 값이다."""
    ts = pd.DatetimeIndex(ts)
    u = ts.unique()
    day, h, _ = time_index(u)
    inv = u.get_indexer(ts)
    out = {}
    for k in G2_FEATS:
        tab = tables[k]
        pos = pd.DatetimeIndex(pd.to_datetime(list(tab.index))).get_indexer(day)
        cur = (pos >= 0) & (h >= H_FIRST) & (h <= H_LAST)
        x = np.full(len(u), np.nan)
        la, lo = G2_REGIONS[k]["center"]
        x[cur] = kt_ratio(tab.to_numpy(dtype="float64")[pos[cur], h[cur] - H_FIRST], P.ghi_clear_hourly(u[cur], la, lo).astype("float64"))
        out[k] = x[inv].astype("float32")
    return out


def attach_g2(FR: dict, tables: dict, where: str) -> dict:
    """G1 열 뒤에 권역 6개를 붙이고(FR[17]만, 행 순서 유지) {열: 원천 시각}을 돌려준다. 결측 위치가 gfs_kt와 다르면 AssertionError."""
    if "gfs_kt" not in FR[17].columns:
        raise AssertionError("G1 열을 먼저 붙여야 함")
    dup = sorted(set(G2_FEATS) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    add = pd.DataFrame(region_columns(FR[17].ts, tables), index=FR[17].index)[G2_FEATS]
    FR[17] = pd.concat([FR[17], add], axis=1)
    want = FR[17].gfs_kt.isna().to_numpy()
    for c in G2_FEATS:
        got = FR[17][c].isna().to_numpy()
        if not np.array_equal(got, want):
            raise AssertionError(f"[G2 결측 위치 불일치] {where} {c}: gfs_kt와 다른 행 {int((got != want).sum()):,}개")
    return {k: GFS_SRC_MIN for k in G2_FEATS}


def add_g2_to_cfg(cfg: dict, TR: dict, PR: dict) -> dict:
    """G1 cfg → G2 cfg. TR[17]·PR[17]에 권역 열을 붙이고 원천 시각·종류를 등록한다 (cv3_g2·train_final 공용)."""
    tables = load_region_tables()
    src = attach_g2(TR, tables, "학습 프레임")
    attach_g2(PR, tables, "예측 프레임")
    return {**cfg, "extra": list(cfg["extra"]) + G2_FEATS, "extra_src": {**cfg["extra_src"], **src}, "extra_kind": {**cfg["extra_kind"], **G2_KINDS}}


# ---------------------------------------------------------------- [G3] 전운량
G3_OUT = os.path.join(P.ROOT, "data", "external", "gfs_vars")
G3_RUNS = os.path.join(G3_OUT, "runs")
G3_MANIFEST_SHA256 = "AC2E009C783E83EBA51877383BE0D5ACFB686E646D1A73D6C95C7D1803854E48"     # 2026-11-04 --verify 값, [G3] 정정 표시와 같다. None이면 저장본을 읽지 않는다
G3_REGION = {k.replace("gfs_kt_", "gfs_tcdc_"): k for k in G2_FEATS}    # 전운량 권역 열 → G2 권역 표의 이름
G3_FEATS = ["gfs_tcdc", *G3_REGION]
G3_KINDS = {f: ("external_gfs",) for f in G3_FEATS}


def tcdc_hour_grid(A: np.ndarray, h: int) -> np.ndarray:
    """ts 시 h의 격자점별 시간 평균 전운량. hour_grid와 같은 차분이고 0~100으로 자른다."""
    f = 15 + h
    n, k = f - window_start(f), f - F_FIRST
    return np.clip(A[k] if n == 1 else n * A[k] - (n - 1) * A[k - 1], 0.0, TCDC_MAX)


def hourly_tcdc(A: np.ndarray, masks: dict | None = None) -> np.ndarray:
    """A = (f020~f035, 위도, 경도) 구간 평균 → (ts 6~20, G3_FEATS 순서). 첫 열은 사각형 525점, 나머지는 권역 격자점의 단순 평균."""
    A = np.asarray(A, dtype="float64")
    masks = region_masks() if masks is None else masks
    out = np.empty((len(HOURS), len(G3_FEATS)))
    for i, h in enumerate(HOURS):
        x = tcdc_hour_grid(A, h)
        out[i, 0] = x.mean()
        for j, k in enumerate(G3_FEATS[1:], start=1):
            out[i, j] = x[masks[G3_REGION[k]]].mean()
    return out


def g3_manifest_sha() -> str:
    with open(os.path.join(G3_OUT, "manifest.csv"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def load_tcdc_tables() -> dict:
    """저장본 → {열: 표 (색인 = 대상일 datetime.date, 열 = ts 시 6~20, 값 = %)}. 저장본이 어긋나거나 새 manifest 해시가 아직 없으면 ValueError."""
    if G3_MANIFEST_SHA256 is None:
        raise ValueError("새 manifest 해시가 아직 코드와 [G3] 정정 표시에 없음: python src/fetch_gfs_vars.py 후 --verify")
    if not os.path.exists(os.path.join(G3_OUT, "manifest.csv")):
        raise ValueError("전운량 저장본 없음: python src/fetch_gfs_vars.py 후 --verify")
    got = g3_manifest_sha()
    if got != G3_MANIFEST_SHA256:
        raise ValueError(f"새 manifest.csv SHA256이 다름: {got}")
    check_regions()
    days = run_days()
    if len(days) != N_RUNS:
        raise ValueError(f"실행 수 {len(days)} ≠ {N_RUNS}")
    masks = region_masks()
    rows = np.empty((len(days), len(HOURS), len(G3_FEATS)))
    for i, run in enumerate(days):
        with np.load(os.path.join(G3_RUNS, f"{run:%Y%m%d}.npz")) as z:
            rows[i] = hourly_tcdc(z["values"], masks)
    if not np.isfinite(rows).all():
        raise ValueError("저장본에 NaN이 있음")
    index = [d + dt.timedelta(days=1) for d in days]
    return {k: pd.DataFrame(rows[:, :, j], index=index, columns=HOURS) for j, k in enumerate(G3_FEATS)}


def tcdc_columns(ts, tables: dict) -> dict:
    """ts별 전운량 7개 (입력 행 순서). 유일한 ts마다 한 번만 계산하므로 같은 ts는 항상 같은 값이다."""
    ts = pd.DatetimeIndex(ts)
    u = ts.unique()
    day, h, _ = time_index(u)
    inv = u.get_indexer(ts)
    out = {}
    for k in G3_FEATS:
        tab = tables[k]
        pos = pd.DatetimeIndex(pd.to_datetime(list(tab.index))).get_indexer(day)
        cur = (pos >= 0) & (h >= H_FIRST) & (h <= H_LAST)
        x = np.full(len(u), np.nan)
        x[cur] = tab.to_numpy(dtype="float64")[pos[cur], h[cur] - H_FIRST]
        out[k] = x[inv].astype("float32")
    return out


def attach_g3(FR: dict, tables: dict, where: str) -> dict:
    """G2 열 뒤에 전운량 7개를 붙이고(FR[17]만, 행 순서 유지) {열: 원천 시각}을 돌려준다. 결측 위치가 gfs_kt와 다르면 AssertionError."""
    miss = [c for c in ["gfs_kt", *G2_FEATS] if c not in FR[17].columns]
    if miss:
        raise AssertionError(f"G1·G2 열을 먼저 붙여야 함: {miss}")
    dup = sorted(set(G3_FEATS) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    add = pd.DataFrame(tcdc_columns(FR[17].ts, tables), index=FR[17].index)[G3_FEATS]
    FR[17] = pd.concat([FR[17], add], axis=1)
    want = FR[17].gfs_kt.isna().to_numpy()
    for c in G3_FEATS:
        got = FR[17][c].isna().to_numpy()
        if not np.array_equal(got, want):
            raise AssertionError(f"[G3 결측 위치 불일치] {where} {c}: gfs_kt와 다른 행 {int((got != want).sum()):,}개")
    return {k: GFS_SRC_MIN for k in G3_FEATS}


def add_g3_to_cfg(cfg: dict, TR: dict, PR: dict) -> dict:
    """G2 cfg → G3 cfg. TR[17]·PR[17]에 전운량 열을 붙이고 원천 시각·종류를 등록한다 (cv3_g3·train_final 공용)."""
    tables = load_tcdc_tables()
    src = attach_g3(TR, tables, "학습 프레임")
    attach_g3(PR, tables, "예측 프레임")
    return {**cfg, "extra": list(cfg["extra"]) + G3_FEATS, "extra_src": {**cfg["extra_src"], **src}, "extra_kind": {**cfg["extra_kind"], **G3_KINDS}}
