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
"""
from __future__ import annotations
import datetime as dt, hashlib, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from gfs_grib import F_FIRST, F_LAST, FIRST_RUN, LAST_RUN, LATE_RUNS, run_days, window_start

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
