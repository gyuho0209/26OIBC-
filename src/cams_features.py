"""[P22] CAMS 피처 2개: 받아 둔 CAMS 저장본으로 한 시각에 모든 발전소가 같은 값을 만든다. 규칙: CLAUDE.md [P22], 설계: docs/PLAN_p22_20261111.md 3장.

피처 생성 시각 (원천 시각 = 대상일 D 0시 기준 분, 예측 시점 기준 D-1 17:00 = −420):
  재료는 D-2 12 UTC CAMS 전 지구 예보 실행(ADS, 0.4° 격자)의 ssrd·ssrdc·tcc, 예보 시간 32~47이다.
  공개 보장 시각은 D-2 22:00 UTC = D-1 07:00 KST → −1020분 (문서 원문 "12 UTC forecast data availability guaranteed by 22:00 UTC").
  ts 시 h의 끝 예보 시간 L = 27 + h (h 6~20만, 그 밖 NaN).
  cams_kt  : min(S̄(L) ÷ max(C̄(L), 50), 3.0). S̄·C̄ = 사각형 33~39°N·125~130°E 안 격자점의 ssrd·ssrdc 시간 평균 일사
             F = max((A(L) − A(L−1)) ÷ 3600, 0) W/m²의 단순 평균. 분모가 모형 자신의 맑은 하늘 일사라 수식 청천 일사를 쓰지 않는다
  cams_tcc : 사각형 격자점의 clip(0.5 × (tcc(L−1) + tcc(L)), 0, 1) 단순 평균 (0~1)
원천 종류: external_cams. 실적·실측·SMP·대회 예보는 쓰지 않는다.

값은 ts로만 정해지므로 한 시각의 모든 발전소가 같다. 발전소 좌표를 쓰지 않고, 이 모듈은 발전소 자료를 읽지 않는다.
런타임 외부 호출 없음: 저장본(data/external/cams/raw/, src/fetch_cams.py로 받음)만 읽는다.
NaN: h가 6~20 밖인 시각뿐 (받은 실행 1,959회에 빠진 것이 없어야 하고, 빠지면 표를 만들지 않는다).
"""
from __future__ import annotations
import datetime as dt, hashlib, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import cams_grib as CG
from gfs_features import G2_FEATS, kt_ratio, time_index

OUT = os.path.join(P.ROOT, "data", "external", "cams")
RAW = os.path.join(OUT, "raw")
CAMS_MANIFEST_SHA256 = "1A0C95C05C26284E13FF15EF4D4C6B10705D80DD92179E001DBCF39A737A314F"   # 2026-11-13 01:43 받기 완료 뒤 --verify 값, CLAUDE.md [P22] 정정 표시와 같음
N_RUNS = 1959
P22_SRC_MIN = CG.SRC_MIN             # −1020 (D-1 07:00 KST)
P22_FEATS = ["cams_kt", "cams_tcc"]
P22_KINDS = {f: ("external_cams",) for f in P22_FEATS}
HOURS = list(range(CG.H_FIRST, CG.H_LAST + 1))
FIRST_DAY = CG.FIRST_RUN + dt.timedelta(days=2)
LAST_DAY = CG.LAST_RUN + dt.timedelta(days=2)


def manifest_sha() -> str:
    with open(os.path.join(OUT, "manifest.csv"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def run_hours(V: dict, run: dt.date, box: np.ndarray) -> np.ndarray:
    """실행 하나 → (h 6~20, [S̄, C̄, T̄]). V[(실행, pid, 예보 시간)] = 격자 값."""
    a = {pid: np.stack([V[(run, pid, s)][box] for s in CG.STEPS]) for pid in CG.VARS.values()}       # (16, 점)
    F = {pid: np.maximum(np.diff(a[pid], axis=0) / 3600.0, 0.0) for pid in (169, 228129)}            # 끝 = 33~47
    T = np.clip(0.5 * (a[164][:-1] + a[164][1:]), 0.0, 1.0)
    return np.stack([F[169].mean(axis=1), F[228129].mean(axis=1), T.mean(axis=1)], axis=1)            # (15, 3), 행 = L 33~47 = h 6~20


def load_table() -> pd.DataFrame:
    """저장본 → 표 (색인 = 대상일 datetime.date, 열 = (양, h), 양 = S·C·T). 저장본이 어긋나거나 manifest 해시가 아직 없으면 ValueError."""
    if CAMS_MANIFEST_SHA256 is None:
        raise ValueError("CAMS manifest 해시가 아직 코드와 [P22] 정정 표시에 없음: python -I src/fetch_cams.py --all 후 --verify")
    man = os.path.join(OUT, "manifest.csv")
    if not os.path.exists(man):
        raise ValueError("CAMS 저장본 없음: python -I src/fetch_cams.py --all")
    if manifest_sha() != CAMS_MANIFEST_SHA256:
        raise ValueError(f"CAMS manifest.csv SHA256이 다름: {manifest_sha()}")
    m = pd.read_csv(man, dtype=str, keep_default_na=False)
    grid, rows, days = None, [], []
    for _, r in m.sort_values("month").iterrows():
        p = os.path.join(RAW, f"{r.month}.grib")
        with open(p, "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob).hexdigest().upper() != r.sha256:
            raise ValueError(f"{r.month}.grib SHA256이 manifest와 다름")
        dec = [CG.decode(x) for x in CG.messages(blob)]
        for o in dec:
            g = (o["ni"], o["nj"], o["la1"], o["lo1"], o["la2"], o["lo2"], o["di"], o["dj"])
            if grid is None:
                grid = g
            elif g != grid:
                raise ValueError("격자가 메시지마다 다름")
        V = {(o["run"].date(), o["pid"], o["step"]): o["values"] for o in dec}
        lat, lon = CG.grid_axes(dec[0])
        box = CG.box_mask(lat, lon)
        f0, l0 = dt.date.fromisoformat(r.first_run), dt.date.fromisoformat(r.last_run)
        for i in range((l0 - f0).days + 1):
            run = f0 + dt.timedelta(days=i)
            rows.append(run_hours(V, run, box))
            days.append(run + dt.timedelta(days=2))
    if len(days) != N_RUNS or days != sorted(days):
        raise ValueError(f"실행 수 {len(days)} ≠ {N_RUNS} 또는 순서 어긋남")
    return make_table(days, rows)


def make_table(days: list, rows: list) -> pd.DataFrame:
    """대상일 목록·run_hours 결과 → 표 (색인 = 대상일, 열 = (S·C·T, h 6~20))."""
    arr = np.stack(rows)                                                                             # (실행, 15, 3)
    if not np.isfinite(arr).all():
        raise ValueError("표에 유한하지 않은 값")
    cols = pd.MultiIndex.from_product([["S", "C", "T"], HOURS])
    return pd.DataFrame(arr.transpose(0, 2, 1).reshape(len(days), -1), index=list(days), columns=cols)


def cams_columns(ts, table: pd.DataFrame) -> dict:
    """ts별 2개 열 (입력 행 순서). 유일한 ts마다 한 번만 계산하므로 같은 ts는 항상 같은 값이다."""
    ts = pd.DatetimeIndex(ts)
    u = ts.unique()
    day, h, _ = time_index(u)
    pos = pd.DatetimeIndex(pd.to_datetime(list(table.index))).get_indexer(day)
    cur = (pos >= 0) & (h >= CG.H_FIRST) & (h <= CG.H_LAST)
    S, C, T = (table[q].to_numpy(dtype="float64") for q in ("S", "C", "T"))
    j = h[cur] - CG.H_FIRST
    kt, tc = np.full(len(u), np.nan), np.full(len(u), np.nan)
    kt[cur] = kt_ratio(S[pos[cur], j], C[pos[cur], j])
    tc[cur] = T[pos[cur], j]
    idx = u.get_indexer(ts)
    return {"cams_kt": kt[idx].astype("float32"), "cams_tcc": tc[idx].astype("float32")}


def expected_nan(ts) -> np.ndarray:
    """설계상 NaN이어야 하는 위치 (입력 행 순서): h가 6~20 밖, 또는 대상일이 받은 실행 범위 밖."""
    day, h, _ = time_index(ts)
    inr = np.asarray((day >= pd.Timestamp(FIRST_DAY)) & (day <= pd.Timestamp(LAST_DAY)))
    return ~(inr & (h >= CG.H_FIRST) & (h <= CG.H_LAST))


def attach_p22(FR: dict, table: pd.DataFrame, where: str) -> dict:
    """G2 열 뒤에 2개를 붙이고(FR[17]만, 행 순서 유지) {열: 원천 시각}을 돌려준다. 결측 위치가 설계와 다르면 AssertionError."""
    miss = [c for c in ["gfs_kt", *G2_FEATS] if c not in FR[17].columns]
    if miss:
        raise AssertionError(f"G1·G2 열을 먼저 붙여야 함: {miss}")
    dup = sorted(set(P22_FEATS) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    add = pd.DataFrame(cams_columns(FR[17].ts, table), index=FR[17].index)[P22_FEATS]
    FR[17] = pd.concat([FR[17], add], axis=1)
    want = expected_nan(FR[17].ts)
    for c in P22_FEATS:
        got = FR[17][c].isna().to_numpy()
        if not np.array_equal(got, want):
            raise AssertionError(f"[P22 결측 위치 불일치] {where} {c}: 설계와 다른 행 {int((got != want).sum()):,}개")
    return {k: P22_SRC_MIN for k in P22_FEATS}


def add_p22_to_cfg(cfg: dict, TR: dict, PR: dict, table: pd.DataFrame | None = None) -> dict:
    """G2 cfg → P22 cfg. TR[17]·PR[17]에 2개 열을 붙이고 원천 시각·종류를 등록한다 (cv3_p22·제출 경로 공용)."""
    table = load_table() if table is None else table
    src = attach_p22(TR, table, "학습 프레임")
    attach_p22(PR, table, "예측 프레임")
    return {**cfg, "extra": list(cfg["extra"]) + P22_FEATS, "extra_src": {**cfg["extra_src"], **src}, "extra_kind": {**cfg["extra_kind"], **P22_KINDS}}
