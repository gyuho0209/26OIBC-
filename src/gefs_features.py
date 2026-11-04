"""[G4] GEFS 전운량 퍼짐 피처 1개: 받아 둔 gespr 저장본으로 한 시각에 모든 발전소가 같은 값을 만든다. 규칙: CLAUDE.md [G4], 설계: docs/PLAN_g4_20261105.md.

피처 생성 시각 (원천 시각 = 대상일 D 0시 기준 분, 예측 시점 기준 D-1 17:00 = −420):
  재료는 D-1 00 UTC GEFS 실행의 gespr(pgrb2sp25, 0.25°) f024·f030·f036의 TCDC entire atmosphere 평균 줄이다.
  공개는 늦은 실행을 뺀 grib·.idx 11,310개의 최댓값이 D-1 15:58 KST 무렵이라 −481분을 쓴다 (2026-11-05 전수, 중앙값 −660분).
  gefs_tcdc_spr : 6시간 평균 전운량의 회원 간 표준편차(%)를 사각형 525점으로 단순 평균한 값. 차분하지 않는다
                  ts 6~9는 f024(대상일 03~09시 구간), ts 10~15는 f030(09~15시), ts 16~20은 f036(15~21시)
원천 종류: external_gefs. 실적·실측·SMP·대회 예보는 쓰지 않는다.

값은 ts로만 정해지므로 한 시각의 모든 발전소가 같다. 발전소 좌표를 쓰지 않고, 이 모듈은 발전소 자료를 읽지 않는다.
런타임 외부 호출 없음: 저장본(data/external/gefs_spr/, src/fetch_gefs_spr.py로 받음)만 읽는다.
NaN: gfs_kt의 NaN(ts 6~20 밖, 실행 2021-03-23 전 대상일, GFS 늦은 실행 4일의 대상일) ∪ GEFS 늦은 실행 10일(gfs_grib.GEFS_LATE_RUNS)의 대상일.
"""
from __future__ import annotations
import datetime as dt, hashlib, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from gfs_grib import GEFS_FS, GEFS_LATE_RUNS, gefs_run_days
from gfs_features import G2_FEATS, H_FIRST, H_LAST, has_run, time_index

OUT = os.path.join(P.ROOT, "data", "external", "gefs_spr")
RUNS = os.path.join(OUT, "runs")
G4_MANIFEST_SHA256 = "CBE253615494B62941FF32D874B98EEB631A95800E44DE8D6E8016B65E1C336A"     # 2026-11-05 --verify 값, [G4] 정정 표시와 같다. None이면 저장본을 읽지 않는다
N_RUNS_G4 = 1882
G4_SRC_MIN = -481                    # D-1 15:59 KST
G4_FEATS = ["gefs_tcdc_spr"]
G4_KINDS = {"gefs_tcdc_spr": ("external_gefs",)}


def block_of(h: np.ndarray) -> np.ndarray:
    """ts 시 h → GEFS_FS 위치. 6~9 → 0(f024), 10~15 → 1(f030), 16~20 → 2(f036). 범위 밖은 호출한 쪽이 거른다."""
    return np.where(h <= 9, 0, np.where(h <= 15, 1, 2))


def box_means(A: np.ndarray) -> np.ndarray:
    """A = (f024·f030·f036, 위도, 경도) 퍼짐 → 파일별 사각형 525점 단순 평균. 차분하지 않는다."""
    return np.asarray(A, dtype="float64").mean(axis=(1, 2))


def g4_manifest_sha() -> str:
    with open(os.path.join(OUT, "manifest.csv"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def load_spr_table() -> pd.DataFrame:
    """저장본 → 표 (색인 = 대상일 datetime.date, 열 = f024·f030·f036, 값 = %). 저장본이 어긋나거나 새 manifest 해시가 아직 없으면 ValueError."""
    if G4_MANIFEST_SHA256 is None:
        raise ValueError("새 manifest 해시가 아직 코드와 [G4] 정정 표시에 없음: python src/fetch_gefs_spr.py 후 --verify")
    if not os.path.exists(os.path.join(OUT, "manifest.csv")):
        raise ValueError("GEFS 퍼짐 저장본 없음: python src/fetch_gefs_spr.py 후 --verify")
    got = g4_manifest_sha()
    if got != G4_MANIFEST_SHA256:
        raise ValueError(f"새 manifest.csv SHA256이 다름: {got}")
    days = gefs_run_days()
    if len(days) != N_RUNS_G4:
        raise ValueError(f"실행 수 {len(days)} ≠ {N_RUNS_G4}")
    rows = np.empty((len(days), len(GEFS_FS)))
    for i, run in enumerate(days):
        with np.load(os.path.join(RUNS, f"{run:%Y%m%d}.npz")) as z:
            rows[i] = box_means(z["values"])
    if not np.isfinite(rows).all():
        raise ValueError("저장본에 NaN이 있음")
    return pd.DataFrame(rows, index=[d + dt.timedelta(days=1) for d in days], columns=list(GEFS_FS))


def spr_columns(ts, table: pd.DataFrame) -> dict:
    """ts별 퍼짐 1개 (입력 행 순서). 유일한 ts마다 한 번만 계산하므로 같은 ts는 항상 같은 값이다."""
    ts = pd.DatetimeIndex(ts)
    u = ts.unique()
    day, h, _ = time_index(u)
    pos = pd.DatetimeIndex(pd.to_datetime(list(table.index))).get_indexer(day)
    cur = (pos >= 0) & (h >= H_FIRST) & (h <= H_LAST)
    x = np.full(len(u), np.nan)
    x[cur] = table.to_numpy(dtype="float64")[pos[cur], block_of(h[cur])]
    return {"gefs_tcdc_spr": x[u.get_indexer(ts)].astype("float32")}


def expected_nan(ts) -> np.ndarray:
    """설계상 NaN이어야 하는 위치 (입력 행 순서): gfs_kt의 NaN ∪ GEFS 늦은 실행의 대상일."""
    day, h, _ = time_index(ts)
    late = pd.DatetimeIndex(sorted(GEFS_LATE_RUNS))
    ok = has_run(day) & ~np.asarray((day - pd.Timedelta(days=1)).isin(late)) & (h >= H_FIRST) & (h <= H_LAST)
    return ~ok


def attach_g4(FR: dict, table: pd.DataFrame, where: str) -> dict:
    """G2 열 뒤에 퍼짐 1개를 붙이고(FR[17]만, 행 순서 유지) {열: 원천 시각}을 돌려준다. 결측 위치가 설계와 다르면 AssertionError."""
    miss = [c for c in ["gfs_kt", *G2_FEATS] if c not in FR[17].columns]
    if miss:
        raise AssertionError(f"G1·G2 열을 먼저 붙여야 함: {miss}")
    dup = sorted(set(G4_FEATS) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    add = pd.DataFrame(spr_columns(FR[17].ts, table), index=FR[17].index)[G4_FEATS]
    FR[17] = pd.concat([FR[17], add], axis=1)
    got, want = FR[17].gefs_tcdc_spr.isna().to_numpy(), expected_nan(FR[17].ts)
    if not np.array_equal(got, want):
        raise AssertionError(f"[G4 결측 위치 불일치] {where} gefs_tcdc_spr: 설계와 다른 행 {int((got != want).sum()):,}개")
    return {k: G4_SRC_MIN for k in G4_FEATS}


def add_g4_to_cfg(cfg: dict, TR: dict, PR: dict) -> dict:
    """G2 cfg → G4 cfg. TR[17]·PR[17]에 퍼짐 열을 붙이고 원천 시각·종류를 등록한다 (cv3_g4·train_final 공용)."""
    table = load_spr_table()
    src = attach_g4(TR, table, "학습 프레임")
    attach_g4(PR, table, "예측 프레임")
    return {**cfg, "extra": list(cfg["extra"]) + G4_FEATS, "extra_src": {**cfg["extra_src"], **src}, "extra_kind": {**cfg["extra_kind"], **G4_KINDS}}
