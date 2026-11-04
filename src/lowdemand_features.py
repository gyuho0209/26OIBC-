"""[H] 저수요일 피처 2개. 규칙: CLAUDE.md [H] (2026-11-04 05:32 실행 전 고정, 커밋 2159f0e), docs/PLAN_lowdemand_20261104.md 4·5장.

피처 생성 시각 (원천 시각 = 대상일 D 0시 기준 분, 예측 시점 기준 D-1 17:00 = −420):
  is_lowdemand : 대상일(ts − 1시간의 날짜)이 토·일이거나 holidays_kr.weekday_holidays()의 평일 휴일이면 1. 달력 값, 원천 시각 고정값.
                 임시 지정된 날은 대상일 전날 17:00 전에 알려져 있어야 한다. 평가 구간의 해당 날:
                 2025-06-03 선거일(2025-04 공고, 기억 기준이고 공식 문서와 대조하지 않음), 2026-05-01 노동절(고용노동부 보도자료 2026-04-06, 사용자 전달).
  lowdemand_kt : is_lowdemand × gfs_kt. 평일 0, 저수요일은 gfs_kt, gfs_kt가 NaN이면 NaN. 원천 시각 −665분 (gfs_kt와 같음, src/gfs_features.py 머리말).
원천 종류: calendar·holiday, lowdemand_kt는 external_gfs·solar_calc 추가. 허용 근거 [공식, 운영 공지 10/27].
실적·실측·SMP·대회 예보는 쓰지 않는다. 값은 ts로만 정해지므로 한 시각의 모든 발전소가 같고, 이 모듈은 발전소 자료를 읽지 않는다.
"""
from __future__ import annotations
import datetime as dt, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakcheck as LC
from gfs_features import GFS_SRC_MIN
from holidays_kr import weekday_holidays

H_FEATS = ["is_lowdemand", "lowdemand_kt"]
H_KINDS = {"is_lowdemand": ("calendar", "holiday"), "lowdemand_kt": ("calendar", "holiday", "external_gfs", "solar_calc")}
H_SRC = {"is_lowdemand": LC.STATIC, "lowdemand_kt": GFS_SRC_MIN}
HOLIDAYS = pd.DatetimeIndex(sorted(weekday_holidays()))


def target_day(ts) -> pd.DatetimeIndex:
    """대상일 = (ts − 1시간)의 날짜 (시간대 없음). pipeline.site_frame과 같은 정의."""
    return (pd.DatetimeIndex(ts) - pd.Timedelta(hours=1)).tz_localize(None).normalize()


def low_flag(ts) -> np.ndarray:
    """is_lowdemand (입력 행 순서, int8). 유일한 ts마다 한 번만 계산하므로 같은 ts는 항상 같은 값이다."""
    ts = pd.DatetimeIndex(ts)
    u = ts.unique()
    day = target_day(u)
    x = (day.dayofweek >= 5) | day.isin(HOLIDAYS)
    return np.asarray(x, dtype="int8")[u.get_indexer(ts)]


def low_kt(flag: np.ndarray, kt: np.ndarray) -> np.ndarray:
    """lowdemand_kt = flag × kt (float32). kt가 NaN이면 평일도 NaN이라 결측 위치가 gfs_kt와 같다."""
    return (np.asarray(flag, dtype="float32") * np.asarray(kt, dtype="float32")).astype("float32")


def check_flag(frame: pd.DataFrame, where: str) -> None:
    """is_lowdemand가 대상일 요일·휴일 목록과 같은지 날짜별로 다시 본다. 어긋나면 AssertionError. 값: 결측 0, 0과 1뿐."""
    x = frame.is_lowdemand
    if x.isna().any() or not set(pd.unique(x)) <= {0, 1}:
        raise AssertionError(f"[H] {where} is_lowdemand 결측 또는 0·1 밖의 값")
    hol = set(weekday_holidays())
    d = pd.DataFrame({"t": pd.DatetimeIndex(frame.ts) - pd.Timedelta(hours=1), "x": x.to_numpy()})
    d["day"] = d.t.dt.date
    by = d.groupby("day").x.agg(["min", "max"])
    if not (by["min"] == by["max"]).all():
        raise AssertionError(f"[H] {where} 같은 대상일 안에서 is_lowdemand가 다름")
    want = [int(a.weekday() >= 5 or a in hol) for a in by.index]
    bad = int((by["max"].to_numpy() != np.array(want)).sum())
    if bad:
        raise AssertionError(f"[H] {where} 요일·휴일 목록과 다른 대상일 {bad}개")


def attach_h(FR: dict, where: str) -> dict:
    """G2 열 뒤에 2개를 붙이고(FR[17]만, 행 순서 유지) {열: 원천 시각}을 돌려준다. 결측 위치가 gfs_kt와 다르면 AssertionError."""
    if "gfs_kt" not in FR[17].columns or "gfs_kt_jeju" not in FR[17].columns:
        raise AssertionError("G2 열을 먼저 붙여야 함")
    dup = sorted(set(H_FEATS) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    flag = low_flag(FR[17].ts)
    add = pd.DataFrame({"is_lowdemand": flag, "lowdemand_kt": low_kt(flag, FR[17].gfs_kt.to_numpy())}, index=FR[17].index)
    FR[17] = pd.concat([FR[17], add], axis=1)
    check_flag(FR[17], where)
    if not np.array_equal(FR[17].lowdemand_kt.isna().to_numpy(), FR[17].gfs_kt.isna().to_numpy()):
        raise AssertionError(f"[H 결측 위치 불일치] {where} lowdemand_kt가 gfs_kt와 다름")
    return dict(H_SRC)


def add_h_to_cfg(cfg: dict, TR: dict, PR: dict) -> dict:
    """G2 cfg → H cfg. TR[17]·PR[17]에 2개 열을 붙이고 원천 시각·종류를 등록한다 (cv3_h·train_final 공용)."""
    src = attach_h(TR, "학습 프레임")
    attach_h(PR, "예측 프레임")
    return {**cfg, "extra": list(cfg["extra"]) + H_FEATS, "extra_src": {**cfg["extra_src"], **src}, "extra_kind": {**cfg["extra_kind"], **H_KINDS}}


def submit_gate(raw: str, guard_bad: bool) -> str:
    """[H] 제출 판단. raw = tier_v2 결과. 채택·리더보드 후보는 제출 대상, 차이 없음(유지) + 가드 위반 없음은 제출 예외, 그 밖은 제출하지 않는다.
    어느 쪽이든 [H-SUB]를 통과해야 실제로 제출한다."""
    if raw in ("채택", "리더보드 후보") and not guard_bad:
        return "제출 대상"
    if raw == "차이 없음(유지)" and not guard_bad:
        return "제출 예외"
    return "제출 안 함"


def calendar_counts() -> list[tuple]:
    """(구간, 일수, 토·일, 평일 휴일, 저수요일, 봄 저수요일). 달력만 센다."""
    d = dt.date
    hol = set(weekday_holidays())
    out = []
    for name, a, b in (("fold2 학습", d(2021, 1, 19), d(2023, 5, 31)), ("fold3 학습", d(2021, 1, 19), d(2024, 5, 31)), ("최종 학습", d(2021, 1, 19), d(2025, 5, 31)),
                       ("fold2 검증", d(2023, 6, 1), d(2024, 5, 31)), ("fold3 검증", d(2024, 6, 1), d(2025, 5, 31)), ("평가 구간", d(2025, 6, 1), d(2026, 5, 31))):
        days = [a + dt.timedelta(i) for i in range((b - a).days + 1)]
        w, h = sum(x.weekday() >= 5 for x in days), sum(x in hol for x in days)
        sp = sum(x.month in (3, 4, 5) and (x.weekday() >= 5 or x in hol) for x in days)
        out.append((name, len(days), w, h, w + h, sp))
    return out
