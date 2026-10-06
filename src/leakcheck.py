"""누출 검사: 모델에 들어가는 모든 피처의 원천 시각이 예측 시점(대상일 전일 cutoff, 기본 17:00 KST) 이하인지 확인.

원천 시각 표현: 그 행의 대상일 D(= ts − 1h의 날짜) 0시 기준 '분' (정수).
    D-1 17:00 → −420,  D-1 10:00 → −840,  D-2 17:00 → −1860,  D 09:00 → +540
    기준 cutoff "HH:MM" (대상일 전일) → HH·60 + MM − 1440.  모든 행에서 같은 값이라 피처별 최댓값만 비교하면 된다.
예보 발행 시각 (data/raw/README.md:93): round r = 대상일 전날 r시 → r·60 − 1440.
STATIC : 결정적 값·정적 메타 (태양기하, 달력, 설비용량, 위경도, 청천일사) → 언제든 사용 가능.
PAST   : 예측 시점보다 한참 전에 확정된 값 (예: fold 시작 이전 실적으로 만든 발전소 특성).
원천 시각이 등록되지 않은 피처는 통과시키지 않는다 (새 피처는 원천 시각을 함께 등록해야 함).
피처별 원천 시각 계산은 pipeline.prep_station(관측소 단위) → pipeline.site_src / src_maps(발전소 단위).
"""
from __future__ import annotations

STATIC = None
PAST = -10**9


def cutoff_minutes(cutoff: str = "17:00") -> int:
    """대상일 전일 HH:MM → 대상일 0시 기준 분."""
    h, m = (int(x) for x in cutoff.split(":"))
    return h * 60 + m - 1440


def issue_minutes(round_: int) -> int:
    """round r 예보의 발행 시각 (대상일 전날 r시) → 대상일 0시 기준 분."""
    return round_ * 60 - 1440


def fmt_minutes(v) -> str:
    if v is STATIC:
        return "고정값"
    if v <= PAST:
        return "과거 확정값"
    day, rem = divmod(int(v), 1440)
    return f"D{day:+d} {rem // 60:02d}:{rem % 60:02d}"


def mx(*vals):
    """원천 시각 여러 개 중 가장 늦은 것 (STATIC/None은 무시, 모두 없으면 None)."""
    v = [x for x in vals if x is not None]
    return max(v) if v else None


def assert_no_leak(feats, src_map: dict, cutoff: str = "17:00", where: str = "") -> None:
    """feats의 원천 시각이 모두 cutoff 이하인지 확인. 어기거나 등록되지 않은 피처가 있으면 AssertionError."""
    lim = cutoff_minutes(cutoff)
    missing = [f for f in feats if f not in src_map]
    bad = [(f, src_map[f]) for f in feats if f in src_map and src_map[f] is not None and src_map[f] > lim]
    if missing or bad:
        lines = [f"[누출 검사 실패] {where} 기준 = 대상일 전일 {cutoff} ({fmt_minutes(lim)})"]
        lines += [f"  - {f}: 원천 시각 {fmt_minutes(v)} > 기준" for f, v in bad]
        lines += [f"  - {f}: 원천 시각 미등록" for f in missing]
        raise AssertionError("\n".join(lines))
