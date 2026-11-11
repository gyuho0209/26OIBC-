"""누출 검사: 모델에 들어가는 모든 피처의 원천 시각이 예측 시점(대상일 전일 cutoff, 기본 17:00 KST) 이하인지 확인.

원천 시각 표현: 그 행의 대상일 D(= ts − 1h의 날짜) 0시 기준 '분' (정수).
    D-1 17:00 → −420,  D-1 10:00 → −840,  D-2 17:00 → −1860,  D 09:00 → +540
    기준 cutoff "HH:MM" (대상일 전일) → HH·60 + MM − 1440.  모든 행에서 같은 값이라 피처별 최댓값만 비교하면 된다.
예보 발행 시각 (data/raw/README.md:93): round r = 대상일 전날 r시 → r·60 − 1440.
STATIC : 결정적 값·정적 메타 (태양기하, 달력, 설비용량, 위경도, 청천일사) → 언제든 사용 가능.
PAST   : 예측 시점보다 한참 전에 확정된 값 (예: fold 시작 이전 실적으로 만든 발전소 특성).
원천 시각이 등록되지 않은 피처는 통과시키지 않는다 (새 피처는 원천 시각을 함께 등록해야 함).
피처별 원천 시각 계산은 pipeline.prep_station(관측소 단위) → pipeline.site_src / src_maps(발전소 단위).

원천 종류 (2026-10-08 추가, 가용성 검사 R5): 원천 시각만으로는 "전날 같은 시각 실적"처럼 시각은 이르지만
평가 구간에 제공되지 않는 데이터를 못 잡는다. 그래서 피처마다 원천 종류(여러 개 가능)도 등록한다.
파생 피처는 재료의 종류를 모두 적는다. 허용 종류만 있어야 통과 (등록 없음·금지 종류·알 수 없는 종류는 실패).
피처별 원천 종류 등록은 pipeline.site_kind / kind_maps, 실험 열은 cfg["extra_kind"].

외부 자료 (2026-11-03 추가, [GFS]): external_gfs = 받아 둔 NOAA GFS. 조건은 [공식, 10/28 공지·1:1 답변] 그대로다.
전날 17시 이전 공개분만(원천 시각 검사), 발전소 좌표 없이 정한 넓은 영역의 요약값을 모든 발전소에 같은 값으로만(check_availability의 F4 검사).
external_gefs (2026-11-05 추가, [G4]) = 받아 둔 NOAA GEFS. 조건은 external_gfs와 같다.
external_cams (2026-11-11 추가, [P22]) = 받아 둔 CAMS 전 지구 예보(ADS, CC-BY-4.0). 조건은 external_gfs와 같다.
"""
from __future__ import annotations

STATIC = None
PAST = -10**9

# 허용: 평가 구간에도 제공·계산되는 것
ALLOWED_KINDS = ("forecast_A", "forecast_B",
                 "site_static",          # sites.csv 설비용량·위치
                 "calendar",             # ts로 계산 (시각, 연중일)
                 "solar_calc",           # 태양 위치·청천일사 수식 → 허용하되 [규정 확인 필요]로 따로 집계
                 "train_stat",           # 학습 기간 고정 통계 (예: 관측소별 학습 구간 기압 분위)
                 "external_gfs",         # 받아 둔 NOAA GFS의 넓은 영역 요약값 (모든 발전소에 같은 값)
                 "external_gefs",        # 받아 둔 NOAA GEFS의 넓은 영역 요약값 (모든 발전소에 같은 값). [G4]에서 처음 사용
                 "external_cams",        # 받아 둔 CAMS 전 지구 예보의 넓은 영역 요약값 (모든 발전소에 같은 값). [P22]에서 처음 사용
                 "holiday")              # 코드에 적은 휴일 달력 (src/holidays_kr.py). [공식, 운영 공지 10/27] 허용, [H]에서 처음 사용
EXTERNAL_KINDS = ("external_gfs", "external_gefs", "external_cams")       # 외부 자료 종류 → 같은 시각에 모든 행이 같은 값이어야 함 (F4)
# 금지: 평가 구간에 없음 (발전 실적, 실측 기상, SMP) (→ 2026-11-04 공휴일 달력은 10/27 공지에 맞춰 허용 종류로 옮겼다)
FORBIDDEN_KINDS = ("actual_energy", "observed_weather", "smp")
REVIEW_KINDS = ("solar_calc",)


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


def kinds_of(v) -> tuple:
    """등록값 → 종류 튜플 (문자열 하나도 받음, 없으면 빈 튜플)."""
    if not v:
        return ()
    return (v,) if isinstance(v, str) else tuple(v)


def kind_problems(feats, kind_map: dict) -> list[tuple[str, str]]:
    """[(피처, 사유)]. 사유: 원천 종류 미등록 / 금지 종류 / 알 수 없는 종류."""
    out = []
    for f in feats:
        k = kinds_of(kind_map.get(f))
        bad = [x for x in k if x in FORBIDDEN_KINDS]
        unk = [x for x in k if x not in ALLOWED_KINDS and x not in FORBIDDEN_KINDS]
        if not k:
            out.append((f, "원천 종류 미등록"))
        if bad:
            out.append((f, f"금지 종류 {bad}"))
        if unk:
            out.append((f, f"알 수 없는 종류 {unk}"))
    return out


def assert_kinds(feats, kind_map: dict, where: str = "") -> None:
    """feats의 원천 종류가 모두 허용 종류인지 확인. 아니면 AssertionError."""
    probs = kind_problems(feats, kind_map)
    if probs:
        lines = [f"[원천 종류 검사 실패] {where} 허용 = {list(ALLOWED_KINDS)}"]
        lines += [f"  - {f}: {r}" for f, r in probs]
        raise AssertionError("\n".join(lines))
