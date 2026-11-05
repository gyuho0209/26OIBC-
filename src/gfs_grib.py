"""NOAA GFS 0.25° 지표 하향 단파 복사(DSWRF) 공통 코드: 대상 실행 목록, .idx 해석, GRIB2 해독 (numpy만 사용).

자료 생성 시각: 대상일 전날 00 UTC 실행. 공개는 전날 12:55 KST 무렵으로 대상일 0시 기준 −665분
(NCEP 생산 시각표, docs/PLAN_gfs_20261103.md 2장). 전날 17:00 KST(−420분)보다 이르다.
출처: https://registry.opendata.aws/noaa-gfs-bdp-pds (NOAA GFS, 로그인 없음, 같은 주소에서 다시 받을 수 있음).
영역: 33~39°N, 125~130°E 고정. 국토 범위의 둥근 수이며 발전소 좌표를 읽지 않고 정했다.

평균 구간: DSWRF는 6시간 구간 시작 b = 6·⌊(f−1)/6⌋부터 f까지의 평균 A(f)다. 시간 평균은
H(f) = n·A(f) − (n−1)·A(f−1), n = f − b. ts의 시 h는 그 시각에 끝나는 1시간이고 대상일 ts h의 끝 시간은 f = 15 + h다.

[G3] 전운량(TCDC entire atmosphere, 평균 줄)도 같은 실행·같은 파일의 다른 메시지다. 공개 시각, 실행 목록, 구간 규칙이 같다. 규칙: CLAUDE.md [G3].

[G4] GEFS 퍼짐(gespr, pgrb2sp25, 0.25°)은 다른 파일이다. 자료 생성 시각은 대상일 전날 00 UTC 실행이고, 공개는 늦은 실행을 빼면 전날 15:58 KST 이전이라 −481분을 쓴다 (2026-11-05 전수).
출처: https://registry.opendata.aws/noaa-gefs/ (로그인 없음). 제품 템플릿은 4.12(파생 종류 2 = 표준편차, 회원 30)이고 나머지 형식은 GFS와 같다. 규칙: CLAUDE.md [G4].

[G5] GEFS 평균(geavg, 같은 폴더 pgrb2sp25)의 DSWRF surface 6시간 평균(ens mean) 줄. 제품 템플릿 4.12(파생 종류 0 = 회원 평균, 회원 30), 층 코드 1, 0.4.192.
공개는 늦은 실행을 빼면 전날 16:01 KST 이전이라 −478분을 쓴다 (2026-11-05 전수, outputs/geavg_times.csv). 저장 단위가 날마다 1 또는 10 W/m²(D 0 또는 −1)다. 규칙: CLAUDE.md [G5].
"""
from __future__ import annotations
import datetime as dt
import re
import struct
import numpy as np

AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
FIRST_RUN = dt.date(2021, 3, 23)     # v16 첫 00 UTC 실행. 그 전 대상일은 NaN
LAST_RUN = dt.date(2026, 5, 30)      # 평가 구간 마지막 대상일 2026-05-31의 실행
# 받지 않고 NaN으로 두는 실행: f020~f035의 grib 또는 .idx 게시가 00 UTC + 8시간(전날 17:00 KST)을 넘는다 (2026-11-03 전수 조회, 모두 학습 구간).
# Last-Modified는 다시 올리면 바뀌므로 실행 때 판정하지 않고 날짜를 고정한다.
# 2021-06-14 grib f031·f034 11.6시간 / 2022-11-30 grib 전체 15.3~15.7시간 / 2023-01-20 .idx만 12.0시간(grib 6.0시간) / 2023-05-01 .idx만 404시간(grib 3.7시간)
LATE_RUNS = frozenset({dt.date(2021, 6, 14), dt.date(2022, 11, 30), dt.date(2023, 1, 20), dt.date(2023, 5, 1)})
F_FIRST, F_LAST = 20, 35             # ts 6~20의 시간 평균에 필요한 파일
LAT_N, LAT_S, LON_W, LON_E = 39.0, 33.0, 125.0, 130.0
ROW0, ROW1 = int((90 - LAT_N) / 0.25), int((90 - LAT_S) / 0.25)     # 위도 내림차순 행 (양 끝 포함)
COL0, COL1 = int(LON_W / 0.25), int(LON_E / 0.25)                   # 경도 오름차순 열 (양 끝 포함)
NI, NJ = 1440, 721
IDX_RE = re.compile(r"^(\d+):(\d+):d=(\d{10}):DSWRF:surface:(\d+)-(\d+) hour ave fcst:", re.M)
TCDC_IDX_RE = re.compile(r"^(\d+):(\d+):d=(\d{10}):TCDC:entire atmosphere:(\d+)-(\d+) hour ave fcst:", re.M)
TCDC_MAX = 100.0                     # %
TCDC_TOL = 1e-6                      # 값 범위 점검의 부동소수점 허용 오차
TCDC_NOISE_MAX = 1.0                 # %p. 차분 잡음 상한 11·e의 기준 ([G3] 받기 점검)
AWS_GEFS = "https://noaa-gefs-pds.s3.amazonaws.com"
GEFS_FS = (24, 30, 36)               # [G4] 6시간 평균 구간 18-24, 24-30, 30-36의 끝
# [G4] 받지 않고 NaN으로 두는 GEFS 실행: f024·f030·f036의 grib 또는 .idx 게시가 00 UTC + 8시간을 넘는다 (2026-11-05 전수, HEAD). 2024-04-16·17은 .idx만 늦다.
# Last-Modified는 다시 올리면 바뀌므로 날짜를 고정한다. 뒤의 4일은 평가 구간 실행이다.
GEFS_LATE_RUNS = frozenset({dt.date(2022, 1, 6), dt.date(2022, 9, 21), dt.date(2022, 10, 19), dt.date(2023, 1, 20), dt.date(2024, 4, 16), dt.date(2024, 4, 17),
                            dt.date(2025, 6, 28), dt.date(2025, 12, 18), dt.date(2025, 12, 19), dt.date(2026, 1, 25)})
GESPR_IDX_RE = re.compile(r"^(\d+):(\d+):d=(\d{10}):TCDC:entire atmosphere:(\d+)-(\d+) hour ave fcst:ens std dev:?[ \t\r]*$", re.M)
# [G5] GEFS 평균(geavg, pgrb2sp25)의 지표 하향 단파 복사 6시간 평균 줄. 제품 템플릿 4.12(파생 종류 0 = 회원 평균, 회원 30), 저장 단위는 날마다 1 또는 10 W/m²(D 0 또는 −1)
GEAVG_IDX_RE = re.compile(r"^(\d+):(\d+):d=(\d{10}):DSWRF:surface:(\d+)-(\d+) hour ave fcst:ens mean:?[ \t\r]*$", re.M)
GEAVG_MAX = 1400.0                   # W/m². 값 범위 점검의 상한 ([G5] 받기 점검)
GEAVG_UNITS = {0: 1, -1: 10}         # D → 저장 단위(W/m²). E는 0이어야 한다


def run_days() -> list[dt.date]:
    """받을 실행 날짜 (늦게 올라온 실행 제외)."""
    n = (LAST_RUN - FIRST_RUN).days + 1
    return [d for d in (FIRST_RUN + dt.timedelta(days=i) for i in range(n)) if d not in LATE_RUNS]


def grib_url(run: dt.date, f: int, base: str = AWS) -> str:
    return f"{base}/gfs.{run:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p25.f{f:03d}"


def gefs_run_days() -> list[dt.date]:
    """[G4] 받을 GEFS 실행 날짜. G1 실행 목록에서 GEFS 늦은 실행을 더 뺀다."""
    return [d for d in run_days() if d not in GEFS_LATE_RUNS]


def gefs_url(run: dt.date, f: int, base: str = AWS_GEFS) -> str:
    return f"{base}/gefs.{run:%Y%m%d}/00/atmos/pgrb2sp25/gespr.t00z.pgrb2s.0p25.f{f:03d}"


def geavg_url(run: dt.date, f: int, base: str = AWS_GEFS) -> str:
    """[G5] GEFS 평균 파일 주소 (.idx는 뒤에 ".idx"를 붙인다)."""
    return f"{base}/gefs.{run:%Y%m%d}/00/atmos/pgrb2sp25/geavg.t00z.pgrb2s.0p25.f{f:03d}"


def window_start(f: int) -> int:
    return 6 * ((f - 1) // 6)


def parse_idx(text: str, run: dt.date, f: int) -> dict:
    """.idx에서 DSWRF 지표 평균 메시지 하나의 바이트 범위. 형식이 어긋나면 ValueError."""
    if len(re.findall(r":DSWRF:surface:", text)) != 1:
        raise ValueError(f"{run} f{f:03d}: DSWRF 지표 줄이 정확히 하나가 아님")
    m = IDX_RE.search(text)
    if not m:
        raise ValueError(f"{run} f{f:03d}: DSWRF 줄 형식이 다름")
    lo, hi = int(m.group(4)), int(m.group(5))
    if m.group(3) != f"{run:%Y%m%d}00" or hi != f or lo != window_start(f):
        raise ValueError(f"{run} f{f:03d}: 평균 구간 {lo}-{hi}, 실행 {m.group(3)}")
    start = int(m.group(2))
    nxt = re.compile(r"^\d+(?:\.\d+)?:(\d+):", re.M).search(text, m.end())
    if not nxt:
        raise ValueError(f"{run} f{f:03d}: DSWRF가 마지막 줄이라 끝 위치를 알 수 없음")
    return {"start": start, "end": int(nxt.group(1)) - 1, "lo": lo, "hi": hi}


def parse_idx_tcdc(text: str, run: dt.date, f: int) -> dict:
    """[G3] .idx에서 TCDC entire atmosphere 평균 메시지 하나의 바이트 범위. (변수, 층, 종류)가 정확히 한 줄이 아니거나 구간·실행이 다르면 ValueError."""
    found = list(TCDC_IDX_RE.finditer(text))
    if len(found) != 1:
        raise ValueError(f"{run} f{f:03d}: TCDC entire atmosphere 평균 줄 {len(found)}개")
    m = found[0]
    lo, hi = int(m.group(4)), int(m.group(5))
    if m.group(3) != f"{run:%Y%m%d}00" or hi != f or lo != window_start(f):
        raise ValueError(f"{run} f{f:03d}: 평균 구간 {lo}-{hi}, 실행 {m.group(3)}")
    nxt = re.compile(r"^\d+(?:\.\d+)?:(\d+):", re.M).search(text, m.end())
    if not nxt:
        raise ValueError(f"{run} f{f:03d}: TCDC가 마지막 줄이라 끝 위치를 알 수 없음")
    return {"start": int(m.group(2)), "end": int(nxt.group(1)) - 1, "lo": lo, "hi": hi}


def parse_idx_gespr(text: str, run: dt.date, f: int) -> dict:
    """[G4] gespr .idx에서 TCDC entire atmosphere 평균·표준편차 메시지 하나의 바이트 범위. 정확히 한 줄이 아니거나 구간(f−6~f)·실행이 다르면 ValueError."""
    found = list(GESPR_IDX_RE.finditer(text))
    if len(found) != 1:
        raise ValueError(f"{run} f{f:03d}: gespr TCDC 평균 줄 {len(found)}개")
    m = found[0]
    lo, hi = int(m.group(4)), int(m.group(5))
    if m.group(3) != f"{run:%Y%m%d}00" or hi != f or lo != f - 6:
        raise ValueError(f"{run} f{f:03d}: 평균 구간 {lo}-{hi}, 실행 {m.group(3)}")
    nxt = re.compile(r"^\d+(?:\.\d+)?:(\d+):", re.M).search(text, m.end())
    if not nxt:
        raise ValueError(f"{run} f{f:03d}: TCDC가 마지막 줄이라 끝 위치를 알 수 없음")
    return {"start": int(m.group(2)), "end": int(nxt.group(1)) - 1, "lo": lo, "hi": hi}


def parse_idx_geavg(text: str, run: dt.date, f: int) -> dict:
    """[G5] geavg .idx에서 DSWRF surface 6시간 평균(ens mean) 메시지 하나의 바이트 범위. 정확히 한 줄이 아니거나 구간(f−6~f)·실행이 다르면 ValueError."""
    found = list(GEAVG_IDX_RE.finditer(text))
    if len(found) != 1:
        raise ValueError(f"{run} f{f:03d}: geavg DSWRF 평균 줄 {len(found)}개")
    m = found[0]
    lo, hi = int(m.group(4)), int(m.group(5))
    if m.group(3) != f"{run:%Y%m%d}00" or hi != f or lo != f - 6:
        raise ValueError(f"{run} f{f:03d}: 평균 구간 {lo}-{hi}, 실행 {m.group(3)}")
    nxt = re.compile(r"^\d+(?:\.\d+)?:(\d+):", re.M).search(text, m.end())
    if not nxt:
        raise ValueError(f"{run} f{f:03d}: DSWRF가 마지막 줄이라 끝 위치를 알 수 없음")
    return {"start": int(m.group(2)), "end": int(nxt.group(1)) - 1, "lo": lo, "hi": hi}


def _sm(b: bytes) -> int:
    """부호-크기 정수 (최상위 비트가 부호)."""
    v = int.from_bytes(b, "big")
    top = 1 << (8 * len(b) - 1)
    return -(v & (top - 1)) if v & top else v


def _fixed(a: np.ndarray, nbits: int, n: int, bitpos: int) -> tuple[np.ndarray, int]:
    """빅엔디언 고정 폭 n개. 반환 (값, 다음 바이트 경계의 비트 위치)."""
    if nbits == 0:
        return np.zeros(n, dtype=np.int64), bitpos
    return _varied(a, np.full(n, nbits, dtype=np.int64), bitpos)[0], (bitpos + nbits * n + 7) // 8 * 8


def _varied(a: np.ndarray, width: np.ndarray, bitpos: int) -> tuple[np.ndarray, int]:
    """값마다 폭이 다른 비트열 (폭 0이면 값 0). 폭은 56비트 이하. 반환 (값, 끝 비트 위치)."""
    if len(width) and int(width.max()) > 56:
        raise ValueError(f"비트 폭 {int(width.max())}이 처리 범위 밖")
    pos = bitpos + np.r_[0, np.cumsum(width)]
    start, end = pos[:-1], int(pos[-1])
    byte = start >> 3
    win = np.zeros(len(width), dtype=np.uint64)
    for i in range(8):
        win = (win << np.uint64(8)) | a[byte + i].astype(np.uint64)
    win <<= (start & 7).astype(np.uint64)
    out = np.zeros(len(width), dtype=np.int64)
    k = width > 0
    out[k] = (win[k] >> (np.uint64(64) - width[k].astype(np.uint64))).astype(np.int64)
    return out, end


def stat_fields(s4: bytes, pdt: int) -> dict:
    """제품 정의 절의 통계 항목 위치. 템플릿 4.12는 파생 종류·회원 수 2옥텟이 앞에 있어 통계·구간이 4.8보다 2옥텟 뒤다."""
    off = 2 if pdt == 12 else 0
    return {"stat": s4[46 + off], "len": struct.unpack(">I", s4[49 + off:53 + off])[0], "derived": s4[34] if pdt == 12 else None, "members": s4[35] if pdt == 12 else None}


def decode(msg: bytes, pdt12: bool = False) -> dict:
    """GRIB2 메시지 하나 (격자 템플릿 0, 제품 템플릿 8, 자료 표현 템플릿 3, 비트맵 없음). pdt12=True면 제품 템플릿 12도 받는다 ([G4]).
    그 밖의 형식이나 길이 불일치는 ValueError. 반환 y는 (위도 내림차순, 경도 오름차순) 배열."""
    if msg[:4] != b"GRIB" or msg[7] != 2 or msg[-4:] != b"7777":
        raise ValueError("GRIB2 메시지 시작·끝이 아님")
    if int.from_bytes(msg[8:16], "big") != len(msg):
        raise ValueError("머리의 전체 길이와 받은 길이가 다름")
    pos, s = 16, {}
    while msg[pos:pos + 4] != b"7777":
        n, sec = struct.unpack(">IB", msg[pos:pos + 5])
        s[sec] = msg[pos:pos + n]
        pos += n
    s1, s3, s4, s5, s6, s7 = s[1], s[3], s[4], s[5], s[6], s[7]
    gdt = struct.unpack(">H", s3[12:14])[0]
    pdt = struct.unpack(">H", s4[7:9])[0]
    npts, drt = struct.unpack(">IH", s5[5:11])
    ni, nj = struct.unpack(">II", s3[30:38])
    if gdt != 0 or pdt not in ((8, 12) if pdt12 else (8,)) or drt != 3 or s6[5] != 255:
        raise ValueError(f"처리 대상 아님: 격자 {gdt}, 제품 {pdt}, 자료 표현 {drt}, 비트맵 {s6[5]}")
    if s5[21] != 1 or s5[22] != 0:
        raise ValueError(f"그룹 분할 {s5[21]}, 결측 관리 {s5[22]}")
    R = struct.unpack(">f", s5[11:15])[0]
    E, D, nbits = _sm(s5[15:17]), _sm(s5[17:19]), s5[19]
    NG = struct.unpack(">I", s5[31:35])[0]
    gw_ref, gw_bits = s5[35], s5[36]
    gl_ref = struct.unpack(">I", s5[37:41])[0]
    gl_inc, gl_last, gl_bits = s5[41], struct.unpack(">I", s5[42:46])[0], s5[46]
    order, extra = s5[47], s5[48]
    if order not in (1, 2) or extra == 0:
        raise ValueError(f"공간 차분 차수 {order}, 추가 옥텟 {extra}")
    raw = s7[5:]
    a = np.frombuffer(raw + b"\0" * 8, dtype=np.uint8)
    h = [_sm(raw[i * extra:(i + 1) * extra]) for i in range(order)]
    gmin = _sm(raw[order * extra:(order + 1) * extra])
    bp = (order + 1) * extra * 8
    grefs, bp = _fixed(a, nbits, NG, bp)
    gwid, bp = _fixed(a, gw_bits, NG, bp)
    glen, bp = _fixed(a, gl_bits, NG, bp)
    gl = glen * gl_inc + gl_ref
    gl[-1] = gl_last
    if int(gl.sum()) != npts:
        raise ValueError(f"그룹 길이 합 {int(gl.sum())} ≠ 점 수 {npts}")
    vals, end = _varied(a, np.repeat(gwid + gw_ref, gl), bp)
    if (end + 7) // 8 != len(raw):
        raise ValueError(f"자료 끝이 맞지 않음: {(end + 7) // 8} vs {len(raw)}")
    x = vals + np.repeat(grefs, gl) + gmin
    x[0] = h[0]
    if order == 2:                       # o[k] = x[k] + 2·o[k−1] − o[k−2]
        x[1] = h[1] - h[0]
        x[1:] = np.cumsum(x[1:])
    y = (R + np.cumsum(x) * 2.0 ** E) / 10.0 ** D
    if npts != ni * nj:
        raise ValueError(f"점 수 {npts} ≠ {ni}×{nj}")
    return {"y": y.reshape(nj, ni), "ni": ni, "nj": nj, "nbits": nbits, "E": E, "D": D, "order": order, "NG": NG,
            "la1": _sm(s3[46:50]) / 1e6, "lo1": _sm(s3[50:54]) / 1e6, "la2": _sm(s3[55:59]) / 1e6, "lo2": _sm(s3[59:63]) / 1e6,
            "scan": s3[71], "ref": (struct.unpack(">H", s1[12:14])[0], s1[14], s1[15], s1[16]),
            "disc": msg[6], "cat": s4[9], "num": s4[10], "unit": s4[17], "lo": struct.unpack(">I", s4[18:22])[0],
            "surface": s4[22], "pdt": pdt, **stat_fields(s4, pdt)}


def check_meta(o: dict, run: dt.date, f: int) -> None:
    """메시지 머리가 기대한 실행·예보 시간·변수·격자인지. 다르면 ValueError."""
    want = {"ni": NI, "nj": NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0,
            "ref": (run.year, run.month, run.day, 0), "disc": 0, "cat": 4, "num": 192, "unit": 1,    # 0.4.192 = NCEP 지역 표의 DSWRF (ecCodes sdswrf로 대조)
            "lo": window_start(f), "surface": 1, "stat": 0, "len": f - window_start(f)}
    bad = {k: (o[k], v) for k, v in want.items() if o[k] != v}
    if bad:
        raise ValueError(f"{run} f{f:03d}: 머리 불일치 {bad}")


def check_meta_tcdc(o: dict, run: dt.date, f: int) -> None:
    """[G3] 메시지 머리가 전운량 평균인지. GRIB 0.6.1, 층 코드 10, 통계 평균, 구간 일치. 제품 템플릿 4.8·격자 템플릿 3.0·비트맵 없음은 decode가 이미 강제한다."""
    want = {"ni": NI, "nj": NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0,
            "ref": (run.year, run.month, run.day, 0), "disc": 0, "cat": 6, "num": 1, "unit": 1,
            "lo": window_start(f), "surface": 10, "stat": 0, "len": f - window_start(f)}
    bad = {k: (o[k], v) for k, v in want.items() if o[k] != v}
    if bad:
        raise ValueError(f"{run} f{f:03d}: 머리 불일치 {bad}")


def check_meta_gespr(o: dict, run: dt.date, f: int) -> None:
    """[G4] 메시지 머리가 전운량 퍼짐인지. 0.6.1, 제품 템플릿 4.12, 파생 종류 2, 회원 30, 층 코드 10, 통계 평균, 구간 6시간, 저장 단위 1%p. 격자 템플릿 3.0·자료 표현 5.3·비트맵 없음은 decode가 강제한다."""
    want = {"ni": NI, "nj": NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0,
            "ref": (run.year, run.month, run.day, 0), "disc": 0, "cat": 6, "num": 1, "unit": 1, "lo": f - 6, "surface": 10,
            "pdt": 12, "derived": 2, "members": 30, "stat": 0, "len": 6, "E": 0, "D": 0}
    bad = {k: (o[k], v) for k, v in want.items() if o[k] != v}
    if bad:
        raise ValueError(f"{run} f{f:03d}: 머리 불일치 {bad}")


def check_meta_geavg(o: dict, run: dt.date, f: int) -> None:
    """[G5] 메시지 머리가 GEFS 평균 DSWRF인지. 0.4.192, 제품 템플릿 4.12, 파생 종류 0, 회원 30, 층 코드 1, 통계 평균, 구간 6시간, E 0, D 0 또는 −1(저장 단위 1·10 W/m²).
    격자 템플릿 3.0·자료 표현 5.3·비트맵 없음은 decode가 강제한다."""
    want = {"ni": NI, "nj": NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0,
            "ref": (run.year, run.month, run.day, 0), "disc": 0, "cat": 4, "num": 192, "unit": 1, "lo": f - 6, "surface": 1,
            "pdt": 12, "derived": 0, "members": 30, "stat": 0, "len": 6, "E": 0}
    bad = {k: (o[k], v) for k, v in want.items() if o[k] != v}
    if o["D"] not in GEAVG_UNITS:
        bad["D"] = (o["D"], tuple(GEAVG_UNITS))
    if bad:
        raise ValueError(f"{run} f{f:03d}: 머리 불일치 {bad}")


def tcdc_noise(E: int, D: int) -> float:
    """[G3] 차분 잡음 상한 11·e (%p). e = 저장 단위 ÷ 2, 저장 단위 = 2^E ÷ 10^D. n = 6일 때 (2n − 1)·e가 가장 크다."""
    return 11.0 * (2.0 ** E / 10.0 ** D) / 2.0


def box_of(y: np.ndarray) -> np.ndarray:
    """사각형 격자값 25×21 (위도 39→33, 경도 125→130)."""
    return y[ROW0:ROW1 + 1, COL0:COL1 + 1]
