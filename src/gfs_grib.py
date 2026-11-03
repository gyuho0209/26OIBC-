"""NOAA GFS 0.25° 지표 하향 단파 복사(DSWRF) 공통 코드: 대상 실행 목록, .idx 해석, GRIB2 해독 (numpy만 사용).

자료 생성 시각: 대상일 전날 00 UTC 실행. 공개는 전날 12:55 KST 무렵으로 대상일 0시 기준 −665분
(NCEP 생산 시각표, docs/PLAN_gfs_20261103.md 2장). 전날 17:00 KST(−420분)보다 이르다.
출처: https://registry.opendata.aws/noaa-gfs-bdp-pds (NOAA GFS, 로그인 없음, 같은 주소에서 다시 받을 수 있음).
영역: 33~39°N, 125~130°E 고정. 국토 범위의 둥근 수이며 발전소 좌표를 읽지 않고 정했다.

평균 구간: DSWRF는 6시간 구간 시작 b = 6·⌊(f−1)/6⌋부터 f까지의 평균 A(f)다. 시간 평균은
H(f) = n·A(f) − (n−1)·A(f−1), n = f − b. ts의 시 h는 그 시각에 끝나는 1시간이고 대상일 ts h의 끝 시간은 f = 15 + h다.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import http.client
import random
import re
import struct
import threading
import time
import urllib.parse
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


def run_days() -> list[dt.date]:
    """받을 실행 날짜 (늦게 올라온 실행 제외)."""
    n = (LAST_RUN - FIRST_RUN).days + 1
    return [d for d in (FIRST_RUN + dt.timedelta(days=i) for i in range(n)) if d not in LATE_RUNS]


def grib_url(run: dt.date, f: int, base: str = AWS) -> str:
    return f"{base}/gfs.{run:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p25.f{f:03d}"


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


def decode(msg: bytes) -> dict:
    """GRIB2 메시지 하나 (격자 템플릿 0, 제품 템플릿 8, 자료 표현 템플릿 3, 비트맵 없음).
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
    if gdt != 0 or pdt != 8 or drt != 3 or s6[5] != 255:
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
    return {"y": y.reshape(nj, ni), "ni": ni, "nj": nj, "nbits": nbits, "order": order, "NG": NG,
            "la1": _sm(s3[46:50]) / 1e6, "lo1": _sm(s3[50:54]) / 1e6, "la2": _sm(s3[55:59]) / 1e6, "lo2": _sm(s3[59:63]) / 1e6,
            "scan": s3[71], "ref": (struct.unpack(">H", s1[12:14])[0], s1[14], s1[15], s1[16]),
            "disc": msg[6], "cat": s4[9], "num": s4[10], "unit": s4[17], "lo": struct.unpack(">I", s4[18:22])[0],
            "surface": s4[22], "stat": s4[46], "len": struct.unpack(">I", s4[49:53])[0]}


def check_meta(o: dict, run: dt.date, f: int) -> None:
    """메시지 머리가 기대한 실행·예보 시간·변수·격자인지. 다르면 ValueError."""
    want = {"ni": NI, "nj": NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0,
            "ref": (run.year, run.month, run.day, 0), "disc": 0, "cat": 4, "num": 192, "unit": 1,    # 0.4.192 = NCEP 지역 표의 DSWRF (ecCodes sdswrf로 대조)
            "lo": window_start(f), "surface": 1, "stat": 0, "len": f - window_start(f)}
    bad = {k: (o[k], v) for k, v in want.items() if o[k] != v}
    if bad:
        raise ValueError(f"{run} f{f:03d}: 머리 불일치 {bad}")


def box_of(y: np.ndarray) -> np.ndarray:
    """사각형 격자값 25×21 (위도 39→33, 경도 125→130)."""
    return y[ROW0:ROW1 + 1, COL0:COL1 + 1]


_UA = {"User-Agent": "Mozilla/5.0 (research; OIBC GFS fetch)"}
_TLS = threading.local()                # 스레드마다 연결 하나를 재사용한다. 리다이렉트는 따라가지 않는다


class Missing(Exception):
    """서버에 파일이 없음 (404)."""


def http_get(url: str, byte_range: tuple[int, int] | None = None, tries: int = 6, timeout: int = 90) -> tuple[bytes, dict]:
    """본문과 응답 머리. 404는 Missing, 그 밖의 실패는 간격을 늘려 다시 시도한 뒤 예외."""
    u = urllib.parse.urlsplit(url)
    head = dict(_UA)
    if byte_range:
        head["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    want = 206 if byte_range else 200
    for i in range(tries):
        c = getattr(_TLS, "conn", None)
        if c is None or c.host != u.hostname:
            c = _TLS.conn = http.client.HTTPSConnection(u.hostname, timeout=timeout)
        try:
            c.request("GET", u.path, headers=head)
            r = c.getresponse()
            body = r.read()
            if r.status == 404:
                raise Missing(url)
            if r.status != want:
                raise IOError(f"HTTP {r.status} ({want} 아님): {url}")
            return body, dict(r.getheaders())
        except Missing:
            raise
        except Exception:
            c.close()
            _TLS.conn = None
            if i == tries - 1:
                raise
        time.sleep(min(60.0, 2.0 ** i) * (0.5 + random.random()))
    raise IOError(url)


def fetch_message(run: dt.date, f: int, base: str = AWS) -> dict:
    """.idx로 위치를 찾아 DSWRF 메시지 하나를 바이트 범위로 받는다. 길이가 다르면 ValueError."""
    url = grib_url(run, f, base)
    text = http_get(url + ".idx")[0].decode()
    p = parse_idx(text, run, f)
    body, hdr = http_get(url, (p["start"], p["end"]))
    if len(body) != p["end"] - p["start"] + 1:
        raise ValueError(f"{run} f{f:03d}: 받은 길이 {len(body)} ≠ 요청 {p['end'] - p['start'] + 1}")
    return {"msg": body, "url": url, "start": p["start"], "end": p["end"], "lo": p["lo"], "hi": p["hi"],
            "sha256": hashlib.sha256(body).hexdigest().upper(), "last_modified": hdr.get("Last-Modified", ""), "etag": hdr.get("ETag", "").strip('"')}
