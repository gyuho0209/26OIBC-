"""[P22] CAMS 전 지구 예보(ADS) GRIB1 공통 코드: 요청 목록·GRIB1 해독(numpy만 사용). 규칙: CLAUDE.md [P22], 설계 docs/PLAN_p22_20261111.md.

자료 생성 시각: 대상일 D의 D-2 12 UTC 실행. 공개 보장 시각은 D-2 22:00 UTC = D-1 07:00 KST → 대상일 0시 기준 −1020분.
  문서 원문 (ECMWF Confluence "CAMS: Global atmospheric composition forecast data documentation"):
  "12 UTC forecast data availability guaranteed by 22:00 UTC"
출처: ADS "CAMS global atmospheric composition forecasts" (cams-global-atmospheric-composition-forecasts, DOI 10.24381/04a0b097, CC-BY-4.0).
  "data available from the ADS has been pre-interpolated to a regular 0.4°x 0.4° latitude/longitude grid"
  "Model level fields are in GRIB2 format. All other fields are in GRIB1, unless otherwise indicated."
영역: 33~39°N, 125~130°E 고정 (GFS·GEFS와 같은 사각형, 발전소 좌표를 읽지 않고 정했다).
예보 시간: 대상일 ts 시 h의 끝 예보 시간 L = 27 + h (D-2 12 UTC → D-1 (15 + h) UTC). h 6~20만 쓰고, 차분 때문에 L − 1까지 받는다 → 32~47.

해독기는 GRIB1 단순 압축·위경도 격자(자료 표현 0)·비트맵 없음·주사 방식 0만 받는다. 그 밖의 형식은 ValueError (자동으로 다른 형식으로 바꾸지 않는다).
값 = (R + X·2^E) ÷ 10^D. R은 IBM 단정도 실수, E·D는 부호-크기 정수.
"""
from __future__ import annotations
import datetime as dt
import numpy as np

DATASET = "cams-global-atmospheric-composition-forecasts"
VARS = {"surface_solar_radiation_downwards": 169, "surface_solar_radiation_downward_clear_sky": 228129, "total_cloud_cover": 164}
SHORT = {169: "ssrd", 228129: "ssrdc", 164: "tcc"}
STEPS = list(range(32, 48))                       # L − 1 = 32 ~ L = 47
H_FIRST, H_LAST = 6, 20
L_OFF = 27                                        # L = 27 + h
FIRST_RUN = dt.date(2021, 1, 17)                  # 학습 자료 첫 대상일 2021-01-19의 실행
LAST_RUN = dt.date(2026, 5, 29)                   # 평가 구간 마지막 대상일 2026-05-31의 실행
RUN_HOUR = 12
AREA = [39, 125, 33, 130]                         # 북·서·남·동
LAT_N, LAT_S, LON_W, LON_E = 39.0, 33.0, 125.0, 130.0
SRC_MIN = -1020                                   # D-2 22:00 UTC = D-1 07:00 KST


def run_days() -> list[dt.date]:
    n = (LAST_RUN - FIRST_RUN).days + 1
    return [FIRST_RUN + dt.timedelta(days=i) for i in range(n)]


def months() -> list[tuple[dt.date, dt.date]]:
    """달마다 (첫 실행, 마지막 실행). 첫 달·마지막 달은 범위에 맞춰 자른다."""
    out, d = [], FIRST_RUN
    while d <= LAST_RUN:
        nxt = (d.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        out.append((d, min(nxt - dt.timedelta(days=1), LAST_RUN)))
        d = nxt
    return out


def request_for(first: dt.date, last: dt.date, variables=None, steps=None) -> dict:
    """ADS 요청 (모든 값은 문자열, 문서: "Currently only strings should be used as keyword values")."""
    return {"variable": list(variables or VARS), "date": [f"{first:%Y-%m-%d}/{last:%Y-%m-%d}"], "time": [f"{RUN_HOUR:02d}:00"],
            "leadtime_hour": [str(s) for s in (steps or STEPS)], "type": ["forecast"], "data_format": "grib", "area": list(AREA)}


# ---------------------------------------------------------------- GRIB1 해독
def _u(b: bytes) -> int:
    return int.from_bytes(b, "big")


def _sm(b: bytes) -> int:
    """부호-크기 정수 (첫 비트 = 부호)."""
    v = int.from_bytes(b, "big")
    top = 1 << (8 * len(b) - 1)
    return -(v - top) if v & top else v


def _ibm(b: bytes) -> float:
    """IBM 단정도 실수: 부호 1비트, 지수 7비트(16진, 치우침 64), 가수 24비트."""
    v = int.from_bytes(b, "big")
    sign = -1.0 if v >> 31 else 1.0
    exp = (v >> 24) & 0x7F
    man = v & 0xFFFFFF
    return sign * man / float(1 << 24) * 16.0 ** (exp - 64)


def _unpack(data: bytes, nbits: int, n: int) -> np.ndarray:
    if nbits == 0:
        return np.zeros(n, dtype="float64")
    need = (n * nbits + 7) // 8
    if len(data) < need:
        raise ValueError(f"자료 길이 부족: {len(data)} < {need}")
    bits = np.unpackbits(np.frombuffer(data[:need], dtype=np.uint8))[: n * nbits].reshape(n, nbits)
    w = (1 << np.arange(nbits - 1, -1, -1, dtype=np.uint64))
    return (bits.astype(np.uint64) @ w).astype("float64")


def decode(msg: bytes) -> dict:
    """GRIB1 메시지 하나 → 머리 정보와 값 (Nj × Ni, 북 → 남, 서 → 동). 받지 않는 형식이면 ValueError."""
    if msg[:4] != b"GRIB":
        raise ValueError("GRIB 머리 아님")
    total, edition = _u(msg[4:7]), msg[7]
    if edition != 1:
        raise ValueError(f"GRIB{edition} (GRIB1만 받음)")
    if len(msg) != total or msg[-4:] != b"7777":
        raise ValueError("메시지 길이·끝 표시 불일치")
    p = 8
    pds = msg[p:p + _u(msg[p:p + 3])]
    p += len(pds)
    flag = pds[7]
    if not flag & 0x80:
        raise ValueError("GDS 없음")
    if flag & 0x40:
        raise ValueError("비트맵 있음")
    table, param = pds[3], pds[8]
    yoc, month, day, hour, minute = pds[12], pds[13], pds[14], pds[15], pds[16]
    unit, p1, p2, tri = pds[17], pds[18], pds[19], pds[20]
    century = pds[24]
    D = _sm(pds[26:28])
    if unit != 1:
        raise ValueError(f"시간 단위 {unit} (1 = 시간만 받음)")
    if tri in (0, 1):
        step = p1
    elif tri == 10:
        step = p1 * 256 + p2
    elif tri in (2, 3, 4, 5):
        step = p2
    else:
        raise ValueError(f"시간 범위 표시 {tri}")
    gds = msg[p:p + _u(msg[p:p + 3])]
    p += len(gds)
    if gds[5] != 0:
        raise ValueError(f"자료 표현 {gds[5]} (0 = 위경도만 받음)")
    ni, nj = _u(gds[6:8]), _u(gds[8:10])
    la1, lo1 = _sm(gds[10:13]) / 1000.0, _sm(gds[13:16]) / 1000.0
    la2, lo2 = _sm(gds[17:20]) / 1000.0, _sm(gds[20:23]) / 1000.0
    di, dj, scan = _u(gds[23:25]) / 1000.0, _u(gds[25:27]) / 1000.0, gds[27]
    if scan != 0:
        raise ValueError(f"주사 방식 {scan} (0만 받음)")
    bds = msg[p:p + _u(msg[p:p + 3])]
    bflag = bds[3]
    if bflag & 0xF0:
        raise ValueError(f"BDS 표시 {bflag >> 4:04b} (격자점·단순 압축·실수만 받음)")
    E = _sm(bds[4:6])
    R = _ibm(bds[6:10])
    nbits = bds[10]
    n = ni * nj
    X = _unpack(bds[11:], nbits, n)
    vals = (R + X * 2.0 ** E) / 10.0 ** D
    pid = param if table == 128 else table * 1000 + param
    return {"edition": edition, "table": table, "param": param, "pid": pid, "run": dt.datetime((century - 1) * 100 + yoc, month, day, hour, minute),
            "step": step, "tri": tri, "ni": ni, "nj": nj, "la1": la1, "lo1": lo1, "la2": la2, "lo2": lo2, "di": di, "dj": dj,
            "D": D, "E": E, "R": R, "nbits": nbits, "unit_val": 2.0 ** E / 10.0 ** D, "values": vals.reshape(nj, ni)}


def messages(blob: bytes) -> list[bytes]:
    """파일 → 메시지 목록. 메시지 사이에 다른 바이트가 있으면 ValueError."""
    out, p = [], 0
    while p < len(blob):
        if blob[p:p + 4] != b"GRIB":
            raise ValueError(f"위치 {p}에 GRIB 머리 아님")
        n = _u(blob[p + 4:p + 7])
        out.append(blob[p:p + n])
        p += n
    return out


def grid_axes(o: dict) -> tuple[np.ndarray, np.ndarray]:
    """(위도 북 → 남, 경도 서 → 동)."""
    lat = o["la1"] - o["dj"] * np.arange(o["nj"])
    lon = o["lo1"] + o["di"] * np.arange(o["ni"])
    return lat, lon


def box_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """사각형 33~39°N·125~130°E 안 (양 끝 포함, 0.001° 여유)."""
    eps = 1e-3
    a = (lat >= LAT_S - eps) & (lat <= LAT_N + eps)
    b = (lon >= LON_W - eps) & (lon <= LON_E + eps)
    return a[:, None] & b[None, :]
