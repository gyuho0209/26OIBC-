"""[AOD 조사] NOAA GEFS-Aerosols(chem a2d) 550 nm 총 AOD·먼지 AOD 받기. f024·f030·f036 순간값 메시지를 바이트 범위로 받아 해독하고 사각형 격자값만 저장한다 (GRIB 원본은 디스크에 쓰지 않는다).
조사 문서: docs/SURVEY_aod_20261106.md (사용자 결정 2026-11-06: [G5]로 닫은 범위를 AOD 한 주제에 한해 다시 연다. 학습 없음, 진단만)

    python outputs/aod_20261106/fetch_gefs_aod.py --plan              # 접속 없이 계획만 출력
    python outputs/aod_20261106/fetch_gefs_aod.py --limit 2           # 남은 실행 중 앞에서 2회만 (형식·속도 확인)
    python outputs/aod_20261106/fetch_gefs_aod.py                     # 전체. 끊기면 같은 명령으로 이어받는다
    python outputs/aod_20261106/fetch_gefs_aod.py --verify            # 접속 없이 저장본 점검, manifest.csv 작성
(프로젝트 .venv의 python으로 실행한다)

자료: 대상일 전날 00 UTC 실행(R = 대상일 − 1일)의 chem a2d f024·f030·f036. 순간값("N hour fcst"). f024 = 대상일 09:00 KST, f030 = 15:00, f036 = 21:00.
줄: AOTK:entire atmosphere:N hour fcst:aerosol=Total aerosol(또는 Dust dry):aerosol_size <2e-05:aerosol_wavelength >=5.45e-07,<=5.65e-07 (2022-10-18 이전 실행은 이름이 Total Aerosol·Dust Dry로 대문자라 대소문자를 무시한다).
영역: G1과 같은 33~39°N·125~130°E 525점 (발전소 좌표를 읽지 않는다). 늦은 실행은 받지 않는다: chem 게시 시각 전수 조회(outputs/aod_20261106/chem_times.csv)로 정한 날짜를 아래에 고정했다.

저장 (data/external/gefs_aod/, 다른 저장본은 건드리지 않는다):
  runs/YYYYMMDD.npz  values float32 (f 3개, 변수 2개[총 AOD, 먼지 AOD], 위도 25개 39→33, 경도 21개 125→130), meta JSON(메시지별 주소·바이트 범위·SHA256·Last-Modified·ETag·.idx Last-Modified·머리·저장 정밀도)
  manifest.csv, fetch.log, failures.jsonl
받기 점검(어긋나면 그 실행을 저장하지 않고 종료 코드로 알린다. 다른 변수·파일로 바꾸지 않는다): .idx 줄이 변수마다 정확히 1개이고 실행·예보 시간(N hour fcst = f)이 일치, 머리(0.20.102, 제품 템플릿 4.48,
  에어로졸 종류 코드, 시간 단위 시간, 예보 시간 = f, 층 코드 10, 격자 템플릿 3.0, 자료 표현 5.3, 비트맵 없음, 점 수 1440×721), 525점 결측 0, 값 0~10(AOD), grib·.idx 게시가 00 UTC + 8시간 이내.
종료 코드: 0 완료, 1 일부 실패(다시 실행하면 이어받음), 2 연속 실패로 중단, 3 전원 끊김, 4 저장본 점검 실패.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures as cf, ctypes, csv, datetime as dt, hashlib, io, json, os, re, struct, sys, threading, time, zipfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gfs_grib import FIRST_RUN, LAST_RUN, box_of, decode, NI, NJ                      # noqa: E402
from fetch_gfs import EVAL_FIRST_RUN, MAX_CONSECUTIVE_FAIL, POWER_POLL_SEC, http_get   # noqa: E402

BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
OUT = os.path.join(ROOT, "data", "external", "gefs_aod")
RUNS = os.path.join(OUT, "runs")
FS = (24, 30, 36)
VARS = ("tot", "dust")
LABEL = {"tot": "total aerosol", "dust": "dust dry"}
ATYPE = {"tot": "f230", "dust": "f231"}              # 제품 정의 절 12~13번째 옥텟 (2026-05-01 f024에서 확인한 값)
SHAPE = (len(FS), len(VARS), 25, 21)
COLS = ["run", "f", "var", "url", "start", "end", "sha256", "last_modified", "etag", "idx_last_modified", "E", "D", "nbits", "atype"]
AOD_MAX, TOL = 10.0, 1e-6
SRC_LIMIT_MIN = -420                  # 대상일 0시 KST 기준 분. 실행 날짜 08:00 UTC = 전날 17:00 KST
LOCK = threading.Lock()
IDX_RE = re.compile(r"^(\d+):(\d+):d=(\d{10}):AOTK:entire atmosphere:(\d+) hour fcst:aerosol=(Total aerosol|Dust dry):aerosol_size <2e-05:aerosol_wavelength >=5\.45e-07,<=5\.65e-07[ \t\r]*$", re.M | re.I)
NEXT_RE = re.compile(r"^\d+(?:\.\d+)?:(\d+):", re.M)

# 받지 않는 실행: chem 게시 시각 전수 조회(2026-11-06, outputs/aod_20261106/chem_times.csv, HEAD 11,370회)에서 grib 또는 .idx가 00 UTC + 8시간을 넘은 날.
# Last-Modified는 다시 올리면 바뀌므로 날짜를 고정한다. 8일 모두 기존 GEFS 늦은 실행([G4]·[G5]) 목록 안에 있고, chem만 늦은 날은 없다. 404(없음)인 날은 0일이다.
# 2022-01-06 .idx f024 +657분 / 2022-10-19 grib f030 +319분 / 2023-01-20 .idx f036 +718분 / 2024-04-16 .idx f036 +795분 / 2025-06-28 .idx f036 +170분 / 2025-12-18 .idx f036 +325분 / 2025-12-19 .idx f024 +388분 / 2026-01-25 .idx f030 +489분
# (분 = Last-Modified − 실행 날짜 08:00 UTC). 나머지 1,887일의 최댓값은 −30.5분(2021-12-04), 중앙 −213.8분.
CHEM_LATE_RUNS: frozenset = frozenset({dt.date(2022, 1, 6), dt.date(2022, 10, 19), dt.date(2023, 1, 20), dt.date(2024, 4, 16),
                                       dt.date(2025, 6, 28), dt.date(2025, 12, 18), dt.date(2025, 12, 19), dt.date(2026, 1, 25)})


def run_days() -> list[dt.date]:
    n = (LAST_RUN - FIRST_RUN).days + 1
    return [d for d in (FIRST_RUN + dt.timedelta(days=i) for i in range(n)) if d not in CHEM_LATE_RUNS]


def order_runs() -> list[dt.date]:
    """평가 구간 실행 먼저, 그다음 최근부터."""
    days = run_days()
    return [d for d in days if d >= EVAL_FIRST_RUN] + sorted((d for d in days if d < EVAL_FIRST_RUN), reverse=True)


def url(run: dt.date, f: int) -> str:
    return f"{BASE}/gefs.{run:%Y%m%d}/00/chem/pgrb2ap25/gefs.chem.t00z.a2d_0p25.f{f:03d}.grib2"


def source_minutes(lm: str, run: dt.date) -> float:
    t = dt.datetime.strptime(lm, "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=dt.timezone.utc)
    return (t - dt.datetime(run.year, run.month, run.day, tzinfo=dt.timezone.utc)).total_seconds() / 60 - 900


def parse_idx(text: str, run: dt.date, f: int) -> dict:
    """.idx에서 변수별 메시지의 바이트 범위. 변수마다 정확히 한 줄이 아니거나 실행·예보 시간이 다르면 ValueError."""
    found = list(IDX_RE.finditer(text))
    out = {}
    for v in VARS:
        hit = [m for m in found if m.group(5).lower() == LABEL[v]]
        if len(hit) != 1:
            raise ValueError(f"{run} f{f:03d}: {LABEL[v]} 550nm AOTK 줄 {len(hit)}개")
        m = hit[0]
        if m.group(3) != f"{run:%Y%m%d}00" or int(m.group(4)) != f:
            raise ValueError(f"{run} f{f:03d}: {LABEL[v]} 줄의 실행 {m.group(3)}·예보 {m.group(4)}시간이 다름")
        nxt = NEXT_RE.search(text, m.end())
        if not nxt:
            raise ValueError(f"{run} f{f:03d}: {LABEL[v]}가 마지막 줄이라 끝 위치를 알 수 없음")
        out[v] = {"start": int(m.group(2)), "end": int(nxt.group(1)) - 1}
    return out


def sections(msg: bytes) -> dict:
    pos, s = 16, {}
    while msg[pos:pos + 4] != b"7777":
        n, sec = struct.unpack(">IB", msg[pos:pos + 5])
        s[sec] = (pos, msg[pos:pos + n])
        pos += n
    return s


def decode_aod(msg: bytes, run: dt.date, f: int, var: str) -> tuple[np.ndarray, dict]:
    """제품 템플릿 4.48(에어로졸 광학 성질) 메시지. 제품 정의 절의 템플릿 번호만 8로 바꾼 사본을 기존 decode에 넘겨 같은 해독 경로(격자 3.0·자료 표현 5.3·비트맵 없음)를 쓴다.
    제품 정의 절은 직접 점검한다. 어긋나면 ValueError."""
    if msg[:4] != b"GRIB" or msg[7] != 2:
        raise ValueError("GRIB2 메시지 아님")
    sec = sections(msg)
    pos4, s4 = sec[4]
    pdt = struct.unpack(">H", s4[7:9])[0]
    atype = s4[11:13].hex()
    ftime = struct.unpack(">I", s4[42:46])[0]
    bad = {}
    for k, got, want in (("pdt", pdt, 48), ("cat", s4[9], 20), ("num", s4[10], 102), ("atype", atype, ATYPE[var]), ("unit", s4[41], 1), ("ftime", ftime, f),
                         ("surface", s4[46], 10), ("len", len(s4), 58)):
        if got != want:
            bad[k] = (got, want)
    if bad:
        raise ValueError(f"{run} f{f:03d} {var}: 제품 정의 절 불일치 {bad}")
    m2 = bytearray(msg)
    m2[pos4 + 7:pos4 + 9] = struct.pack(">H", 8)
    o = decode(bytes(m2))
    want = {"ni": NI, "nj": NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0, "ref": (run.year, run.month, run.day, 0), "disc": 0}
    badh = {k: (o[k], v) for k, v in want.items() if o[k] != v}
    if badh:
        raise ValueError(f"{run} f{f:03d} {var}: 머리 불일치 {badh}")
    box = box_of(o["y"]).astype(np.float64)
    if not np.isfinite(box).all() or box.min() < -TOL or box.max() > AOD_MAX:
        raise ValueError(f"{run} f{f:03d} {var}: 525점 값 범위 밖({np.nanmin(box):.6f}~{np.nanmax(box):.6f}) 또는 결측")
    return box.astype(np.float32), {"E": o["E"], "D": o["D"], "nbits": o["nbits"], "atype": atype}


def fetch_run(run: dt.date, stop: threading.Event) -> int | None:
    vals, meta, total = np.empty(SHAPE, dtype=np.float32), [], 0
    for i, f in enumerate(FS):
        if stop.is_set():
            return None
        u = url(run, f)
        text, ihdr = http_get(u + ".idx")
        pos = parse_idx(text.decode(), run, f)
        for j, v in enumerate(VARS):
            p = pos[v]
            body, hdr = http_get(u, (p["start"], p["end"]))
            if len(body) != p["end"] - p["start"] + 1:
                raise ValueError(f"{run} f{f:03d} {v}: 받은 길이 {len(body)} ≠ 요청 {p['end'] - p['start'] + 1}")
            lm, ilm = hdr.get("Last-Modified", ""), ihdr.get("Last-Modified", "")
            for name, val in (("grib", lm), (".idx", ilm)):
                s = source_minutes(val, run)
                if s > SRC_LIMIT_MIN:
                    raise ValueError(f"{run} f{f:03d}: {name} 게시 {s:.1f}분 > {SRC_LIMIT_MIN}분")
            box, hd = decode_aod(body, run, f, v)
            vals[i, j] = box
            total += len(body)
            meta.append({"f": f, "var": v, "url": u, "start": p["start"], "end": p["end"], "sha256": hashlib.sha256(body).hexdigest().upper(), "last_modified": lm,
                         "etag": hdr.get("ETag", "").strip('"'), "idx_last_modified": ilm, **hd})
    buf = io.BytesIO()
    np.savez_compressed(buf, values=vals, f=np.array(FS, dtype=np.int16), meta=np.array(json.dumps(meta)))
    p = run_path(run)
    tmp = f"{p}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as o_:
        o_.write(buf.getvalue())
        o_.flush()
        os.fsync(o_.fileno())
    os.replace(tmp, p)
    return total


def run_path(run: dt.date) -> str:
    return os.path.join(RUNS, f"{run:%Y%m%d}.npz")


def is_complete(run: dt.date) -> bool:
    p = run_path(run)
    if not os.path.exists(p):
        return False
    try:
        with np.load(p) as z:
            return z["values"].shape == SHAPE and z["f"].tolist() == list(FS) and len(json.loads(str(z["meta"]))) == len(FS) * len(VARS)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def say(msg: str) -> None:
    line = f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with LOCK, open(os.path.join(OUT, "fetch.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def download(limit: int | None, workers: int) -> int:
    os.makedirs(RUNS, exist_ok=True)
    from cv3_blend_seedsets import on_ac_power
    from train_final import power_gate, power_watch
    gate = power_gate(on_ac_power())
    if gate == "멈춤":
        say("[중단] 배터리로 동작 중이다. 전원을 연결한 뒤 다시 실행한다")
        return 3
    if gate == "경고":
        say("[경고] 전원 상태를 알 수 없음 → 확인 없이 계속한다")
    power_ok = power_watch(on_ac_power)
    order = order_runs()
    todo = [r for r in order if not is_complete(r)]
    say(f"시작: 전체 {len(order)}회 중 완료 {len(order) - len(todo)}회, 남은 {len(todo)}회, 동시 {workers}개")
    if limit:
        todo = todo[:limit]
    if not todo:
        say("받을 실행이 없다")
        return 0
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    stop = threading.Event()
    done, failed, bytes_, consecutive, t0, rc = 0, [], 0, 0, time.time(), 0
    last_power, last_say = time.time(), time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_run, r, stop): r for r in todo}
        pending = set(futs)
        while pending:
            finished, pending = cf.wait(pending, timeout=5, return_when=cf.FIRST_COMPLETED)
            for fu in finished:
                run = futs[fu]
                if fu.cancelled():
                    continue
                try:
                    n = fu.result()
                except Exception as e:
                    failed.append(run)
                    consecutive += 1
                    with LOCK, open(os.path.join(OUT, "failures.jsonl"), "a", encoding="utf-8") as o:
                        o.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "run": run.isoformat(), "type": type(e).__name__, "msg": str(e)[:300]}, ensure_ascii=False) + "\n")
                    say(f"[실패] 실행 {run}: {type(e).__name__} {str(e)[:160]}")
                    if consecutive >= MAX_CONSECUTIVE_FAIL and not stop.is_set():
                        say(f"[중단] 연속 실패 {consecutive}회. 확인한 뒤 같은 명령으로 이어받는다")
                        rc = 2
                        stop.set()
                    continue
                if n is None:
                    continue
                consecutive = 0
                done += 1
                bytes_ += n
            now = time.time()
            if now - last_power >= POWER_POLL_SEC:
                last_power = now
                if not power_ok() and not stop.is_set():
                    say("[중단] 전원이 끊겼다. 받던 실행은 버리고 멈춘다. 전원 연결 후 같은 명령으로 이어받는다")
                    rc = 3
                    stop.set()
            if now - last_say >= 60 and done:
                last_say = now
                say(f"진행: {done}/{len(todo)}회, 실패 {len(failed)}, {bytes_ / 1e9:.2f} GB, {bytes_ / (now - t0) / 1e6:.2f} MB/s, 남은 시간 약 {max(len(todo) - done - len(failed), 0) * (now - t0) / done / 3600:.2f}시간")
            if stop.is_set():
                for fu in pending:
                    fu.cancel()
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    el = time.time() - t0
    say(f"끝: 이번에 {done}회, {bytes_ / 1e9:.3f} GB, {el / 60:.1f}분, {bytes_ / max(el, 1e-9) / 1e6:.2f} MB/s, 실패 {len(failed)}회")
    return rc or (1 if failed else 0)


def scan_store() -> dict:
    order = sorted(order_runs())
    out = {"order": order, "missing": [], "nan": [], "problems": [], "rows": [], "src_max": float("-inf"), "prec": collections.Counter(), "atype": collections.Counter(), "vmax": {v: 0.0 for v in VARS},
           "vmin": {v: 9.0 for v in VARS}}
    for run in order:
        if not is_complete(run):
            out["missing"].append(run)
            continue
        with np.load(run_path(run)) as z:
            v, meta = z["values"], json.loads(str(z["meta"]))
        if not np.isfinite(v).all():
            out["nan"].append(run)
        for j, name in enumerate(VARS):
            out["vmax"][name] = max(out["vmax"][name], float(np.nanmax(v[:, j])))
            out["vmin"][name] = min(out["vmin"][name], float(np.nanmin(v[:, j])))
        for m in meta:
            for nm in ("last_modified", "idx_last_modified"):
                s = source_minutes(m[nm], run)
                out["src_max"] = max(out["src_max"], s)
                if s > SRC_LIMIT_MIN:
                    out["problems"].append(f"{run} f{m['f']:03d} {m['var']}: {nm} 게시 {s:.1f}분")
            if m["atype"] != ATYPE[m["var"]]:
                out["problems"].append(f"{run} f{m['f']:03d} {m['var']}: 에어로졸 종류 {m['atype']}")
            out["prec"][(m["var"], m["E"], m["D"])] += 1
            out["atype"][(m["var"], m["atype"])] += 1
            out["rows"].append([run.isoformat(), m["f"], m["var"], m["url"], m["start"], m["end"], m["sha256"], m["last_modified"], m["etag"], m["idx_last_modified"], m["E"], m["D"], m["nbits"], m["atype"]])
    out["rows"].sort(key=lambda x: (x[0], x[1], x[2]))
    n_msg = len(order) * len(FS) * len(VARS)
    if not out["missing"] and len(out["rows"]) != n_msg:
        out["problems"].append(f"메시지 수 {len(out['rows']):,} ≠ {n_msg:,}")
    return out


def verify() -> int:
    s = scan_store()
    order, missing, nan_runs = s["order"], s["missing"], s["nan"]
    print(f"계획 실행 {len(order)}회 ({FIRST_RUN}~{LAST_RUN}, 늦은 실행 {len(CHEM_LATE_RUNS)}일 제외): 완료 {len(order) - len(missing)}회, 없음 {len(missing)}회, NaN 있는 실행 {len(nan_runs)}회")
    if len(order) > len(missing):
        print(f"값 범위 총 AOD {s['vmin']['tot']:.4f}~{s['vmax']['tot']:.4f}, 먼지 AOD {s['vmin']['dust']:.4f}~{s['vmax']['dust']:.4f}, 게시 시각 최댓값 {s['src_max']:.1f}분 (기준 {SRC_LIMIT_MIN}분)")
        print("저장 정밀도 (변수, E, D): " + ", ".join(f"{k} {v:,}개" for k, v in sorted(s["prec"].items())))
        print("에어로졸 종류 코드: " + ", ".join(f"{k} {v:,}개" for k, v in sorted(s["atype"].items())))
    if missing:
        print(f"없는 실행 앞 10개: {[str(r) for r in missing[:10]]}")
        print("manifest.csv는 전체가 받아진 뒤에 쓴다")
    else:
        p = os.path.join(OUT, "manifest.csv")
        with open(p + ".tmp", "w", newline="", encoding="utf-8") as o:
            w = csv.writer(o, lineterminator="\n")
            w.writerow(COLS)
            w.writerows(s["rows"])
        os.replace(p + ".tmp", p)
        with open(p, "rb") as o:
            print(f"manifest.csv {len(s['rows']):,}행, SHA256 {hashlib.sha256(o.read()).hexdigest().upper()}")
    if s["problems"]:
        print(f"[받기 점검 실패] {len(s['problems'])}건, 앞 10개: {s['problems'][:10]}")
    return 4 if (missing or nan_runs or s["problems"]) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.plan:
        days = run_days()
        print(f"실행 {FIRST_RUN}~{LAST_RUN}, chem 늦은 실행 {len(CHEM_LATE_RUNS)}일 제외 → {len(days)}회 × f{FS[0]:03d}·f{FS[1]:03d}·f{FS[2]:03d} × 변수 {len(VARS)}개 = 메시지 {len(days) * len(FS) * len(VARS):,}개, 요청 {len(days) * len(FS) * (1 + len(VARS)):,}회")
        print(f"주소 {url(days[0], FS[0])} (와 .idx), 저장 {OUT}")
        print(f"완료 {sum(is_complete(d) for d in days)}회")
        return 0
    if a.verify:
        return verify()
    return download(a.limit, a.workers)


if __name__ == "__main__":
    sys.exit(main())
