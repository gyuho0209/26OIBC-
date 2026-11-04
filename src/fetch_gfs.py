"""NOAA GFS DSWRF 받기. 메시지를 바이트 범위로 받아 해독하고 사각형 격자값만 저장한다.

    python src/fetch_gfs.py --plan              # 접속 없이 계획만 출력
    python src/fetch_gfs.py --limit 32          # 남은 실행 중 앞에서 32회만 (속도 실측)
    python src/fetch_gfs.py                     # 전체. 끊기면 같은 명령으로 이어받는다
    python src/fetch_gfs.py --verify            # 접속 없이 저장본 점검, manifest.csv 작성

자료 생성 시각: 대상일 전날 00 UTC 실행. 공개는 전날 12:55 KST 무렵으로 대상일 0시 기준 −665분. 전날 17:00 KST(−420분)보다 이르다.
출처·라이선스·영역·예보 시간: src/gfs_grib.py 머리말, docs/PLAN_gfs_20261103.md. 발전소 좌표와 대회 자료는 읽지 않는다.
실행 범위: 2021-03-23~2026-05-30, 늦게 올라온 4일 제외(gfs_grib.LATE_RUNS, 그 대상일은 NaN). 평가 구간 실행을 먼저 받는다.

저장 (data/external/gfs/):
  runs/YYYYMMDD.npz  values float32 (f 16개, 위도 25개 39→33, 경도 21개 125→130), meta JSON(메시지별 주소·바이트 범위·SHA256·Last-Modified)
  manifest.csv       --verify가 만드는 전체 목록. 해시를 출력한다
  fetch.log, failures.jsonl
이어받기: 실행 하나를 임시 파일에 다 쓴 뒤 이름을 바꾸므로 끊겨도 완성된 파일만 남는다. 시작할 때 저장본을 열어 보고 온전한 실행은 건너뛴다.
전원: 시작할 때와 실행 중에 전원을 확인하고, 배터리로 확인되면 (시작 때는 받지 않고, 실행 중이면 받던 실행을 버리고) 종료 코드 3으로 멈춘다.
      전원 상태를 알 수 없으면(Windows 밖 등) 경고만 출력하고 계속한다. 판단은 train_final.power_gate·power_watch, 상태는 cv3_blend_seedsets.on_ac_power를 그대로 쓴다.
      실행 중에만 시스템 절전 진입을 막는다 (Windows 전용 호출, 프로세스가 끝나면 자동 해제, 설정은 바꾸지 않음).
종료 코드: 0 완료, 1 일부 실패(다시 실행하면 이어받음), 2 연속 실패로 중단, 3 전원 끊김, 4 저장본 점검 실패.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, ctypes, csv, datetime as dt, hashlib, http.client, io, json, os, random, sys, threading, time, urllib.parse, zipfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfs_grib import (AWS, F_FIRST, F_LAST, FIRST_RUN, LAST_RUN, LATE_RUNS, LAT_N, LAT_S, LON_E, LON_W, box_of, check_meta, decode, grib_url, parse_idx, run_days)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "external", "gfs")
RUNS = os.path.join(OUT, "runs")
EVAL_FIRST_RUN = dt.date(2025, 5, 31)
FS = list(range(F_FIRST, F_LAST + 1))
SHAPE = (len(FS), 25, 21)
VMAX = 1400.0                # W/m². 지표 평균 복사가 넘을 수 없는 값
MAX_CONSECUTIVE_FAIL = 32
POWER_POLL_SEC = 15
LOCK = threading.Lock()
_UA = {"User-Agent": "Mozilla/5.0 (research; OIBC GFS fetch)"}
_TLS = threading.local()     # 스레드마다 연결 하나를 재사용한다. 리다이렉트는 따라가지 않는다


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


def run_path(run: dt.date) -> str:
    return os.path.join(RUNS, f"{run:%Y%m%d}.npz")


def order_runs() -> list[dt.date]:
    """평가 구간 실행 먼저, 그다음 학습 구간을 최근부터."""
    days = run_days()
    return [d for d in days if d >= EVAL_FIRST_RUN] + sorted((d for d in days if d < EVAL_FIRST_RUN), reverse=True)


def is_complete(run: dt.date) -> bool:
    p = run_path(run)
    if not os.path.exists(p):
        return False
    try:
        with np.load(p) as z:
            return z["values"].shape == SHAPE and z["f"].tolist() == FS and len(json.loads(str(z["meta"]))) == len(FS)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def say(msg: str) -> None:
    line = f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with LOCK, open(os.path.join(OUT, "fetch.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch_run(run: dt.date, stop: threading.Event) -> int | None:
    """실행 하나. 반환 받은 바이트 수, 중단되면 None. 파일은 다 받은 뒤에만 나타난다."""
    vals, meta, total = np.empty(SHAPE, dtype=np.float32), [], 0
    for i, f in enumerate(FS):
        if stop.is_set():
            return None
        m = fetch_message(run, f)
        o = decode(m["msg"])
        check_meta(o, run, f)
        y = o["y"]
        if not np.isfinite(y).all() or y.min() < -1.0 or y.max() > VMAX:
            raise ValueError(f"{run} f{f:03d}: 값 범위 밖 ({y.min():.3f}~{y.max():.3f})")
        vals[i] = box_of(y)
        total += len(m["msg"])
        meta.append({k: m[k] for k in ("url", "start", "end", "lo", "hi", "sha256", "last_modified", "etag")} | {"f": f})
    buf = io.BytesIO()
    np.savez_compressed(buf, values=vals, f=np.array(FS, dtype=np.int16), meta=np.array(json.dumps(meta)))
    p = run_path(run)
    tmp = f"{p}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as o:
        o.write(buf.getvalue())
        o.flush()
        os.fsync(o.fileno())
    os.replace(tmp, p)
    return total


def download(limit: int | None, workers: int) -> int:
    os.makedirs(RUNS, exist_ok=True)
    from cv3_blend_seedsets import on_ac_power              # 기존 전원 상태 함수 (True 연결 / False 배터리 / None 알 수 없음)
    from train_final import power_gate, power_watch         # 기존 판단 규칙 (배터리 = 멈춤, 알 수 없음 = 경고 후 계속)
    gate = power_gate(on_ac_power())
    if gate == "멈춤":
        say("[중단] 배터리로 동작 중이다. 전원을 연결한 뒤 다시 실행한다")
        return 3
    if gate == "경고":
        say("[경고] 전원 상태를 알 수 없음 (Windows 밖 등) → 확인 없이 계속한다")
    power_ok = power_watch(on_ac_power)                     # 실행 중 감시: 배터리로 확인될 때만 False
    order = order_runs()
    todo = [r for r in order if not is_complete(r)]
    say(f"시작: 전체 {len(order)}회 중 완료 {len(order) - len(todo)}회, 남은 {len(todo)}회, 동시 {workers}개")
    if limit:
        todo = todo[:limit]
    if not todo:
        say("받을 실행이 없다")
        return 0
    if os.name == "nt":                                               # 절전 방지는 Windows에서만 (다른 OS는 건너뜀)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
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
                        say(f"[중단] 연속 실패 {consecutive}회. 네트워크를 확인한 뒤 같은 명령으로 이어받는다")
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
                rate = bytes_ / (now - t0)
                left = max(len(todo) - done - len(failed), 0)
                say(f"진행: {done}/{len(todo)}회, 실패 {len(failed)}, {bytes_ / 1e9:.2f} GB, {rate / 1e6:.2f} MB/s, 남은 시간 약 {left * (now - t0) / done / 3600:.2f}시간")
            if stop.is_set():
                for fu in pending:
                    fu.cancel()
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)    # ES_CONTINUOUS (해제)
    el = time.time() - t0
    say(f"끝: 이번에 {done}회, {bytes_ / 1e9:.3f} GB, {el / 60:.1f}분, {bytes_ / max(el, 1e-9) / 1e6:.2f} MB/s, 실행당 {el / max(done, 1):.2f}초, 실패 {len(failed)}회")
    if rc:
        return rc
    return 1 if failed else 0


def verify() -> int:
    """접속 없이 저장본 전체를 읽어 점검하고 manifest.csv를 쓴다. 값은 집계만 출력한다."""
    order = sorted(order_runs())
    missing, nan_runs, rows, by_year = [], [], [], {}
    vmin, vmax, lag_late = float("inf"), float("-inf"), []
    for run in order:
        if not is_complete(run):
            missing.append(run)
            continue
        with np.load(run_path(run)) as z:
            v, meta = z["values"], json.loads(str(z["meta"]))
        if not np.isfinite(v).all():
            nan_runs.append(run)
        vmin, vmax = min(vmin, float(v.min())), max(vmax, float(v.max()))
        by_year.setdefault(run.year, []).append(float(v.mean()))
        base = dt.datetime(run.year, run.month, run.day, tzinfo=dt.timezone.utc)
        for m in meta:
            rows.append([run.isoformat(), m["f"], m["url"], m["start"], m["end"], m["sha256"], m["last_modified"], m["etag"]])
            lag = (dt.datetime.strptime(m["last_modified"], "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=dt.timezone.utc) - base).total_seconds() / 3600
            if lag > 8:
                lag_late.append((run.isoformat(), m["f"], round(lag, 2)))
    ev = [r for r in order if r >= EVAL_FIRST_RUN]
    ev_miss = [r for r in missing if r >= EVAL_FIRST_RUN]
    ev_nan = [r for r in nan_runs if r >= EVAL_FIRST_RUN]
    print(f"계획 실행 {len(order)}회 ({FIRST_RUN}~{LAST_RUN}, 늦은 {len(LATE_RUNS)}일 제외): 완료 {len(order) - len(missing)}회, 없음 {len(missing)}회, NaN 있는 실행 {len(nan_runs)}회")
    print(f"평가 구간 실행 {len(ev)}회: 없음 {len(ev_miss)}회, NaN 있는 실행 {len(ev_nan)}회")
    if len(order) > len(missing):
        print(f"값 범위 {vmin:.3f}~{vmax:.3f} W/m², 게시까지 8시간 초과 메시지 {len(lag_late)}개 {lag_late[:10]}")
        print("연도별 실행 평균(f020~f035 구간 평균의 사각형 평균, W/m²): " + ", ".join(f"{y} {np.mean(x):.1f}({len(x)}회)" for y, x in sorted(by_year.items())))
    if missing:
        print(f"없는 실행 앞 10개: {[str(r) for r in missing[:10]]}")
        print("manifest.csv는 전체가 받아진 뒤에 쓴다")
    else:
        rows.sort(key=lambda x: (x[0], x[1]))
        p = os.path.join(OUT, "manifest.csv")
        with open(p + ".tmp", "w", newline="", encoding="utf-8") as o:
            w = csv.writer(o, lineterminator="\n")
            w.writerow(["run", "f", "url", "start", "end", "sha256", "last_modified", "etag"])
            w.writerows(rows)
        os.replace(p + ".tmp", p)
        with open(p, "rb") as o:
            print(f"manifest.csv {len(rows):,}행, SHA256 {hashlib.sha256(o.read()).hexdigest().upper()}")
    return 4 if (missing or nan_runs) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.plan:
        days = run_days()
        print(f"실행 {FIRST_RUN}~{LAST_RUN}, 늦은 실행 제외 {sorted(str(d) for d in LATE_RUNS)} → {len(days)}회 × f{F_FIRST:03d}~f{F_LAST:03d} {len(FS)}개 = 메시지 {len(days) * len(FS):,}개, 요청 {len(days) * len(FS) * 2:,}회")
        print(f"영역 {LAT_S}~{LAT_N}°N, {LON_W}~{LON_E}°E, 저장 {OUT}")
        print(f"완료 {sum(is_complete(d) for d in days)}회")
        return 0
    if a.verify:
        return verify()
    return download(a.limit, a.workers)


if __name__ == "__main__":
    sys.exit(main())
