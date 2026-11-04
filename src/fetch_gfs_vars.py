"""[G3] NOAA GFS 전운량 받기. TCDC entire atmosphere 평균 줄을 바이트 범위로 받아 해독하고 사각형 격자값만 저장한다. 규칙: CLAUDE.md [G3].

    python src/fetch_gfs_vars.py --plan              # 접속 없이 계획만 출력
    python src/fetch_gfs_vars.py --limit 2           # 남은 실행 중 앞에서 2회만 (형식·속도 확인)
    python src/fetch_gfs_vars.py                     # 전체. 끊기면 같은 명령으로 이어받는다
    python src/fetch_gfs_vars.py --verify            # 접속 없이 저장본 점검, manifest.csv 작성

자료 생성 시각: 대상일 전날 00 UTC 실행. G1과 같은 파일이라 공개는 전날 12:55 KST 무렵, 대상일 0시 기준 −665분. 전날 17:00 KST(−420분)보다 이르다.
출처·라이선스·영역·예보 시간: src/gfs_grib.py 머리말, docs/PLAN_gfs_20261103.md. 발전소 좌표와 대회 자료는 읽지 않는다.
실행 범위: G1과 같은 1,891회 (gfs_grib.run_days, 늦게 올라온 4일 제외, 그 대상일은 NaN). 평가 구간 실행을 먼저 받는다.

저장 (data/external/gfs_vars/, data/external/gfs/는 건드리지 않는다):
  runs/YYYYMMDD.npz  values float32 (f 16개, 위도 25개 39→33, 경도 21개 125→130), meta JSON(메시지별 주소·바이트 범위·SHA256·Last-Modified·ETag·머리·저장 정밀도)
  manifest.csv       --verify가 만드는 전체 목록. 해시를 출력한다
  fetch.log, failures.jsonl
받기 점검: [G3]의 "받기 점검" 그대로다. 메시지를 받을 때 .idx 줄 1개·구간, 머리, 비트맵 없음, 11·e ≤ 1%p, 525점 결측 0, 값 0~100을 보고 어긋나면 그 실행을 저장하지 않는다.
  --verify는 저장본에 남는 항목(구간, 0.6.1, 층 코드, 통계, 구간 길이, 11·e, NaN, 값 범위, 메시지 수)을 다시 보고, 새 manifest의 URL·last_modified·etag가 기존 manifest.csv의 같은 (run, f) 행과 같은지 본다. .idx 줄 개수, 제품·격자 템플릿, 비트맵은 받을 때만 확인한다.
  어긋나면 순간값이나 다른 변수로 바꾸지 않고 종료 코드로 알린다.
전원·이어받기·중단 규칙은 fetch_gfs.py와 같다 (http_get·order_runs를 그대로 쓰고 fetch_gfs.py는 고치지 않는다).
종료 코드: 0 완료, 1 일부 실패(다시 실행하면 이어받음), 2 연속 실패로 중단, 3 전원 끊김, 4 저장본 점검 실패.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures as cf, ctypes, csv, datetime as dt, hashlib, io, json, os, sys, threading, time, zipfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfs_grib import (F_FIRST, F_LAST, FIRST_RUN, LAST_RUN, LATE_RUNS, LAT_N, LAT_S, LON_E, LON_W, TCDC_MAX, TCDC_NOISE_MAX, TCDC_TOL, box_of, check_meta_tcdc, decode,
                      grib_url, parse_idx_tcdc, run_days, tcdc_noise, window_start)
from fetch_gfs import EVAL_FIRST_RUN, FS, MAX_CONSECUTIVE_FAIL, POWER_POLL_SEC, SHAPE, http_get, order_runs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "external", "gfs_vars")
RUNS = os.path.join(OUT, "runs")
BASE_MANIFEST = os.path.join(ROOT, "data", "external", "gfs", "manifest.csv")
COLS = ["run", "f", "url", "start", "end", "sha256", "last_modified", "etag", "E", "D", "nbits"]
N_MESSAGES = 30256
LOCK = threading.Lock()


def fetch_message(run: dt.date, f: int) -> dict:
    """.idx로 위치를 찾아 전운량 평균 메시지 하나를 바이트 범위로 받는다. 길이가 다르면 ValueError."""
    url = grib_url(run, f)
    p = parse_idx_tcdc(http_get(url + ".idx")[0].decode(), run, f)
    body, hdr = http_get(url, (p["start"], p["end"]))
    if len(body) != p["end"] - p["start"] + 1:
        raise ValueError(f"{run} f{f:03d}: 받은 길이 {len(body)} ≠ 요청 {p['end'] - p['start'] + 1}")
    return {"msg": body, "url": url, "start": p["start"], "end": p["end"], "lo": p["lo"], "hi": p["hi"],
            "sha256": hashlib.sha256(body).hexdigest().upper(), "last_modified": hdr.get("Last-Modified", ""), "etag": hdr.get("ETag", "").strip('"')}


def check_message(o: dict, run: dt.date, f: int) -> np.ndarray:
    """해독한 메시지의 받기 점검. 머리, 저장 정밀도, 525점 결측, 값 범위. 통과하면 사각형 값을 돌려주고 어긋나면 ValueError."""
    check_meta_tcdc(o, run, f)
    if tcdc_noise(o["E"], o["D"]) > TCDC_NOISE_MAX:
        raise ValueError(f"{run} f{f:03d}: 차분 잡음 상한 {tcdc_noise(o['E'], o['D']):.3f}%p > {TCDC_NOISE_MAX}%p (E {o['E']}, D {o['D']})")
    box = box_of(o["y"])
    if not np.isfinite(box).all() or box.min() < -TCDC_TOL or box.max() > TCDC_MAX + TCDC_TOL:
        raise ValueError(f"{run} f{f:03d}: 525점 값 범위 밖 ({np.nanmin(box):.6f}~{np.nanmax(box):.6f}) 또는 결측")
    return box


def run_path(run: dt.date) -> str:
    return os.path.join(RUNS, f"{run:%Y%m%d}.npz")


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
        vals[i] = check_message(o, run, f)
        total += len(m["msg"])
        meta.append({k: m[k] for k in ("url", "start", "end", "lo", "hi", "sha256", "last_modified", "etag")}
                    | {k: o[k] for k in ("E", "D", "nbits", "disc", "cat", "num", "surface", "stat", "len")} | {"f": f})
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


def meta_problems(run: dt.date, meta: list) -> list:
    """저장된 메시지 머리 점검 (받을 때와 같은 항목, 접속 없음)."""
    bad = []
    for m in meta:
        f = m["f"]
        want = {"lo": window_start(f), "hi": f, "disc": 0, "cat": 6, "num": 1, "surface": 10, "stat": 0, "len": f - window_start(f)}
        wrong = {k: m.get(k) for k, v in want.items() if m.get(k) != v}
        if wrong:
            bad.append(f"{run} f{f:03d}: 머리 불일치 {wrong}")
        if tcdc_noise(m["E"], m["D"]) > TCDC_NOISE_MAX:
            bad.append(f"{run} f{f:03d}: 차분 잡음 상한 {tcdc_noise(m['E'], m['D']):.3f}%p")
    return bad


def same_file_problems(new_rows: dict, old_rows: dict) -> list:
    """(run, f) → {url, last_modified, etag} 두 표가 같은 파일을 가리키는지. −665분의 근거가 'G1과 같은 파일'이라 전 행을 본다."""
    bad = [f"기존 manifest에 없는 행 {k}" for k in new_rows if k not in old_rows] + [f"새 manifest에 없는 행 {k}" for k in old_rows if k not in new_rows]
    for k in new_rows.keys() & old_rows.keys():
        diff = [c for c in ("url", "last_modified", "etag") if new_rows[k][c] != old_rows[k][c]]
        if diff:
            bad.append(f"{k} 다름: {diff}")
    return sorted(bad)


def read_base_manifest() -> dict:
    with open(BASE_MANIFEST, encoding="utf-8", newline="") as o:
        return {(r["run"], int(r["f"])): r for r in csv.DictReader(o)}


def scan_store() -> dict:
    """저장본 전체 점검 (접속 없음, 파일을 쓰지 않는다). 값은 집계만 돌려준다."""
    order = sorted(order_runs())
    out = {"order": order, "missing": [], "nan": [], "problems": [], "rows": [], "precision": collections.Counter(), "lag": [], "by_year": {}}
    vmin, vmax = float("inf"), float("-inf")
    for run in order:
        if not is_complete(run):
            out["missing"].append(run)
            continue
        with np.load(run_path(run)) as z:
            v, meta = z["values"], json.loads(str(z["meta"]))
        if not np.isfinite(v).all():
            out["nan"].append(run)
        vmin, vmax = min(vmin, float(np.nanmin(v))), max(vmax, float(np.nanmax(v)))
        out["by_year"].setdefault(run.year, []).append(float(np.nanmean(v)))
        out["problems"] += meta_problems(run, meta)
        base = dt.datetime(run.year, run.month, run.day, tzinfo=dt.timezone.utc)
        for m in meta:
            out["rows"].append([run.isoformat(), m["f"], m["url"], m["start"], m["end"], m["sha256"], m["last_modified"], m["etag"], m["E"], m["D"], m["nbits"]])
            out["precision"][(m["E"], m["D"])] += 1
            lag = (dt.datetime.strptime(m["last_modified"], "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=dt.timezone.utc) - base).total_seconds() / 3600
            if lag > 8:
                out["lag"].append((run.isoformat(), m["f"], round(lag, 2)))
    out["vmin"], out["vmax"] = vmin, vmax
    if vmin < -TCDC_TOL or vmax > TCDC_MAX + TCDC_TOL:
        out["problems"].append(f"값 범위 밖 {vmin:.6f}~{vmax:.6f}")
    out["rows"].sort(key=lambda x: (x[0], x[1]))
    if not out["missing"]:
        new = {(r[0], int(r[1])): {"url": r[2], "last_modified": r[6], "etag": r[7]} for r in out["rows"]}
        out["same_file"] = same_file_problems(new, read_base_manifest())
        out["problems"] += out["same_file"]
        if len(out["rows"]) != N_MESSAGES:
            out["problems"].append(f"메시지 수 {len(out['rows']):,} ≠ {N_MESSAGES:,}")
    return out


def verify() -> int:
    """접속 없이 저장본 전체를 읽어 점검하고 manifest.csv를 쓴다. 값은 집계만 출력한다."""
    s = scan_store()
    order, missing, nan_runs = s["order"], s["missing"], s["nan"]
    ev = [r for r in order if r >= EVAL_FIRST_RUN]
    print(f"계획 실행 {len(order)}회 ({FIRST_RUN}~{LAST_RUN}, 늦은 {len(LATE_RUNS)}일 제외): 완료 {len(order) - len(missing)}회, 없음 {len(missing)}회, NaN 있는 실행 {len(nan_runs)}회")
    print(f"평가 구간 실행 {len(ev)}회: 없음 {sum(r >= EVAL_FIRST_RUN for r in missing)}회, NaN 있는 실행 {sum(r >= EVAL_FIRST_RUN for r in nan_runs)}회")
    if len(order) > len(missing):
        print(f"값 범위 {s['vmin']:.3f}~{s['vmax']:.3f} %, 게시까지 8시간 초과 메시지 {len(s['lag'])}개 {s['lag'][:10]}")
        print("저장 정밀도 (E, D): " + ", ".join(f"{k} {v:,}개, 11·e {tcdc_noise(*k):.2f}%p" for k, v in sorted(s["precision"].items())))
        print("연도별 실행 평균(f020~f035 구간 평균의 사각형 평균, %): " + ", ".join(f"{y} {np.mean(x):.1f}({len(x)}회)" for y, x in sorted(s["by_year"].items())))
    if missing:
        print(f"없는 실행 앞 10개: {[str(r) for r in missing[:10]]}")
        print("manifest.csv는 전체가 받아진 뒤에 쓴다")
    else:
        print(f"같은 파일 확인: 기존 manifest와 다른 행 {len(s['same_file'])}개")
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
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.plan:
        days = run_days()
        print(f"실행 {FIRST_RUN}~{LAST_RUN}, 늦은 실행 제외 {sorted(str(d) for d in LATE_RUNS)} → {len(days)}회 × f{F_FIRST:03d}~f{F_LAST:03d} {len(FS)}개 = 메시지 {len(days) * len(FS):,}개, 요청 {len(days) * len(FS) * 2:,}회")
        print(f"줄 TCDC:entire atmosphere:a-b hour ave fcst, 영역 {LAT_S}~{LAT_N}°N, {LON_W}~{LON_E}°E, 저장 {OUT}")
        print(f"주소 {grib_url(days[0], F_FIRST)} (와 .idx)")
        print(f"완료 {sum(is_complete(d) for d in days)}회")
        return 0
    if a.verify:
        return verify()
    return download(a.limit, a.workers)


if __name__ == "__main__":
    sys.exit(main())
