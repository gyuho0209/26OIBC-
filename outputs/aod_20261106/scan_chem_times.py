"""[AOD 조사] GEFS chem a2d f024·f030·f036의 grib·.idx 게시 시각 전수 조회 (HEAD만, 본문 안 받음). 조사 문서: docs/SURVEY_aod_20261106.md

    python outputs/aod_20261106/scan_chem_times.py             # 전체 (끊기면 같은 명령으로 이어받음)
    python outputs/aod_20261106/scan_chem_times.py --summary   # 접속 없이 저장 결과 요약

기준은 [G4]와 같다: grib 또는 .idx의 Last-Modified가 실행 날짜 00 UTC + 8시간(대상일 전날 17:00 KST)을 넘으면 늦은 실행.
실행 범위: 2021-03-23 ~ 2026-05-30 (GFS와 같은 1,895일), f024·f030·f036, grib·.idx = 11,370 HEAD.
저장: outputs/aod_20261106/chem_times.csv (run,f,file,status,last_modified,minutes). minutes = Last-Modified − (실행 날짜 08:00 UTC), 음수면 17:00 KST보다 이르다.
전원이 배터리로 바뀌면 멈춘다. 종료 코드 0 완료, 1 일부 실패, 3 전원 끊김.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures as cf, csv, datetime as dt, http.client, os, random, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
HOST = "noaa-gefs-pds.s3.amazonaws.com"
FIRST, LAST = dt.date(2021, 3, 23), dt.date(2026, 5, 30)
FS = (24, 30, 36)
OUT = os.path.join(ROOT, "outputs", "aod_20261106", "chem_times.csv")
FMT = "%a, %d %b %Y %H:%M:%S %Z"
TLS = threading.local()
LOCK = threading.Lock()


def path(run: dt.date, f: int, idx: bool) -> str:
    return f"/gefs.{run:%Y%m%d}/00/chem/pgrb2ap25/gefs.chem.t00z.a2d_0p25.f{f:03d}.grib2" + (".idx" if idx else "")


def head(p: str) -> tuple[int | str, str]:
    for i in range(6):
        c = getattr(TLS, "c", None)
        if c is None:
            c = TLS.c = http.client.HTTPSConnection(HOST, timeout=60)
        try:
            c.request("HEAD", p, headers={"User-Agent": "oibc-survey/1.0"})
            r = c.getresponse()
            r.read()
            if r.status in (200, 404):
                return r.status, r.getheader("Last-Modified") or ""
        except Exception:
            c.close()
            TLS.c = None
        time.sleep(min(30.0, 2.0 ** i) * (0.5 + random.random()))
    return "ERR", ""


def minutes(lm: str, run: dt.date) -> float:
    t = dt.datetime.strptime(lm, FMT).replace(tzinfo=dt.timezone.utc)
    return (t - dt.datetime(run.year, run.month, run.day, 8, tzinfo=dt.timezone.utc)).total_seconds() / 60


def jobs() -> list[tuple[dt.date, int, bool]]:
    n = (LAST - FIRST).days + 1
    return [(FIRST + dt.timedelta(days=i), f, ix) for i in range(n) for f in FS for ix in (False, True)]


def load() -> dict:
    d = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["status"] in ("200", "404"):
                    d[(r["run"], int(r["f"]), r["file"])] = r
    return d


def summary() -> int:
    d = load()
    total = len(jobs())
    print(f"저장 {len(d):,} / {total:,}")
    bad = collections.defaultdict(list)
    ok_max, n404 = float("-inf"), []
    byrun = collections.defaultdict(list)
    for (run, f, kind), r in d.items():
        if r["status"] == "404":
            n404.append((run, f, kind))
            continue
        byrun[run].append((float(r["minutes"]), f, kind))
    late = {}
    for run, v in byrun.items():
        if max(m for m, _, _ in v) > 0:
            late[run] = max(v)
    missing = sorted({r for r, _, _ in n404})
    print(f"404인 파일 {len(n404)}개 (실행 {len(missing)}일): {missing[:20]}")
    print(f"늦은 실행(grib 또는 .idx가 +0분 초과) {len(late)}일")
    for run in sorted(late):
        m, f, kind = late[run]
        print(f"  {run}: 최댓값 {m:+.0f}분 (f{f:03d} {kind})")
    nl = [max(m for m, _, _ in v) for run, v in byrun.items() if run not in late and run not in missing]
    if nl:
        print(f"늦은 실행·없는 실행을 뺀 {len(nl)}일의 최댓값 {max(nl):.1f}분, 중앙 {sorted(nl)[len(nl) // 2]:.1f}분, 최솟값 {min(nl):.1f}분")
    ev = [r for r in late if r >= "2025-05-31"]
    print(f"평가 구간 실행(2025-05-31~) 늦은 {len(ev)}일: {sorted(ev)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.summary:
        return summary()
    from cv3_blend_seedsets import on_ac_power
    from train_final import power_gate
    if power_gate(on_ac_power()) == "멈춤":
        print("[중단] 배터리로 동작 중이다. 전원을 연결한 뒤 다시 실행한다")
        return 3
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = load()
    todo = [(r, f, ix) for r, f, ix in jobs() if (r.isoformat(), f, "idx" if ix else "grib") not in done]
    print(f"전체 {len(jobs()):,}, 완료 {len(done):,}, 남은 {len(todo):,}", flush=True)
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(fh, lineterminator="\n")
    if new:
        w.writerow(["run", "f", "file", "status", "last_modified", "minutes"])

    def one(j):
        r, f, ix = j
        s, lm = head(path(r, f, ix))
        return r, f, ix, s, lm

    stop, failed, n, t0, last = False, 0, 0, time.time(), time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        it = iter(todo)
        pending = set()
        while True:
            while len(pending) < a.workers * 4 and not stop:
                try:
                    pending.add(ex.submit(one, next(it)))
                except StopIteration:
                    break
            if not pending:
                break
            finished, pending = cf.wait(pending, timeout=5, return_when=cf.FIRST_COMPLETED)
            for fu in finished:
                r, f, ix, s, lm = fu.result()
                if s == "ERR":
                    failed += 1
                    continue
                w.writerow([r.isoformat(), f, "idx" if ix else "grib", s, lm, f"{minutes(lm, r):.2f}" if lm else ""])
                n += 1
            fh.flush()
            if time.time() - last >= 15:
                last = time.time()
                if power_gate(on_ac_power()) == "멈춤":
                    print("[중단] 전원이 끊겼다. 같은 명령으로 이어받는다", flush=True)
                    stop = True
                if time.time() - t0 >= 60 and n:
                    pass
            if stop and not pending:
                break
    fh.close()
    print(f"끝: 이번에 {n:,}건, 실패 {failed}건, {(time.time() - t0) / 60:.1f}분", flush=True)
    return 3 if stop else (1 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())
