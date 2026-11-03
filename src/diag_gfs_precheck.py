"""GFS 다운로드 전 점검 (a·b, 사용자 지시 2026-11-03). 본문은 받지 않고 AWS 목록과 .idx만 읽는다. 저장소 파일은 쓰지 않는다.

    python src/diag_gfs_precheck.py <결과 JSON 경로>

(a) 실행 2021-03-23~2026-05-30의 파일 유무와 게시 시각(Last-Modified). 평가 구간 실행에 빠진 파일이 없는지.
    Last-Modified는 나중에 다시 올린 값일 수 있어 공개 시각의 근거로 쓰지 않고 참고로만 본다.
(b) 평가 구간 365회 실행의 f020~f035 전부와 학습 구간 표본의 f019~f036 .idx로 DSWRF 평균 구간을 확인한다.
    ts 5·21이 필요한지(곧 f019·f036이 필요한지)는 학습 구간 실적과 제출 예측의 시간대별 합계로 본다 (집계만 출력).
"""
from __future__ import annotations
import concurrent.futures as cf, datetime as dt, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from collections import Counter
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validators import expected_ts
from gfs_grib import AWS, FIRST_RUN, LAST_RUN, LATE_RUNS, F_FIRST, F_LAST, grib_url, window_start, parse_idx


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


OP = urllib.request.build_opener(NoRedirect)
UA = {"User-Agent": "Mozilla/5.0 (research; OIBC GFS precheck)"}
NREQ, NBYTES = Counter(), Counter()
LIMIT_HOURS = 8.0      # 전날 17:00 KST = 00 UTC + 8시간


def get(url: str, kind: str, tries: int = 4) -> str | None:
    """성공하면 본문, 없으면(404) None. 그 밖의 실패는 다시 시도한 뒤 예외."""
    for i in range(tries):
        try:
            with OP.open(urllib.request.Request(url, headers=UA), timeout=60) as r:
                b = r.read()
            NREQ[kind] += 1
            NBYTES[kind] += len(b)
            return b.decode()
        except urllib.error.HTTPError as e:
            NREQ[kind] += 1
            if e.code == 404:
                return None
            if i == tries - 1:
                raise
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(1.5 * (i + 1))


def list_run(run: dt.date) -> dict:
    """실행 하나의 f015~f039 grib·idx 게시 시각 (00 UTC 기준 시간)."""
    q = urllib.parse.quote(f"gfs.{run:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p25.f0")
    b = get(f"{AWS}/?list-type=2&max-keys=1000&prefix={q}", "목록")
    if b is None or "<IsTruncated>true" in b:
        raise RuntimeError(f"{run}: 목록 실패 또는 잘림")
    base = dt.datetime(run.year, run.month, run.day, tzinfo=dt.timezone.utc)
    g, i = {}, {}
    for key, lm in re.findall(r"<Key>([^<]+)</Key><LastModified>([^<]+)</LastModified>", b):
        m = re.search(r"\.f(\d{3})(\.idx)?$", key)
        if m and 15 <= int(m.group(1)) <= 39:
            lag = (dt.datetime.fromisoformat(lm.replace("Z", "+00:00")) - base).total_seconds() / 3600
            (i if m.group(2) else g)[int(m.group(1))] = lag
    return {"run": run.isoformat(), "grib": g, "idx": i}


def check_idx(job: tuple) -> dict:
    run, f = job
    t = get(grib_url(run, f) + ".idx", "idx")
    if t is None:
        return {"run": run.isoformat(), "f": f, "err": "idx 없음"}
    n_all = len(re.findall(r":DSWRF:", t))
    try:
        p = parse_idx(t, run, f)
    except ValueError as e:
        return {"run": run.isoformat(), "f": f, "err": str(e), "n_all": n_all}
    return {"run": run.isoformat(), "f": f, "n_all": n_all, "lo": p["lo"], "hi": p["hi"], "size": p["end"] - p["start"] + 1, "idx_bytes": len(t)}


def main() -> None:
    out_path = sys.argv[1]
    t0 = time.time()
    days = [FIRST_RUN + dt.timedelta(days=i) for i in range((LAST_RUN - FIRST_RUN).days + 1)]
    tgt = pd.Series(expected_ts()).pipe(P.target_date)
    ev_runs = sorted({d - dt.timedelta(days=1) for d in tgt})
    print(f"평가 구간 대상일 {min(tgt)}~{max(tgt)} {tgt.nunique()}일 → 실행 {ev_runs[0]}~{ev_runs[-1]} {len(ev_runs)}회", flush=True)
    print(f"늦은 실행과 평가 구간 실행의 겹침: {sorted(set(ev_runs) & LATE_RUNS)}", flush=True)

    # ---- (a) 목록
    with cf.ThreadPoolExecutor(16) as ex:
        L = list(ex.map(list_run, days))
    want = range(F_FIRST, F_LAST + 1)
    miss = [r["run"] for r in L if any(f not in r["grib"] or f not in r["idx"] for f in want)]
    print(f"\n(a) 목록 조회 {len(L)}회 실행 ({time.time() - t0:.0f}초). f{F_FIRST:03d}~f{F_LAST:03d}에 grib·idx가 빠진 실행: {miss}", flush=True)
    ev_set = {d.isoformat() for d in ev_runs}
    lag = {r["run"]: max([r["grib"].get(f, -1) for f in want] + [r["idx"].get(f, -1) for f in want]) for r in L}
    late_all = sorted((k, round(v, 2)) for k, v in lag.items() if v > LIMIT_HOURS)
    print(f"게시까지 {LIMIT_HOURS:.0f}시간 초과 실행(f{F_FIRST:03d}~f{F_LAST:03d} 기준): {late_all}")
    print(f"고정한 늦은 실행 {sorted(d.isoformat() for d in LATE_RUNS)}와 같은가: {sorted(k for k, _ in late_all) == sorted(d.isoformat() for d in LATE_RUNS)}")
    ev_lag = np.array([v for k, v in lag.items() if k in ev_set])
    print(f"평가 구간 실행: {len(ev_lag)}회, 게시 지연 최대 {ev_lag.max():.2f}시간, 중앙값 {np.median(ev_lag):.2f}시간, "
          f"빠진 실행 {sorted(set(miss) & ev_set)}, 8시간 초과 {int((ev_lag > LIMIT_HOURS).sum())}회")
    tr_lag = np.array([v for k, v in lag.items() if k not in ev_set])
    print(f"학습 구간 실행: {len(tr_lag)}회, 게시 지연 중앙값 {np.median(tr_lag):.2f}시간, 99번째 백분위 {np.percentile(tr_lag, 99):.2f}시간, 최대 {tr_lag.max():.2f}시간", flush=True)

    # ---- (b) .idx
    sample = {FIRST_RUN, dt.date(2021, 3, 24), dt.date(2021, 5, 18), dt.date(2021, 5, 19), dt.date(2021, 6, 15), dt.date(2022, 3, 29), dt.date(2022, 3, 30),
              dt.date(2022, 11, 29), dt.date(2022, 12, 1), dt.date(2023, 5, 2), dt.date(2024, 7, 2), dt.date(2024, 7, 3), dt.date(2025, 4, 14)}
    sample |= {FIRST_RUN + dt.timedelta(days=i) for i in range(0, (ev_runs[0] - FIRST_RUN).days, 45)}
    sample = sorted(sample - LATE_RUNS - set(ev_runs))
    jobs = [(d, f) for d in ev_runs for f in want] + [(d, f) for d in sample for f in range(19, 37)]
    print(f"\n(b) .idx {len(jobs)}개: 평가 구간 {len(ev_runs)}회 × f{F_FIRST:03d}~f{F_LAST:03d}, 학습 구간 표본 {len(sample)}회 × f019~f036", flush=True)
    with cf.ThreadPoolExecutor(16) as ex:
        R = list(ex.map(check_idx, jobs))
    err = [x for x in R if x.get("err")]
    print(f"  오류 {len(err)}개" + (f": {err[:10]}" if err else ""), flush=True)
    ok = [x for x in R if not x.get("err")]
    print("  f별 평균 구간:", {f: sorted({(x['lo'], x['hi']) for x in ok if x['f'] == f}) for f in range(19, 37)})
    print(f"  .idx 안의 DSWRF 줄 수 분포: {dict(Counter(x['n_all'] for x in R if 'n_all' in x))}")
    sz = np.array([x["size"] for x in ok])
    ev_ok = [x for x in ok if x["run"] in ev_set]
    print(f"  평가 구간 통과 {len(ev_ok)} / {len(ev_runs) * len(want)}, 메시지 평균 {sz.mean() / 1e6:.3f} MB, 최대 {sz.max() / 1e6:.3f} MB, .idx 평균 {np.mean([x['idx_bytes'] for x in ok]) / 1e3:.1f} kB")

    print("\n  시간 평균에 필요한 파일 (H(f) = n·A(f) − (n−1)·A(f−1)):")
    for h in (5, 6, 7, 9, 10, 15, 16, 20, 21):
        f = 15 + h
        b, n = window_start(f), f - window_start(f)
        print(f"    ts {h:>2}: 끝 f{f:03d}, 구간 {b}-{f}, n={n}, 필요 {'f%03d' % f if n == 1 else 'f%03d, f%03d' % (f - 1, f)}")

    # ---- ts 5·21이 필요한가 (집계만)
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["ts", "energy"])
    h = gen.ts.dt.hour
    tot = gen.energy.clip(lower=0).sum()
    print(f"\n  학습 구간 실적 {len(gen):,}행의 시간대별 비중:")
    for x in (4, 5, 6, 7, 19, 20, 21, 22):
        m = h == x
        e = gen.energy[m].clip(lower=0)
        print(f"    ts {x:>2}: 발전량 비중 {e.sum() / tot * 100:.5f}%, 0 초과 행 비율 {(e > 0).mean() * 100:.3f}%")
    f = pd.read_csv(os.path.join(P.ROOT, "outputs", "submissions", "e4cs5_mirror_dg", "forecast.csv"), dtype={"ts": str})
    hh = f.ts.str.slice(11, 13).astype(int)
    print("  평가 구간 예측(e4cs5_mirror_dg) 시간대별 비중:",
          {int(x): round(float(f.forecast_kwh[hh == x].sum() / f.forecast_kwh.sum() * 100), 5) for x in (5, 6, 7, 19, 20, 21)})

    # ---- 학습 구간에서 NaN이 되는 행 (집계만)
    d = pd.Series(pd.to_datetime(P.target_date(gen.ts)))
    run = d - pd.Timedelta(days=1)
    before = (run < pd.Timestamp(FIRST_RUN)).sum()
    late = run.isin([pd.Timestamp(x) for x in LATE_RUNS]).sum()
    print(f"\n  학습 실적 행 중 GFS NaN: 실행 {FIRST_RUN} 이전 {before:,}행, 늦은 {len(LATE_RUNS)}일 {late:,}행, 합계 {(before + late) / len(gen) * 100:.3f}%")

    print(f"\n요청: {dict(NREQ)}, 받은 양: { {k: f'{v / 1e6:.1f} MB' for k, v in NBYTES.items()} }, 소요 {time.time() - t0:.0f}초")
    json.dump({"lag": lag, "miss": miss, "idx": R}, open(out_path, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
