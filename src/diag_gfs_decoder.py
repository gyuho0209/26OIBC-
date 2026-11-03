"""numpy 해독기(src/gfs_grib.py)와 ecCodes 대조 (c, 사용자 지시 2026-11-03). 저장소와 .venv는 건드리지 않는다.

    <임시 가상환경>/python -I -X utf8 src/diag_gfs_decoder.py <표본 폴더(비어 있거나 이전 표본)>

임시 가상환경에만 eccodes·numpy를 설치한다. 표본 메시지는 인자로 받은 폴더에만 저장한다.
표본: 학습 구간·평가 구간의 흩어진 메시지 + 하루 전체(f020~f035) 3일(시간 평균 H(f) 확인).
보고: 메시지별 전 지구 최대 절대 차이, 사각형 최대 차이, 머리값 대조, 위경도 색인, H(f) 일변화, 잘린 메시지 거부.
"""
from __future__ import annotations
import concurrent.futures as cf, datetime as dt, os, sys, time
import numpy as np
import eccodes as ec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfs_grib import (F_FIRST, F_LAST, LAT_N, LAT_S, LON_E, LON_W, ROW0, ROW1, COL0, COL1, box_of, check_meta, decode, window_start)
from fetch_gfs import fetch_message

D = dt.date
TRAIN = [(D(2021, 3, 23), 20), (D(2021, 3, 23), 21), (D(2021, 5, 19), 26), (D(2021, 6, 15), 30), (D(2021, 12, 21), 27), (D(2022, 3, 30), 29),
         (D(2022, 6, 21), 28), (D(2022, 12, 1), 35), (D(2023, 5, 2), 25), (D(2023, 9, 22), 31), (D(2024, 3, 20), 24), (D(2024, 7, 3), 32),
         (D(2024, 12, 21), 33), (D(2025, 4, 14), 34), (D(2025, 5, 30), 26)]
EVAL = [(D(2025, 5, 31), 20), (D(2025, 6, 21), 26), (D(2025, 8, 15), 27), (D(2025, 9, 22), 28), (D(2025, 10, 31), 29), (D(2025, 12, 21), 30),
        (D(2026, 1, 24), 31), (D(2026, 2, 14), 32), (D(2026, 3, 20), 33), (D(2026, 4, 15), 34), (D(2026, 5, 30), 35)]
DAYS = [D(2023, 4, 15), D(2025, 6, 20), D(2025, 12, 21)]      # 하루 전체. 앞 하루는 학습 구간, 뒤 이틀은 평가 구간
EVAL_START = D(2025, 5, 31)


def path_of(folder: str, run: dt.date, f: int) -> str:
    return os.path.join(folder, f"{run:%Y%m%d}_f{f:03d}.grib2")


def get(job: tuple) -> None:
    folder, run, f = job
    p = path_of(folder, run, f)
    if not os.path.exists(p):
        m = fetch_message(run, f)
        with open(p + ".tmp", "wb") as o:
            o.write(m["msg"])
        os.replace(p + ".tmp", p)


def eccodes_read(msg: bytes) -> dict:
    h = ec.codes_new_from_message(msg)
    try:
        ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
        out = {"y": ec.codes_get_values(h).reshape(nj, ni), "lat": ec.codes_get_array(h, "latitudes").reshape(nj, ni), "lon": ec.codes_get_array(h, "longitudes").reshape(nj, ni)}
        for k in ("shortName", "typeOfLevel", "stepRange", "dataDate", "dataTime", "packingType", "stepType"):
            out[k] = ec.codes_get(h, k)
        for k in ("bitsPerValue", "orderOfSpatialDifferencing", "decimalScaleFactor", "binaryScaleFactor"):
            out[k] = ec.codes_get(h, k)
        return out
    finally:
        ec.codes_release(h)


def main() -> None:
    folder = sys.argv[1]
    os.makedirs(folder, exist_ok=True)
    jobs = [(folder, r, f) for r, f in TRAIN + EVAL] + [(folder, r, f) for r in DAYS for f in range(F_FIRST, F_LAST + 1)]
    jobs = sorted(set(jobs), key=lambda x: (x[1], x[2]))
    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(get, jobs))
    size = sum(os.path.getsize(path_of(folder, r, f)) for _, r, f in jobs)
    n_train = sum(j[1] < EVAL_START for j in jobs)
    print(f"표본 {len(jobs)}개 (학습 {n_train}, 평가 {len(jobs) - n_train}), {size / 1e6:.1f} MB, 받기 {time.time() - t0:.0f}초", flush=True)
    print(f"ecCodes {ec.codes_get_api_version()}, numpy {np.__version__}\n")

    rows, np_time = [], []
    for _, run, f in jobs:
        msg = open(path_of(folder, run, f), "rb").read()
        t1 = time.time()
        o = decode(msg)
        np_time.append(time.time() - t1)
        check_meta(o, run, f)
        e = eccodes_read(msg)
        d = np.abs(o["y"] - e["y"])
        b = np.abs(box_of(o["y"]) - box_of(e["y"]))
        problems = []
        if e["shortName"] != "sdswrf" or e["typeOfLevel"] != "surface" or e["stepType"] != "avg":    # sdswrf = ecCodes의 지표 DSWRF
            problems.append(f"변수 {e['shortName']},{e['typeOfLevel']},{e['stepType']}")
        if e["stepRange"] != f"{window_start(f)}-{f}" or e["dataDate"] != int(f"{run:%Y%m%d}") or e["dataTime"] != 0:
            problems.append(f"시간 {e['stepRange']},{e['dataDate']},{e['dataTime']}")
        if e["packingType"] != "grid_complex_spatial_differencing":
            problems.append(f"압축 {e['packingType']}")
        if not (e["lat"][ROW0, 0] == LAT_N and e["lat"][ROW1, 0] == LAT_S and e["lon"][0, COL0] == LON_W and e["lon"][0, COL1] == LON_E):
            problems.append("위경도 색인")
        rows.append({"run": run, "f": f, "n": d.size, "gmax": float(d.max()), "bmax": float(b.max()), "bmean": float((box_of(o["y"]) - box_of(e["y"])).mean()),
                     "unit": 2.0 ** e["binaryScaleFactor"] / 10.0 ** e["decimalScaleFactor"], "bits": e["bitsPerValue"], "order": e["orderOfSpatialDifferencing"],
                     "D": e["decimalScaleFactor"], "E": e["binaryScaleFactor"], "vmax": float(e["y"].max()), "vmin": float(e["y"].min()), "prob": problems})

    print("표본 구분별 대조 (전 지구 1,038,240점 전체)")
    for name, sel in (("학습 구간", [x for x in rows if x["run"] < EVAL_START]), ("평가 구간", [x for x in rows if x["run"] >= EVAL_START]), ("전체", rows)):
        print(f"  {name}: {len(sel)}개, 전 지구 최대 절대 차이 {max(x['gmax'] for x in sel):.3e} W/m², 사각형 최대 절대 차이 {max(x['bmax'] for x in sel):.3e} W/m², "
              f"사각형 평균 차이 최대 {max(abs(x['bmean']) for x in sel):.3e} W/m²")
    worst = max(rows, key=lambda x: x["gmax"])
    print(f"  차이가 가장 큰 메시지: {worst['run']} f{worst['f']:03d}, {worst['gmax']:.3e} W/m² (압축 단위 {worst['unit']:.3e})")
    print(f"  차이가 압축 단위의 1%를 넘는 메시지: {sum(x['gmax'] > 0.01 * x['unit'] for x in rows)}개")
    print(f"  머리값 문제가 있는 메시지: {[(str(x['run']), x['f'], x['prob']) for x in rows if x['prob']]}")
    print(f"  비트 폭 분포 {sorted({x['bits'] for x in rows})}, 차분 차수 {sorted({x['order'] for x in rows})}, D {sorted({x['D'] for x in rows})}, E {sorted({x['E'] for x in rows})}")
    print(f"  값 범위 전체: 최소 {min(x['vmin'] for x in rows):.3f}, 최대 {max(x['vmax'] for x in rows):.3f} W/m²")
    print(f"  numpy 해독 시간: 메시지당 평균 {np.mean(np_time):.3f}초, 최대 {np.max(np_time):.3f}초\n")

    print("시간 평균 H(f) 일변화 (사각형 평균 W/m²)")
    for run in DAYS:
        A = {f: decode(open(path_of(folder, run, f), "rb").read())["y"] for f in range(F_FIRST, F_LAST + 1)}
        A_e = {f: eccodes_read(open(path_of(folder, run, f), "rb").read())["y"] for f in range(F_FIRST, F_LAST + 1)}
        H, Herr, neg, neg_min = {}, 0.0, 0, 0.0
        for f in range(F_FIRST + 1, F_LAST + 1):
            n = f - window_start(f)
            x = A[f] if n == 1 else n * A[f] - (n - 1) * A[f - 1]
            xe = A_e[f] if n == 1 else n * A_e[f] - (n - 1) * A_e[f - 1]
            Herr = max(Herr, float(np.abs(box_of(x) - box_of(xe)).max()))
            neg += int((box_of(x) < 0).sum())
            neg_min = min(neg_min, float(box_of(x).min()))
            H[f - 15] = float(np.clip(box_of(x), 0, None).mean())
        peak = max(H, key=H.get)
        print(f"  실행 {run}: " + " ".join(f"ts{h}:{v:.0f}" for h, v in H.items()))
        print(f"    최댓값 ts {peak}, 0 미만 격자값 {neg}개(최소 {neg_min:.3f}), numpy와 ecCodes의 H 최대 차이 {Herr:.3e} W/m²")

    msg = open(path_of(folder, *jobs[0][1:]), "rb").read()
    results = []
    for name, bad in (("끝 10바이트 잘림", msg[:-10]), ("앞 100바이트 잘림", msg[100:]), ("자료 절반 잘림 + 끝 표시", msg[:len(msg) // 2] + b"7777")):
        try:
            decode(bad)
            results.append(f"{name}: 거부 안 됨")
        except Exception as ex_:
            results.append(f"{name}: 거부({type(ex_).__name__})")
    print("\n손상 메시지 시험: " + ", ".join(results))


if __name__ == "__main__":
    main()
