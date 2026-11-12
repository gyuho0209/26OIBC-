"""[P22] CAMS 전 지구 예보(ADS) 받기·점검. 규칙: CLAUDE.md [P22], 설계 docs/PLAN_p22_20261111.md 4장.

사용:
    python -I src/fetch_cams.py --test          # 연결 시험 1회: 실행 2023-01-15 12 UTC, ssrd 1개, 예보 시간 32·33, 사각형
    python -I src/fetch_cams.py --test-decode   # 해독 확인 1회: 같은 실행, 변수 3개, 예보 시간 27~51(대상일 0~24시 KST, 밤·낮 모두)
    python -I src/fetch_cams.py --all           # 남은 달을 6달까지 묶어 순차 요청·내려받기 → 달별 파일로 나눠 manifest 작성. 이미 받은 달은 건너뜀, 작업 ID는 jobs.json에 남겨 이어 받음
                                                # (→ 2026-11-12 사용자 결정: 처음 35달은 달마다 1건으로 받았고, 그 뒤는 대기열 지연 때문에 묶음 요청. 자료 내용은 같다)
    python -I src/fetch_cams.py --verify        # 받기 점검 (접속 없음)

키: cdsapi가 ~/.cdsapirc를 스스로 읽는다. 이 스크립트는 키 파일을 열지 않고, 키를 출력·기록하지 않는다.
받은 파일은 data/external/cams/ 아래에만 두고 커밋하지 않는다. 보고는 집계값만 한다(원본 값 행을 출력하지 않음).
런타임 외부 호출 없음: 피처 코드는 받아 둔 파일만 읽는다(이 스크립트만 접속한다).
"""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import cams_grib as CG

OUT = os.path.join(P.ROOT, "data", "external", "cams")
RAW = os.path.join(OUT, "raw")
TEST = os.path.join(OUT, "test")
MANIFEST = os.path.join(OUT, "manifest.csv")
JOBS = os.path.join(OUT, "jobs.json")
REPORT = os.path.join(P.ROOT, "outputs", "p22_fetch_test.json")
TEST_RUN = dt.date(2023, 1, 15)
MAX_OUTSTANDING = 1                  # ADS 응답 "Maximum number queued requests for this dataset has been reached. Please configure your scripts to request data sequentially" (2026-11-11 17:04)
POLL_S = 15
HOLD_S = 120
QUEUE_MSG = "Maximum number queued requests"
MAN_COLS = ["month", "first_run", "last_run", "request_sha256", "request_id", "created_utc", "started_utc", "finished_utc", "downloaded_utc", "bytes", "sha256", "chunk"]
# (→ 2026-11-12 사용자 결정) 묶음 요청: ADS 대기열이 요청마다 46분~4시간 넘게 걸려 65건을 마감(11/12 18:00) 안에 받을 수 없어서, 남은 달을 이어진 달끼리
# CHUNK_MONTHS개까지(비용 ≤ COST_LIMIT) 1건으로 요청한다. 변수·실행·예보 시간·영역·형식은 달 요청과 같고, 받은 파일을 메시지마다 실행 날짜의 달로 나눠
# 원래 순서대로 이어 붙인 달별 파일(raw/YYYYMM.grib)과 manifest 행을 만든다(chunk 열 = 묶음 키, request_id·시각은 묶음 요청 값). 묶음 원본은 raw/chunks/에 두고 chunks.csv에 해시를 적는다.
CHUNK_MONTHS = 6
COST_LIMIT = 10000                   # ADS 비용 API 한도 (PLAN 4장: 비용 = 실행 일수 × 예보 시간 16 × 변수 3, 한 달 31일 1,488)
CHUNKS = os.path.join(OUT, "chunks.csv")
RAW_CHUNK = os.path.join(RAW, "chunks")
CHUNK_COLS = ["chunk", "first_run", "last_run", "months", "request_sha256", "request_id", "created_utc", "started_utc", "finished_utc", "downloaded_utc", "bytes", "sha256", "n_msg"]


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def req_sha(req: dict) -> str:
    return hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def client():
    """cdsapi 0.7.7 → ecmwf-datastores LegacyClient. 키는 cdsapi가 ~/.cdsapirc에서 읽는다. 기다리지 않는 제출을 쓴다."""
    import cdsapi
    c = cdsapi.Client(quiet=True, debug=False, progress=False, wait_until_complete=False, delete=False)
    return c.client


def iso(x) -> str:
    if x is None:
        return ""
    t = pd.Timestamp(x)
    return (t.tz_convert("UTC") if t.tzinfo else t).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_one(cl, req: dict, target: str) -> dict:
    """요청 1건 제출 → 완료까지 기다림 → 내려받기. 시각·크기·해시를 돌려준다. 실패하면 ProcessingFailedError 메시지를 그대로 올린다."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target):
        raise SystemExit(f"이미 있는 파일 (덮어쓰지 않음): {target}")
    t0 = time.time()
    r = cl.submit(CG.DATASET, req)
    rid = r.request_id
    print(f"  제출 {rid} ({time.strftime('%H:%M:%S')})", flush=True)
    last = None
    while True:
        st = r.status
        if st != last:
            print(f"  상태 {st} ({time.strftime('%H:%M:%S')}, {time.time() - t0:.0f}초)", flush=True)
            last = st
        if r.results_ready:
            break
        time.sleep(15)
    tmp = target + ".part"
    r.download(tmp)
    os.replace(tmp, target)
    return {"request_id": rid, "created_utc": iso(r.created_at), "started_utc": iso(r.started_at), "finished_utc": iso(r.finished_at),
            "wait_s": round(time.time() - t0, 1), "bytes": os.path.getsize(target), "sha256": sha_file(target), "request_sha256": req_sha(req)}


def decode_file(path: str) -> list[dict]:
    with open(path, "rb") as f:
        return [CG.decode(m) for m in CG.messages(f.read())]


def header_summary(ms: list[dict]) -> dict:
    g = {(m["ni"], m["nj"], m["la1"], m["lo1"], m["la2"], m["lo2"], m["di"], m["dj"]) for m in ms}
    m0 = ms[0]
    lat, lon = CG.grid_axes(m0)
    box = CG.box_mask(lat, lon)
    return {"n_msg": len(ms), "edition": sorted({m["edition"] for m in ms}), "pid": sorted({m["pid"] for m in ms}),
            "run": sorted({m["run"].isoformat() for m in ms}), "steps": sorted({m["step"] for m in ms}), "tri": sorted({m["tri"] for m in ms}),
            "grids": len(g), "ni_nj": [m0["ni"], m0["nj"]], "lat": [m0["la1"], m0["la2"]], "lon": [m0["lo1"], m0["lo2"]], "di_dj": [m0["di"], m0["dj"]],
            "box_points": int(box.sum()), "box_shape": [int(box.any(axis=1).sum()), int(box.any(axis=0).sum())],
            "nbits": sorted({m["nbits"] for m in ms}), "unit_val": sorted({float(f"{m['unit_val']:.6g}") for m in ms}),
            "finite": bool(all(np.isfinite(m["values"]).all() for m in ms))}


def save_report(key: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    rep = {}
    if os.path.exists(REPORT):
        with open(REPORT, encoding="utf-8") as f:
            rep = json.load(f)
    rep[key] = obj
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


# ---------------------------------------------------------------- 연결 시험
def test_conn() -> None:
    req = CG.request_for(TEST_RUN, TEST_RUN, ["surface_solar_radiation_downwards"], [32, 33])
    target = os.path.join(TEST, f"conn_ssrd_{TEST_RUN:%Y%m%d}.grib")
    print(f"[연결 시험] 요청 1건: {json.dumps(req, ensure_ascii=False)}")
    info = run_one(client(), req, target)
    ms = decode_file(target)
    hs = header_summary(ms)
    want = {"n_msg": 2, "pid": [169], "run": [f"{TEST_RUN:%Y-%m-%d}T12:00:00"], "steps": [32, 33], "grids": 1}
    bad = {k: (hs[k], v) for k, v in want.items() if hs[k] != v}
    out = {"request": req, **info, "header": hs, "header_mismatch": bad}
    save_report("conn", out)
    print(json.dumps({k: v for k, v in out.items() if k != "request"}, ensure_ascii=False, indent=1, default=str))
    print("[연결 시험] 성공" if not bad else f"[연결 시험] 머리 정보 불일치: {bad}")


# ---------------------------------------------------------------- 해독 확인 (사용자 조건 1)
def test_decode() -> None:
    steps = list(range(27, 52))                              # 대상일 ts 0~24시 KST (L = 27 + h)
    req = CG.request_for(TEST_RUN, TEST_RUN, list(CG.VARS), steps)
    target = os.path.join(TEST, f"decode_3var_{TEST_RUN:%Y%m%d}.grib")
    print(f"[해독 확인] 요청 1건: {json.dumps(req, ensure_ascii=False)}")
    info = run_one(client(), req, target)
    ms = decode_file(target)
    hs = header_summary(ms)
    chk = {}
    # (a) 머리 정보 = 요청
    keys = sorted((m["pid"], m["step"]) for m in ms)
    chk["a_header"] = {"msgs_75": len(ms) == 75, "each_once": keys == sorted((p, s) for p in CG.VARS.values() for s in steps),
                       "run": hs["run"] == [f"{TEST_RUN:%Y-%m-%d}T12:00:00"], "one_grid": hs["grids"] == 1,
                       "inside_area": (CG.LAT_S - 0.4 < min(hs["lat"]) and max(hs["lat"]) <= CG.LAT_N + 0.4 and CG.LON_W - 0.4 < min(hs["lon"]) and max(hs["lon"]) <= CG.LON_E + 0.4),
                       "edition1": hs["edition"] == [1]}
    lat, lon = CG.grid_axes(ms[0])
    box = CG.box_mask(lat, lon)
    V = {(m["pid"], m["step"]): m["values"] for m in ms}
    acc = {p: np.stack([V[(p, s)] for s in steps]) for p in (169, 228129)}          # (25, nj, ni) J/m²
    tcc = np.stack([V[(164, s)] for s in steps])
    # 끝 시각 KST (대상일 2023-01-17 0시 = 실행 + 27시간)
    ends = pd.DatetimeIndex([pd.Timestamp(f"{TEST_RUN:%Y-%m-%d} 12:00") + pd.Timedelta(hours=s + 9) for s in steps])
    G = P.ghi_clear_hourly(ends, 36.0, 127.5).astype("float64")                         # 고정 중심 수식 청천 (참고용)
    raw = {p: np.diff(acc[p], axis=0) / 3600.0 for p in acc}                            # (24, nj, ni) W/m², 끝 = steps[1:]
    G1 = G[1:]
    night = G1 == 0.0
    day = G1 > 200.0
    unit_w = {p: max(m["unit_val"] for m in ms if m["pid"] == p) / 3600.0 for p in (169, 228129)}
    # (b) 누적 비감소·밤 증분
    chk["b_accum"] = {nm: {"min_hourly_diff_wm2": float(raw[p].min()), "n_neg_below_-0.5": int((raw[p] < -0.5).sum()), "n_total": int(raw[p].size),
                              "night_hours": int(night.sum()), "night_box_mean_max_wm2": float(np.abs(raw[p][night][:, box]).mean(axis=1).max()) if night.any() else None,
                              "night_point_abs_max_wm2": float(np.abs(raw[p][night]).max()) if night.any() else None, "store_unit_wm2": unit_w[p]}
                      for p, nm in ((169, "ssrd"), (228129, "ssrdc"))}
    # (c) 낮: 맑은 하늘 ≥ 실제
    Fs, Fc = np.maximum(raw[169], 0), np.maximum(raw[228129], 0)
    d_s, d_c = Fs[day][:, box], Fc[day][:, box]
    chk["c_clear_ge_all"] = {"day_hours": int(day.sum()), "box_points": int(box.sum()), "share_ssrd_gt_ssrdc_plus1": float((d_s > d_c + 1.0).mean()),
                             "max_excess_wm2": float((d_s - d_c).max()), "box_mean_ssrd_le_ssrdc_all_hours": bool((d_s.mean(axis=1) <= d_c.mean(axis=1) + 1e-9).all()),
                             "box_mean_ssrdc_over_formula": [round(float(x), 3) for x in d_c.mean(axis=1) / G1[day]]}
    # (d) 값 범위
    chk["d_range"] = {"ssrd_hourly_min_max": [float(raw[169].min()), float(raw[169].max())], "ssrdc_hourly_min_max": [float(raw[228129].min()), float(raw[228129].max())],
                      "ssrd_acc_min": float(acc[169].min()), "ssrdc_acc_min": float(acc[228129].min()),
                      "tcc_min_max": [float(tcc.min()), float(tcc.max())], "tcc_in_0_1": bool(tcc.min() >= -1e-6 and tcc.max() <= 1 + 1e-6)}
    # 연결 시험 파일과 같은 메시지 값이 같은지
    conn = os.path.join(TEST, f"conn_ssrd_{TEST_RUN:%Y%m%d}.grib")
    if os.path.exists(conn):
        cm = {m["step"]: m["values"] for m in decode_file(conn)}
        chk["e_same_as_conn"] = bool(all(np.array_equal(cm[s], V[(169, s)]) for s in (32, 33)))
    passed = (all(chk["a_header"].values()) and all(v["n_neg_below_-0.5"] == 0 for v in chk["b_accum"].values())
              and all((v["night_box_mean_max_wm2"] or 0) < 1.0 for v in chk["b_accum"].values())
              and chk["c_clear_ge_all"]["box_mean_ssrd_le_ssrdc_all_hours"] and chk["d_range"]["tcc_in_0_1"]
              and chk["d_range"]["ssrd_acc_min"] >= 0 and chk["d_range"]["ssrdc_acc_min"] >= 0 and chk.get("e_same_as_conn", True))
    out = {"request": req, **info, "header": hs, "checks": chk, "passed": passed}
    save_report("decode", out)
    print(json.dumps({k: v for k, v in out.items() if k != "request"}, ensure_ascii=False, indent=1, default=str))
    print(f"[해독 확인] {'통과' if passed else '불통과 — 멈추고 보고'}")


# ---------------------------------------------------------------- 전체 받기
def month_key(first: dt.date) -> str:
    return f"{first:%Y%m}"


def req_cost(first: dt.date, last: dt.date) -> int:
    """ADS 비용 = 실행 일수 × 예보 시간 수 × 변수 수 (비용 API 값 1,488 = 31 × 16 × 3과 같은 식)."""
    return ((last - first).days + 1) * len(CG.STEPS) * len(CG.VARS)


def chunk_key(ms: list[tuple[dt.date, dt.date]]) -> str:
    return month_key(ms[0][0]) if len(ms) == 1 else f"{month_key(ms[0][0])}-{month_key(ms[-1][0])}"


def group_chunks(todo: list[tuple[dt.date, dt.date]]) -> list[tuple[str, list[tuple[dt.date, dt.date]]]]:
    """남은 달(시간 순) → [(키, 달 목록)]. 이어진 달끼리 CHUNK_MONTHS개까지, 비용 ≤ COST_LIMIT로 묶는다. 한 달짜리 키는 달 키(YYYYMM)와 같다."""
    out, cur = [], []
    for f, l in todo:
        if cur and (len(cur) >= CHUNK_MONTHS or cur[-1][1] + dt.timedelta(days=1) != f or req_cost(cur[0][0], l) > COST_LIMIT):
            out.append(cur)
            cur = []
        cur.append((f, l))
    if cur:
        out.append(cur)
    return [(chunk_key(c), c) for c in out]


def key_months(k: str, rng: dict) -> list[tuple[dt.date, dt.date]]:
    """작업 키(YYYYMM 또는 YYYYMM-YYYYMM) → 달 목록."""
    a, b = (k.split("-") + [k])[:2]
    return [rng[m] for m in sorted(rng) if a <= m <= b]


def split_by_month(blob: bytes, ms: list[tuple[dt.date, dt.date]]) -> tuple[dict[str, bytes], int]:
    """묶음 파일 → ({달: 그 달 실행의 메시지를 원래 순서대로 이은 바이트}, 메시지 수). 메시지 구성이 요청(실행 × 변수 3 × 예보 시간 16)과 다르면 ValueError."""
    msgs = CG.messages(blob)
    if sum(len(m) for m in msgs) != len(blob):
        raise ValueError("메시지 길이 합 ≠ 파일 크기")
    parts = {month_key(f): [] for f, _ in ms}
    want = {(f + dt.timedelta(days=i), pid, s) for f, l in ms for i in range((l - f).days + 1) for pid in CG.VARS.values() for s in CG.STEPS}
    got = []
    for m in msgs:
        o = CG.decode(m)
        k = f"{o['run']:%Y%m}"
        if k not in parts:
            raise ValueError(f"요청 밖 달의 메시지 {k}")
        parts[k].append(m)
        got.append((o["run"].date(), o["pid"], o["step"]))
    if len(got) != len(set(got)) or set(got) != want:
        raise ValueError(f"메시지 구성이 요청과 다름 ({len(got)}개, 요청 {len(want)}개)")
    return {k: b"".join(v) for k, v in parts.items()}, len(msgs)


def read_manifest() -> pd.DataFrame:
    if not os.path.exists(MANIFEST):
        return pd.DataFrame(columns=MAN_COLS)
    return pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)


def write_manifest(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: r["month"])
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MAN_COLS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MAN_COLS})
    os.replace(tmp, MANIFEST)


def append_chunk_row(row: dict) -> None:
    new = not os.path.exists(CHUNKS)
    with open(CHUNKS, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CHUNK_COLS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in CHUNK_COLS})


def load_jobs() -> dict:
    if not os.path.exists(JOBS):
        return {}
    with open(JOBS, encoding="utf-8") as f:
        return json.load(f)


def save_jobs(jobs: dict) -> None:
    tmp = JOBS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=1)
    os.replace(tmp, JOBS)


def write_month_file(k: str, data: bytes) -> str:
    """달별 파일을 쓴다. 이미 있으면 바이트가 같을 때만 그대로 두고, 다르면 멈춘다(덮어쓰지 않음)."""
    target = os.path.join(RAW, f"{k}.grib")
    if os.path.exists(target):
        with open(target, "rb") as f:
            if f.read() != data:
                raise SystemExit(f"[전체 받기 멈춤] 이미 있는 {k}.grib와 나눈 바이트가 다름 (덮어쓰지 않음)")
        return target
    tmp = target + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, target)
    return target


def fetch_all() -> None:
    """남은 달을 묶음(group_chunks)으로 MAX_OUTSTANDING건까지 걸어 두고 끝난 것부터 내려받는다. 여러 달 묶음은 달별 파일로 나눈다.
    jobs.json의 작업(달 키 또는 묶음 키)은 다시 제출하지 않고 이어 받는다. 같은 요청의 실패는 1번만 다시 보내고, 또 실패하면 멈춘다."""
    os.makedirs(RAW, exist_ok=True)
    cl = client()
    ms = CG.months()
    rng = {month_key(f): (f, l) for f, l in ms}
    rows = read_manifest().to_dict("records")
    done = {r["month"] for r in rows}
    jobs = load_jobs()                       # 작업 키 → {"request_id", "tries", "submitted_local"}
    covered = {month_key(f) for k in jobs for f, _ in key_months(k, rng)}
    todo = [(f, l) for f, l in ms if month_key(f) not in done]
    queue = group_chunks([(f, l) for f, l in todo if month_key(f) not in covered])
    print(f"[전체 받기] 달 {len(ms)}개, 받은 달 {len(done)}개, 남은 달 {len(todo)}개, 걸어 둔 작업 {len(jobs)}개 {sorted(jobs)}, "
          f"새 요청 {len(queue)}건 {[k for k, _ in queue]} (비용 {[req_cost(c[0][0], c[-1][1]) for _, c in queue]}, 한도 {COST_LIMIT}) ({time.strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
    if any(req_cost(c[0][0], c[-1][1]) > COST_LIMIT for _, c in queue):
        raise SystemExit("[전체 받기 멈춤] 비용 한도를 넘는 묶음")
    t_start = time.time()
    remotes, last = {}, {}
    for k, j in jobs.items():
        remotes[k] = cl.get_remote(j["request_id"])
    hold = [0.0]                             # 대기 한도 거절 뒤 이 시각(time.time())까지 새로 제출하지 않음
    while remotes or queue:
        while queue and len(remotes) < MAX_OUTSTANDING and time.time() >= hold[0]:
            k, c = queue.pop(0)
            req = CG.request_for(c[0][0], c[-1][1])
            r = cl.submit(CG.DATASET, req)
            remotes[k] = r
            jobs[k] = {"request_id": r.request_id, "tries": jobs.get(k, {}).get("tries", 0) + 1, "submitted_local": time.strftime("%Y-%m-%d %H:%M:%S")}
            save_jobs(jobs)
            print(f"  {k} 제출 {r.request_id} (시도 {jobs[k]['tries']}, 달 {len(c)}개, 비용 {req_cost(c[0][0], c[-1][1])}, {time.strftime('%H:%M:%S')})", flush=True)
        for k in list(remotes):
            r = remotes[k]
            try:
                st = r.status
            except Exception as e:                         # 일시적 접속 오류는 다음 차례에 다시 본다
                print(f"  {k} 상태 조회 오류 {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            if st != last.get(k):
                print(f"  {k} {st} ({time.strftime('%H:%M:%S')})", flush=True)
                last[k] = st
            if st == "successful":
                c = key_months(k, rng)
                f, l = c[0][0], c[-1][1]
                req = CG.request_for(f, l)
                stamp = {"request_sha256": req_sha(req), "request_id": r.request_id, "created_utc": iso(r.created_at), "started_utc": iso(r.started_at),
                         "finished_utc": iso(r.finished_at)}
                if len(c) == 1:                                # 달 1개: 받은 파일이 곧 달별 파일
                    target = os.path.join(RAW, f"{k}.grib")
                    tmp = target + ".part"
                    r.download(tmp)
                    os.replace(tmp, target)
                    rows.append({"month": k, "first_run": f"{f:%Y-%m-%d}", "last_run": f"{l:%Y-%m-%d}", **stamp,
                                 "downloaded_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "bytes": str(os.path.getsize(target)),
                                 "sha256": sha_file(target), "chunk": ""})
                    got_b = int(rows[-1]["bytes"])
                else:                                          # 묶음: 원본을 raw/chunks/에 두고 실행 날짜의 달로 나눈다
                    os.makedirs(RAW_CHUNK, exist_ok=True)
                    ctarget = os.path.join(RAW_CHUNK, f"{k}.grib")
                    tmp = ctarget + ".part"
                    r.download(tmp)
                    os.replace(tmp, ctarget)
                    dl = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
                    with open(ctarget, "rb") as fh:
                        blob = fh.read()
                    try:
                        parts, nmsg = split_by_month(blob, c)
                    except ValueError as e:
                        save_jobs(jobs)
                        raise SystemExit(f"[전체 받기 멈춤] {k} 묶음 파일을 달로 나눌 수 없음: {e}")
                    for mf, ml in c:
                        mk = month_key(mf)
                        target = write_month_file(mk, parts[mk])
                        rows.append({"month": mk, "first_run": f"{mf:%Y-%m-%d}", "last_run": f"{ml:%Y-%m-%d}", **stamp, "downloaded_utc": dl,
                                     "bytes": str(os.path.getsize(target)), "sha256": sha_file(target), "chunk": k})
                    append_chunk_row({"chunk": k, "first_run": f"{f:%Y-%m-%d}", "last_run": f"{l:%Y-%m-%d}", "months": str(len(c)), **stamp,
                                      "downloaded_utc": dl, "bytes": str(len(blob)), "sha256": sha_file(ctarget), "n_msg": str(nmsg)})
                    got_b = len(blob)
                write_manifest(rows)
                del remotes[k], jobs[k]
                save_jobs(jobs)
                print(f"  {k} 받음 {got_b:,} B, 달 {len(c)}개 ({len(rows)}/{len(ms)}, {(time.time() - t_start) / 60:.1f}분)", flush=True)
            elif st in ("failed", "rejected", "dismissed", "deleted"):
                try:
                    r.results_ready
                    msg = st
                except Exception as e:
                    msg = str(e)[:500]
                del remotes[k]
                item = (k, key_months(k, rng))
                if QUEUE_MSG in msg:                       # 서버 대기 한도: 자료 실패가 아니라 횟수에 넣지 않고 기다렸다 다시 보낸다
                    jobs.pop(k, None)
                    save_jobs(jobs)
                    queue.insert(0, item)
                    hold[0] = time.time() + HOLD_S
                    print(f"  {k} 대기 한도로 거절 → {HOLD_S}초 뒤 다시 제출 (실패 횟수에 넣지 않음)", flush=True)
                    continue
                print(f"  {k} 실패: {msg}", flush=True)
                if jobs[k]["tries"] >= 2:
                    save_jobs(jobs)
                    raise SystemExit(f"[전체 받기 멈춤] {k} 같은 요청이 2번 실패: {msg}")
                queue.insert(0, item)
        if remotes or queue:
            time.sleep(POLL_S)
    print(f"[전체 받기] 끝: {len(rows)}/{len(ms)}개, {(time.time() - t_start) / 60:.1f}분 ({time.strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
    summarize_manifest()


def summarize_manifest() -> None:
    m = read_manifest()
    if m.empty:
        print("manifest 없음")
        return
    c, s, f = (pd.to_datetime(m[k], utc=True, errors="coerce") for k in ("created_utc", "started_utc", "finished_utc"))
    w = (f - c).dt.total_seconds() / 60
    q = (s - c).dt.total_seconds() / 60
    print(f"[manifest] 요청 {len(m)}건, 합계 {m.bytes.astype(int).sum():,} B, 제출→완료 분 중앙값 {w.median():.1f}·최대 {w.max():.1f}, 대기(제출→시작) 중앙값 {q.median():.1f}분, "
          f"SHA256 {sha_file(MANIFEST)}")


# ---------------------------------------------------------------- 받기 점검 (접속 없음)
def verify() -> int:
    """PLAN 4장 받기 점검. 어긋나면 종료 코드 1. 보고는 집계값만."""
    m = read_manifest()
    ms = CG.months()
    probs = []
    if sorted(m.month) != sorted(month_key(f) for f, _ in ms):
        probs.append(f"manifest 달 {len(m)}개 ≠ {len(ms)}개")
    grids, units, nmsg = set(), {p: set() for p in CG.VARS.values()}, 0
    min_diff = {169: np.inf, 228129: np.inf}
    max_flux = {169: -np.inf, 228129: -np.inf}
    tcc_rng = [np.inf, -np.inf]
    runs_seen = set()
    for _, r in m.iterrows():
        p = os.path.join(RAW, f"{r.month}.grib")
        if not os.path.exists(p):
            probs.append(f"{r.month} 파일 없음")
            continue
        if os.path.getsize(p) != int(r.bytes) or sha_file(p) != r.sha256:
            probs.append(f"{r.month} 크기·SHA256이 manifest와 다름")
            continue
        try:
            dec = decode_file(p)
        except ValueError as e:
            probs.append(f"{r.month} 해독 불가: {e}")
            continue
        nmsg += len(dec)
        f0, l0 = dt.date.fromisoformat(r.first_run), dt.date.fromisoformat(r.last_run)
        want = {(f0 + dt.timedelta(days=i), pid, s) for i in range((l0 - f0).days + 1) for pid in CG.VARS.values() for s in CG.STEPS}
        got = [(o["run"].date(), o["pid"], o["step"]) for o in dec]
        if len(got) != len(set(got)) or set(got) != want:
            probs.append(f"{r.month} 메시지 구성이 요청과 다름 ({len(got)}개, 요청 {len(want)}개)")
        if any(o["run"].hour != CG.RUN_HOUR or o["run"].minute != 0 for o in dec):
            probs.append(f"{r.month} 12 UTC가 아닌 실행")
        for o in dec:
            grids.add((o["ni"], o["nj"], o["la1"], o["lo1"], o["la2"], o["lo2"], o["di"], o["dj"]))
            units[o["pid"]].add(float(f"{o['unit_val']:.6g}"))
            if not np.isfinite(o["values"]).all():
                probs.append(f"{r.month} {o['run']:%Y-%m-%d} {SHORT_OF(o['pid'])} {o['step']} 값이 유한하지 않음")
        V = {(o["run"].date(), o["pid"], o["step"]): o["values"] for o in dec}
        for d in sorted({g[0] for g in got}):
            runs_seen.add(d)
            for pid in (169, 228129):
                if all((d, pid, s) in V for s in CG.STEPS):
                    a = np.stack([V[(d, pid, s)] for s in CG.STEPS])
                    hd = np.diff(a, axis=0) / 3600.0
                    min_diff[pid] = min(min_diff[pid], float(hd.min()))
                    max_flux[pid] = max(max_flux[pid], float(hd.max()))
            if all((d, 164, s) in V for s in CG.STEPS):
                t = np.stack([V[(d, 164, s)] for s in CG.STEPS])
                tcc_rng = [min(tcc_rng[0], float(t.min())), max(tcc_rng[1], float(t.max()))]
    n_runs = len(CG.run_days())
    if len(runs_seen) != n_runs:
        probs.append(f"실행 {len(runs_seen)}회 ≠ {n_runs}회")
    if nmsg != n_runs * 48:
        probs.append(f"메시지 {nmsg:,}개 ≠ {n_runs * 48:,}개")
    if len(grids) != 1:
        probs.append(f"격자 {len(grids)}종 (1종이어야 함)")
    for pid in (169, 228129):
        if min_diff[pid] < -5.0:
            probs.append(f"{SHORT_OF(pid)} 누적 차분 최솟값 {min_diff[pid]:.2f} W/m² < −5")
        if max_flux[pid] > 1400.0:
            probs.append(f"{SHORT_OF(pid)} 시간 평균 최댓값 {max_flux[pid]:.1f} W/m² > 1400")
    if tcc_rng[0] < -0.01 or tcc_rng[1] > 1.01:
        probs.append(f"tcc 범위 {tcc_rng} 밖")
    g = next(iter(grids)) if len(grids) == 1 else None
    npts = None
    if g:
        lat = g[2] - g[7] * np.arange(g[1])
        lon = g[3] + g[6] * np.arange(g[0])
        npts = int(CG.box_mask(lat, lon).sum())
    print(f"[받기 점검] 달 {len(m)}개, 메시지 {nmsg:,}개, 실행 {len(runs_seen)}회, 격자 {sorted(grids)}, 사각형 점 {npts}")
    print(f"  저장 단위(값 단위) {({SHORT_OF(k): sorted(v) for k, v in units.items()})}")
    print(f"  차분 잡음 상한(2 × 단위 ÷ 3600, W/m²) {({SHORT_OF(k): round(2 * max(units[k]) / 3600, 4) for k in (169, 228129) if units[k]})}")
    print(f"  누적 차분 최솟값 {({SHORT_OF(k): round(v, 3) for k, v in min_diff.items()})} W/m², 시간 평균 최댓값 {({SHORT_OF(k): round(v, 1) for k, v in max_flux.items()})} W/m², tcc 범위 {[round(x, 4) for x in tcc_rng]}")
    if os.path.exists(MANIFEST):
        print(f"  manifest.csv SHA256 {sha_file(MANIFEST)}")
    if probs:
        print(f"[받기 점검 실패] {len(probs)}건")
        for x in probs[:30]:
            print(f"  - {x}")
        return 1
    print("[받기 점검] 통과")
    return 0


def SHORT_OF(pid: int) -> str:
    return CG.SHORT.get(pid, str(pid))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")         # -I 실행은 PYTHONIOENCODING을 무시한다
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true")
    g.add_argument("--test-decode", action="store_true")
    g.add_argument("--all", action="store_true")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.test:
        test_conn()
    elif a.test_decode:
        test_decode()
    elif a.all:
        fetch_all()
    elif a.verify:
        sys.exit(verify())
    elif a.summary:
        summarize_manifest()


if __name__ == "__main__":
    main()
