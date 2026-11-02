"""[FX] 예보 피처 확장 F1 실험. 규칙: CLAUDE.md [FX] (2026-11-02 18:47 실행 전 고정, 커밋 9eda10c).
피처 목록: 그 커밋의 docs/PLAN_features_20261102.md 3장. 후보는 F1 하나, 판정 fold는 fold2·3, 시드 세트 S1·S2.

    python src/cv3_cstarget.py                 # 선행: 기준 cs 시드별 예측 (cv3_seedpred_E4cstgt_<세트>_<fold>.parquet)
    python src/cv3_fx.py                       # 사전 확인 → 학습 → 보고 (experiment_log 기록 없음)
    python src/cv3_fx.py --resume              # 저장된 fold는 읽어서 쓰고 남은 fold만 학습 (사전 확인은 다시 함)
    python src/cv3_fx.py --report-only         # 저장된 예측으로 보고만
    python src/cv3_fx.py --report-only --log   # 보고 + experiment_log 기록 (cv3fx:F1:<세트>:<fold>, memo:FX F1 판정)
    python src/cv3_fx.py --test-selfcheck      # 합성·실데이터 검사만 (학습 없음)

피처 생성 시각 (원천 시각 = 대상일 D 0시 기준 분, 예측 시점 기준 D-1 17:00 = −420). pipeline.py는 바꾸지 않는다.
  round 17 값: D-1 17:00 발행(−420). 빈칸은 round 10(D-1 10:00 발행, −840)으로 채움 → 사용 가능.
  <열>_lead1        : ts+1 예보. 같은 대상일 안에서만 (D+1 예보는 D 발행이라 금지) → 원천 시각 = 그 칸의 발행 시각
  <열>_day·_dmax·_dmin : 같은 관측소·대상일의 ts 시 10~15 평균·최댓값·최솟값. 같은 발행분 → 칸들의 원천 시각 최댓값
  <열>_fleet        : 같은 ts의 전 관측소 _m2 평균. 같은 발행분 → 칸들의 원천 시각 최댓값. 1년치 통계 아님
  _m2 재료          : ts·ts−1 평균. ts−1이 전날 대상일이면 D-2 발행분(−1860) → 더 이른 정보
  wa_*_m2_d         : 발전소 단위 round 17 _m2 − round 10 _m2 (E4의 wa_temp_m2_d와 같음, A→B 대체 후) → LC.mx(두 round)
  ab_*_m2           : 대체 전 관측소 값의 A _m2 − B _m2 (A가 비면 NaN, 풍속 B는 km/h → m/s) → LC.mx(A, B)
원천 종류: 새 열은 wa_*(대체 없음) forecast_A, wb_* forecast_B, wa_*_m2_d·ab_* forecast_A + forecast_B. 실적·실측·SMP 없음.
원천 시각 값은 상수로 적지 않고 칸마다 실제 발행 시각을 계산해 열별 최댓값으로 등록한다 (pipeline._station_src와 같은 방식).

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·피처 목록 고정 확인, 전원 연결, selftest 전체 일치, E4 시드 42 fold1 재현, 기준 cs+DG W = 로그 1원 이내,
  합성·실데이터 검사, 누출 검사, 평가 구간 동적 검사. 동적 검사 경고(W1~W4)가 하나라도 있으면 보고하고 멈춘다.
학습 중: 전원 감시 스레드가 15초마다 확인하고, 전원이 끊기면 종료 코드 3으로 즉시 끝낸다. 끝난 fold 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1_<세트>_<fold>.parquet, outputs/fx_fold_times.csv,
  outputs/fx_status.txt, outputs/fx_availability_report.csv, outputs/fx_run.log. 제출 파일은 만들지 않는다.
"""
from __future__ import annotations
import argparse, csv, datetime, gc, os, subprocess, sys, threading, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, run_fold, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import slope_s, t_bar, years, MIN_SITES
from diag_pr_trend import clear_hours
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result

M = 1e6
TAG, CS_TAG = "E4csF1", "E4cstgt"
RUN_SETS = ["S1", "S2"]
JUDGE = ["fold2", "fold3"]
CAP_TIER = "리더보드 후보"
RULE_KEY = "[FX] 예보 피처 확장 판정 (2026-11-02 18:47 실행 전 고정"
RULE_COMMIT = "9eda10c"
PLAN_FILE = "docs/PLAN_features_20261102.md"
MEMO = "memo:FX F1 판정"
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
TRAIN_END = pd.Timestamp("2025-06-01 00:00", tz="Asia/Seoul")
REF_FROM, REF_TO = datetime.date(2025, 1, 1), datetime.date(2025, 5, 31)    # 참고 출력 구간 (대상일)
BANDS = [("밤(20~6)", [20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6]), ("아침(7~10)", [7, 8, 9, 10]),
         ("한낮(11~15)", [11, 12, 13, 14, 15]), ("오후(16~19)", [16, 17, 18, 19])]
TIMES = f"{OUTD}/fx_fold_times.csv"
STATUS = f"{OUTD}/fx_status.txt"
AV_REPORT = f"{OUTD}/fx_availability_report.csv"
RUNLOG = f"{OUTD}/fx_run.log"
EXIT_POWER, EXIT_WARN = 3, 4
POWER_POLL_SEC = 15

A_COLS = [c for c in P.WA_BASE if c != "wa_cloud"]
B_COLS = [c for c in P.WB_BASE if c != "wb_cloud"]
NON_CLOUD = A_COLS + B_COLS
STATION_SUF = ("_lead1", "_day", "_dmax", "_dmin", "_fleet")
ROUND_DIFF = ["wa_humidity", "wa_rain", "wa_wind_speed"]     # E4에 wa_temp_m2_d가 이미 있음. B는 [FX]에서 뺌
AB_PAIRS = {"ab_temp_m2": "wa_temp", "ab_hum_m2": "wa_humidity", "ab_rain_m2": "wa_rain", "ab_wind_m2": "wa_wind_speed"}
FX_FEATS = ([f"{c}_lead1" for c in NON_CLOUD] + [f"{c}_{s}" for c in NON_CLOUD for s in ("day", "dmax", "dmin")]
            + [f"{c}_fleet" for c in NON_CLOUD] + [f"{c}_m2_d" for c in ROUND_DIFF] + list(AB_PAIRS))
KINDS = {f: (("forecast_A", "forecast_B") if f.endswith("_m2_d") or f.startswith("ab_")
             else ("forecast_A",) if f.startswith("wa_") else ("forecast_B",)) for f in FX_FEATS}
LAST = ["시작 전"]


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def append_csv(path: str, row: dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


class Tee:
    """화면과 실행 로그에 같이 쓴다."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for x in self.streams:
            x.write(s)

    def flush(self):
        for x in self.streams:
            x.flush()


# ---------------------------------------------------------------- 전원 감시
def start_watchdog(check=on_ac_power, interval: float = POWER_POLL_SEC, note: bool = True) -> threading.Event:
    """전원이 끊기면 종료 코드 3으로 프로세스를 끝낸다. LightGBM 반복 중에도 파이썬 스레드가 돈다 (ctypes가 GIL을 놓음)."""
    stop = threading.Event()

    def loop():
        while not stop.wait(interval):
            if check() is not True:
                if note:
                    status(f"중단: 학습 중 전원 끊김 ({power_str()})")
                    print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 fold 저장본은 남음, --resume으로 이어서 가능", flush=True)
                os._exit(EXIT_POWER)

    threading.Thread(target=loop, daemon=True).start()
    return stop


# ---------------------------------------------------------------- 새 열 (관측소 단위)
def fx_station(f: pd.DataFrame, st: str, cols: list[str], r: int) -> dict:
    """관측소 × 시각 격자에 round r 예보를 놓고(빈칸은 다른 round, prep_station과 같음) 새 표현과 열별 원천 시각 최댓값을 만든다.
    반환 {"stations", "grid", "vals": {이름: (관측소, 시각) 배열}, "src": {이름: 분}}."""
    grid = pd.date_range(f.ts.min(), f.ts.max(), freq="h").as_unit("us")
    stations = sorted(f[st].unique())
    idx = pd.MultiIndex.from_product([stations, grid], names=[st, "ts"])
    main = f[f["round"] == r].set_index([st, "ts"])[cols].reindex(idx)
    alt = f[f["round"] == P.ALT[r]].set_index([st, "ts"])[cols].reindex(idx)
    shape = (len(stations), len(grid))
    R = lambda a: np.asarray(a, dtype="float64").reshape(shape)
    day1 = (grid.tz_localize(None) - pd.Timedelta(hours=1)).to_numpy().astype("datetime64[D]").astype(np.int64)
    day2 = np.broadcast_to(day1.astype("float64"), shape)
    hour = np.asarray(grid.hour)
    mid = np.broadcast_to((hour >= 10) & (hour <= 15), shape)
    vals, src = {}, {}

    def put(name: str, v: np.ndarray, s: np.ndarray) -> None:
        has = ~np.isnan(v)
        if (has & np.isnan(s)).any():
            raise AssertionError(f"원천 시각 계산 누락: {name}")
        vals[name] = v
        src[name] = int(s[has].max()) if has.any() else None

    for c in cols:
        has_m, has_a = main[c].notna().to_numpy(), alt[c].notna().to_numpy()
        x = R(main[c].combine_first(alt[c]).to_numpy(dtype="float64"))
        s = R(np.where(has_m, LC.issue_minutes(r), np.where(has_a, LC.issue_minutes(P.ALT[r]), np.nan)))
        prev = P._shift2(x, 1)
        prev_s = P._shift2(s, 1) - 1440 * (day2 - P._shift2(day2, 1))
        m2 = np.where(np.isnan(prev), x, (x + prev) / 2)
        m2_s = np.where(np.isnan(prev), s, np.fmax(s, prev_s))
        same = P._shift2(day2, -1) == day2                       # 같은 대상일의 ts+1만
        put(c, x, s)
        put(c + "_m2", m2, m2_s)
        put(c + "_lead1", np.where(same, P._shift2(x, -1), np.nan), np.where(same, P._shift2(s, -1), np.nan))
        g = pd.DataFrame(np.where(mid, x, np.nan).T).groupby(day1)
        ds = pd.DataFrame(np.where(mid & ~np.isnan(x), s, np.nan).T).groupby(day1).transform("max").to_numpy().T
        put(c + "_day", g.transform("mean").to_numpy().T, ds)
        put(c + "_dmax", g.transform("max").to_numpy().T, ds)
        put(c + "_dmin", g.transform("min").to_numpy().T, ds)
        fl = pd.DataFrame(m2).mean(axis=0).to_numpy()
        fs = pd.DataFrame(np.where(np.isnan(m2), np.nan, m2_s)).max(axis=0).to_numpy()
        put(c + "_fleet", np.broadcast_to(fl, shape).copy(), np.broadcast_to(fs, shape).copy())
    return {"stations": stations, "grid": grid, "vals": vals, "src": src}


def positions(frame: pd.DataFrame, sites: pd.DataFrame, block: dict, stcol: str) -> tuple[np.ndarray, np.ndarray]:
    stn = frame.site_id.map(sites.set_index("site_id")[stcol]).to_numpy()
    return pd.Index(block["stations"]).get_indexer(stn), block["grid"].get_indexer(pd.DatetimeIndex(frame.ts))


def pick(arr: np.ndarray, pos: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    a, b = pos
    out = np.full(len(a), np.nan)
    ok = (a >= 0) & (b >= 0)
    out[ok] = arr[a[ok], b[ok]]
    return out


def attach_fx(FR: dict, part: str, sites: pd.DataFrame) -> dict:
    """FR = train_frames/predict_frames 결과. FR[17]에 새 열을 붙이고(행 순서 유지) {열: 원천 시각}을 돌려준다."""
    if not (FR[17].site_id.equals(FR[10].site_id) and FR[17].ts.equals(FR[10].ts)):
        raise AssertionError("round 17·10 프레임 행이 다름")
    fa = pd.read_parquet(f"{P.PROC}/forecast_wa_{part}.parquet", columns=["wa_station", "round", "ts"] + A_COLS)
    fb = pd.read_parquet(f"{P.PROC}/forecast_wb_{part}.parquet", columns=["wb_station", "round", "ts"] + B_COLS)
    A, B = fx_station(fa, "wa_station", A_COLS, 17), fx_station(fb, "wb_station", B_COLS, 17)
    pa, pb = positions(FR[17], sites, A, "wa_station"), positions(FR[17], sites, B, "wb_station")
    new, src = {}, {}
    for block, pos, cols in ((A, pa, A_COLS), (B, pb, B_COLS)):
        for c in cols:
            for suf in STATION_SUF:
                new[c + suf] = pick(block["vals"][c + suf], pos)
                src[c + suf] = block["src"][c + suf]
    for c in ROUND_DIFF:
        k = c + "_m2"
        new[k + "_d"] = FR[17][k].to_numpy(dtype="float64") - FR[10][k].to_numpy(dtype="float64")
        src[k + "_d"] = LC.mx(FR["src"][17][k], FR["src"][10][k])
    for name, a in AB_PAIRS.items():
        b, scale = P.A2B[a]
        new[name] = pick(A["vals"][a + "_m2"], pa) - pick(B["vals"][b + "_m2"], pb) * scale
        src[name] = LC.mx(A["src"][a + "_m2"], B["src"][b + "_m2"])
    if list(new) and set(new) != set(FX_FEATS):
        raise AssertionError(f"새 열 목록이 다름: {sorted(set(new) ^ set(FX_FEATS))}")
    add = pd.DataFrame({k: new[k].astype("float32") for k in FX_FEATS}, index=FR[17].index)
    dup = sorted(set(add.columns) & set(FR[17].columns))
    if dup:
        raise AssertionError(f"프레임에 이미 있는 열: {dup}")
    FR[17] = pd.concat([FR[17], add], axis=1)
    return {k: src[k] for k in FX_FEATS}


def make_cfg(src: dict) -> dict:
    return {**E4, "target": "cs", "extra": list(FX_FEATS), "extra_src": dict(src), "extra_kind": dict(KINDS)}


# ---------------------------------------------------------------- 사전 확인
def plan_feats() -> set:
    """규칙 커밋의 PLAN 문서 3장 표에서 피처 이름을 읽는다."""
    raw = subprocess.check_output(["git", "-C", P.ROOT, "show", f"{RULE_COMMIT}:{PLAN_FILE}"])
    text = raw.decode("utf-8").replace("\r\n", "\n")
    sec = text[text.index("### 3-2."):text.index("### 3-5.")]
    names = set()
    for line in sec.splitlines():
        if line.startswith("| `"):
            cells = [c.strip() for c in line.split("|")[1:-1]]
            names |= {c.strip("`") for c in cells[1:6]} if len(cells) == 8 else {cells[0].strip("`")}
    return names


def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if RULE_KEY not in fh.read():
            sys.exit("[사전 확인 실패] CLAUDE.md에 [FX] 규칙이 없음")
    plan = plan_feats()
    if plan != set(FX_FEATS) or len(FX_FEATS) != 67 or len(set(FX_FEATS)) != 67:
        sys.exit(f"[사전 확인 실패] 피처 목록이 규칙 커밋과 다름: {sorted(plan ^ set(FX_FEATS))}")
    cfg = make_cfg({f: -420 for f in FX_FEATS})
    f, f4 = P.feats_for(cfg), P.feats_for(E4)
    if len(f) != 151 or f[:84] != f4 or f[84:] != FX_FEATS:
        sys.exit(f"[사전 확인 실패] 피처 구성이 다름 (후보 {len(f)}개)")
    done(f"규칙·피처 목록 확인: 커밋 {RULE_COMMIT} 목록과 같음, 피처 {len(f)}개 = E4 84개 + 새 열 {len(FX_FEATS)}개")


def selfcheck() -> None:
    """학습 없이 하는 검사: 합성 데이터, 실데이터에서 기존 운량 파생 열과 같은지, 누출 검사가 잡는지, 전원 감시."""
    # 합성: 관측소 2곳, 대상일 2일. 값 = 관측소 번호 × 100 + 시각 순번
    ts = pd.date_range("2024-01-01 01:00", "2024-01-03 00:00", freq="h", tz="Asia/Seoul").as_unit("us")
    rows = []
    for i, st in enumerate(("X", "Y")):
        for j, t in enumerate(ts):
            rows += [{"st": st, "round": 17, "ts": t, "v": 100.0 * i + j}, {"st": st, "round": 10, "ts": t, "v": 100.0 * i + j + 0.5}]
    syn = pd.DataFrame(rows)
    o = fx_station(syn, "st", ["v"], 17)
    v = o["vals"]
    assert np.isnan(v["v_lead1"][0, 23]) and v["v_lead1"][0, 0] == 1.0 and v["v_lead1"][0, 22] == 23.0, "ts+1이 대상일을 넘음"
    d1 = [j for j, t in enumerate(ts) if t.hour in range(10, 16) and j < 24]
    assert v["v_day"][0, 0] == np.mean(d1) and v["v_dmax"][0, 0] == max(d1) and v["v_dmin"][0, 0] == min(d1), "일 요약 구간이 다름"
    assert v["v_day"][1, 5] == 100 + np.mean(d1), "일 요약이 관측소별이 아님"
    assert v["v_m2"][0, 1] == 0.5 and v["v_fleet"][0, 1] == (0.5 + 100.5) / 2, "_m2·전 지점 평균이 다름"
    assert o["src"]["v"] == -420 and o["src"]["v_lead1"] == -420 and o["src"]["v_fleet"] == -420, "round 17 원천 시각이 다름"
    assert fx_station(syn, "st", ["v"], 10)["src"]["v"] == -840, "round 10 원천 시각이 다름"
    hole = syn[~((syn["round"] == 10) & (syn.st == "X") & (syn.ts == ts[3]))]
    o10 = fx_station(hole, "st", ["v"], 10)
    assert o10["src"]["v"] == -420 and o10["vals"]["v"][0, 3] == 3.0, "round 10 빈칸 채움이 다름"
    no17 = syn[syn["round"] == 10]
    assert fx_station(no17, "st", ["v"], 17)["src"]["v"] == -840, "round 17이 없을 때 원천 시각이 다름"
    print("  합성 데이터: ts+1·일 요약·_m2·전 지점 평균·원천 시각·빈칸 채움 통과", flush=True)

    # 실데이터: 같은 함수로 운량을 계산하면 pipeline.prep_station 결과와 같아야 한다
    fc = P.load_forecasts("test")
    worst = 0.0
    for r in P.ROUNDS:
        for prov, st, col, fr in (("wa", "wa_station", "wa_cloud", fc[r][0]), ("wb", "wb_station", "wb_cloud", fc[r][1])):
            f = pd.read_parquet(f"{P.PROC}/forecast_{prov}_test.parquet", columns=[st, "round", "ts", col])
            o = fx_station(f, st, [col], r)
            shape = (len(o["stations"]), len(o["grid"]))
            for suf in ("", "_m2", "_lead1", "_day", "_fleet"):
                a, b = o["vals"][col + suf], fr[col + suf].to_numpy(dtype="float64").reshape(shape)
                if not (np.isnan(a) == np.isnan(b)).all():
                    raise AssertionError(f"결측 위치가 다름: {col}{suf} round {r}")
                worst = max(worst, float(np.nanmax(np.abs(a - b))))
                if o["src"][col + suf] != fc["src"][r][col + suf]:
                    raise AssertionError(f"원천 시각이 다름: {col}{suf} round {r}")
    if worst > 1e-4:
        raise AssertionError(f"운량 파생 열이 prep_station과 다름: 최대 차이 {worst}")
    print(f"  실데이터(평가 구간): 운량 _m2·_lead1·_day·_fleet와 원천 시각이 prep_station과 같음 (최대 차이 {worst:.2e})", flush=True)
    del fc

    # 누출 검사가 실제로 잡는지
    base = {"src": {"both": {"x": -420}}}
    good = {**E4, "extra_src": {"z": -420}, "extra_kind": {"z": ("forecast_A",)}}
    P.check_no_leak(["x_ok"], {**good, "extra_src": {"x_ok": -420}, "extra_kind": {"x_ok": ("forecast_A",)}}, base)
    bad = [("발행 시각 −419", {"extra_src": {"z": -419}, "extra_kind": {"z": ("forecast_A",)}}),
           ("원천 시각 미등록", {"extra_src": {}, "extra_kind": {"z": ("forecast_A",)}}),
           ("원천 종류 미등록", {"extra_src": {"z": -420}, "extra_kind": {}}),
           ("금지 종류", {"extra_src": {"z": -420}, "extra_kind": {"z": ("actual_energy",)}})]
    for label, kw in bad:
        try:
            P.check_no_leak(["z"], {**E4, **kw}, base)
        except AssertionError:
            continue
        raise AssertionError(f"누출 검사가 잡지 못함: {label}")
    print(f"  누출 검사: 잘못된 등록 {len(bad)}건 모두 실패 처리", flush=True)

    # 전원 감시
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--test-watchdog"], cwd=P.ROOT, capture_output=True, timeout=120)
    if r.returncode != EXIT_POWER:
        raise AssertionError(f"전원 감시가 종료 코드 {EXIT_POWER}로 끝나지 않음: {r.returncode}")
    print(f"  전원 감시: 전원 끊김을 흉내 내면 종료 코드 {EXIT_POWER}", flush=True)


def dg_params(sites: pd.DataFrame, cap: pd.Series) -> dict:
    """fold별 s·t̄ (cv3_csdg와 같은 계산)."""
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    x = clear_hours(sites)
    par = {}
    for name, start, _ in FOLDS:
        if name in JUDGE:
            s_, n = slope_s(x, start, cap)
            if n < MIN_SITES:
                sys.exit(f"[중단] {name} 기울기 대상 {n}곳 < {MIN_SITES}")
            par[name] = (s_, t_bar(gen, start), n)
    return par


def bundle_w(st: str, f: str, tag: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """저장 예측 → 묶음 합 × DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W)."""
    g = bundles(st, f, mirror, cap, tag=tag)
    s_, tb, _ = par[f]
    fc = np.clip(g.forecast.to_numpy(dtype="float64") * (1.0 + s_ * (years(g.ts) - tb)), 0, None)
    r = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
    return g, fc, r, day_w(g, fc, smp)


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(CS_TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(CS_TAG, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 cs 예측 없음: {miss}")
    W, names = {}, {}
    for s in RUN_SETS:
        for f in JUDGE:
            W[(s, f)] = bundle_w(s, f, CS_TAG, par, mirror, cap, smp, smp_df)[2]["W"]
            names[(s, f)] = f"cv3csdg:{s}:{f}"
    check_log(W, names, log, "기준 cs+DG")
    done("기준 cs+DG W = 로그 cv3csdg 4개 (1원 이내)")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임, 실측 프레임, cfg)를 돌려준다."""
    check_rule()
    if on_ac_power() is not True:
        sys.exit(f"[사전 확인 실패] 전원 상태: {power_str()}")
    done(f"전원: {power_str()}")
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    check_base(par, mirror, cap, smp, smp_df, log)
    selfcheck()
    done("합성·실데이터 검사")

    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)                     # LGB_PARAMS 기본 시드 42
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    d = W - ref
    if abs(d) >= 0.5 or round(ref / M, 6) != REPRO_REF_M:
        sys.exit(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {d:+,.3f}원)")
    done(f"E4 시드 42 fold1 재현: {W / M:.6f}M, 로그와 차이 {d:+.3f}원 ({fmt(time.time() - tf)})")
    del va

    import train_final as TF                         # train_final이 check_availability를 불러오므로 함수 안에서
    from check_availability import availability
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    src = {k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS}
    if any(v is None for v in src.values()):
        sys.exit(f"[사전 확인 실패] 값이 하나도 없는 열: {[k for k, v in src.items() if v is None]}")
    cfg = make_cfg(src)
    print(f"  새 열 생성 {fmt(time.time() - t1)} | 원천 시각 값별 열 수: " + str(pd.Series(src).value_counts().to_dict()), flush=True)
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="FX 사전 확인")
    done(f"누출 검사 통과: 피처 {len(P.feats_for(cfg))}개, 새 열 원천 시각 최댓값 {max(src.values())}분 (기준 −420)")

    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사")
    rep = pd.read_csv(AV_REPORT, encoding="utf-8-sig")
    nw = rep[rep.feature.isin(FX_FEATS)]
    print(f"  새 열 결측률 최대: 학습 {nw.train_nan.max():.4%} ({nw.feature[nw.train_nan.idxmax()]}), "
          f"평가 {nw.eval_nan.max():.4%} ({nw.feature[nw.eval_nan.idxmax()]})", flush=True)
    print(f"  새 열 최빈값 비율 최대: 학습 {nw.train_top_share.max():.2%} ({nw.feature[nw.train_top_share.idxmax()]}), "
          f"평가 {nw.eval_top_share.max():.2%} ({nw.feature[nw.eval_top_share.idxmax()]})", flush=True)
    ab = nw[nw.feature.isin(AB_PAIRS)]
    print("  A−B 열 결측률 (학습 / 평가): " + ", ".join(f"{a.feature} {a.train_nan:.4%} / {a.eval_nan:.4%}" for a in ab.itertuples()), flush=True)
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음. 처리 방법은 사용자에게 묻는다")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음 (벌금 W 계산 전 보고, 처리 방법은 사용자에게 묻는다):", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과: 실패 없음, 경고 없음")
    del PR
    gc.collect()
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 학습
def train(cfg, F, gen_raw, smp) -> None:
    folds = [x for x in FOLDS if x[0] in JUDGE]
    todo = [(s, f[0]) for s in RUN_SETS for f in folds if not os.path.exists(pred_path(TAG, s, f[0]))]
    print(f"남은 학습: {len(todo)}개 {todo} | {power_str()}", flush=True)
    stop = start_watchdog()
    t0 = time.time()
    for s in RUN_SETS:
        for name, start, end in folds:
            p = pred_path(TAG, s, name)
            if os.path.exists(p):
                print(f"  {s} {name}: 저장본 사용", flush=True)
                continue
            if on_ac_power() is not True:
                sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
            tf, p0 = time.time(), power_str()
            va = run_fold(cfg, SETS[s], F, gen_raw, start, end, smp)
            va.to_parquet(p, index=False)
            sec, p1 = time.time() - tf, power_str()
            append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": name,
                               "seconds": round(sec, 1), "duration": fmt(sec), "power_start": p0, "power_end": p1})
            done(f"{s} {name} 학습·저장 {fmt(sec)}, 전원 {p0}→{p1} (누적 {fmt(time.time() - t0)})")
    stop.set()


# ---------------------------------------------------------------- 보고
def report(par, mirror, cap, smp, smp_df, log, cand_tag: str, write_log: bool) -> None:
    pd.set_option("display.width", 220)
    W, D, RES, BD = {}, {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            gb, fb, rb, db = bundle_w(s, f, CS_TAG, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc = bundle_w(s, f, cand_tag, par, mirror, cap, smp, smp_df)
            if not (gb[["group", "ts"]].equals(gc_[["group", "ts"]]) and np.array_equal(gb.actual, gc_.actual)):
                sys.exit("[중단] 후보·기준 묶음 행이 다름")
            W[("base", s, f)], W[("cand", s, f)] = rb["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = db, dc
            RES[(s, f)] = rc
            wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
            a = gb.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a) - np.abs(fb - a))
            h = gb.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rb["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            rows.append({"세트": s, "fold": f, "기준 cs+DG W (원)": f"{rb['W']:,.0f}", "F1+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3csdg:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 cs+DG")
    print(f"\n후보 저장 예측: {cand_tag} | 기준 cs+DG W = 로그 cv3csdg (1원 이내)")
    print("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()))
    print("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))

    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        print(f"  {s}: " + " / ".join(f"{dws[s][f] / M:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M:+.3f} 백만 원")
    print("  두 세트 평균: " + " / ".join(f"{dmean[f] / M:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M:+.3f} 백만 원")

    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    print("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 cs+DG) ===")
    print(f"A = {st['A']:+.3f} 백만 원")
    print(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([LB] 결론을 따름)")

    # 참고 출력 (판정에 안 씀)
    ref = {}
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    print(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    print(f"S1 {ref['S1'] / M:+.3f}, S2 {ref['S2'] / M:+.3f}, 두 세트 평균 {ref_mean / M:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M:+.3f}"
        brows.append(row)
    print("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    if os.path.exists(TIMES) and cand_tag == TAG:
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("\n=== (참고) 학습 시간 ===\n" + t.to_string(index=False))
        print(f"학습 합 {fmt(t.seconds.sum())}")

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    if cand_tag != TAG:
        sys.exit("[중단] 시험용 태그로는 로그를 쓰지 않음")
    names = [f"cv3fx:F1:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3fx 또는 memo:FX F1 판정 행이 이미 있음 → 추가 안 함")
    text0 = "[FX] F1(쓰는 열의 운량 외 표현 67개, round 17, 피처 151개) + cs + DG"
    log_experiment([(f"cv3fx:F1:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} 중앙값 앙상블 × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_fx.py: 기준 cs+DG(cv3csdg), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 ΔW {ref_mean / M:+.3f}M. "
            f"실행 전 예상은 차이 없음(유지)이었는데 결과가 크게 달랐음. 사전 확인 모두 통과, 동적 검사 실패·경고 없음. "
            f"규칙은 CLAUDE.md [FX] 2026-11-02 18:47 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음, 제출 파일 생성 안 함.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3fx 행 {len(names)}개와 {MEMO} 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    if not a.report_only:
        exist = [p for s in RUN_SETS for f in JUDGE if os.path.exists(p := pred_path(TAG, s, f))]
        if exist and not a.resume:
            sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train(cfg, F, gen_raw, smp)
        del F, gen_raw
        gc.collect()
    report(par, mirror, cap, smp, smp_df, log, a.cand_tag, a.log)
    done("보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true", help="저장된 예측으로 보고만")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    ap.add_argument("--log", action="store_true", help="보고 뒤 experiment_log에 기록 (--report-only와 함께)")
    ap.add_argument("--cand-tag", default=TAG, help="(시험용) 후보 저장 예측 이름. 기준과 같게 주면 ΔW 0으로 보고 코드만 시험")
    ap.add_argument("--test-selfcheck", action="store_true", help="학습 없이 합성·실데이터·누출·전원 감시 검사만")
    ap.add_argument("--test-watchdog", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.test_watchdog:
        start_watchdog(check=lambda: False, interval=0.2, note=False)
        time.sleep(30)
        sys.exit(0)                                  # 감시가 끝내지 못하면 0 → selfcheck 실패
    if a.test_selfcheck:
        check_rule()
        selfcheck()
        print("검사 통과")
        return
    if a.report_only and a.cand_tag != TAG and a.log:
        sys.exit("시험용 태그로는 --log를 쓸 수 없음")
    if a.cand_tag == TAG:                            # 시험 실행은 실행 로그·상태 파일에 남기지 않는다
        sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
        status("시작 (" + ("보고만" if a.report_only else ("이어서" if a.resume else "새로")) + ")")
    try:
        run(a)
    except SystemExit as e:
        if a.cand_tag == TAG and e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        if a.cand_tag == TAG:
            status(f"오류로 중단: {type(e).__name__}: {e}")
            with open(STATUS, "a", encoding="utf-8") as fh:
                fh.write(traceback.format_exc() + "\n")
        raise
    if a.cand_tag == TAG:
        status("완료")


if __name__ == "__main__":
    main()
