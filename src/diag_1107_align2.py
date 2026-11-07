"""D2 후속 시각 정렬 진단 (2026-11-07, 사용자 지시, D2 결과를 본 뒤, 판정에 쓰지 않음, 학습 없음). experiment_log에 쓰지 않는다.

    python src/diag_1107_align2.py

이동 k ∈ −6 ~ +3시간. 규약은 D2와 같다: 기준 값 ts ↔ 비교 값 ts + k (k = −2면 비교 값의 2시간 앞 라벨과 짝).
1. B 운량 전국 가중 평균(round 17) vs mirror 묶음 실적 cs 비율, ts의 시 7~19, fold3 검증·학습. 시각별 평균을 뺀 상관도 (diag_1107_align와 같은 정의).
2. 라벨 규약 검사 (모든 시각 0~23, 같은 두 구간). 기준 → 비교:
   (a) A 예보 기온 → B 예보 기온 (round 17). 짝 = sites.csv에 함께 나오는 (wa_station, wb_station) 쌍
   (b) B 실측 기온 → B 예보 기온 (round 17, 같은 B 관측소)
   (c) A 실측 기온 → A 예보 기온 (round 17, 같은 A 관측소)
   (d) 참고: A 실측 기온 → B 실측 기온 (같은 짝). B의 예보·실측이 같은 시계를 쓰는지 보기 위한 것 (지시 밖)
   상관은 (짝, 시각) 행을 모은 Pearson. 함께 (짝, 대상일)별 평균을 두 값 모두에서 뺀 상관을 낸다 (계절·날마다 수준을 빼고 하루 주기만 본다).
   실측은 cv3_p8.clean_obs로 정리한다(중복 키 평균, 물리 범위 밖 NaN, B는 2021-11 깨짐 구간 NaN).
3. B 운량(전국 가중) vs 묶음 실적 비율의 최적 k를 연도(대상일 2022·2023·2024·2025)별, round 10·17별로. 2025는 1~5월뿐이다.
4. 대회 자료 README의 시각·B 예보 관련 문구를 파일에서 그대로 옮긴다 (데이터 행은 열지 않는다).
예보는 data/processed/forecast_w{a,b}_train.parquet(모델 입력과 같은 정리본), 실측은 data/raw/train/observed_w{a,b}.parquet (읽기만).
출력: outputs/diag_1107_align2.txt (집계만, 원본 행 없음)
"""
from __future__ import annotations
import datetime, os, re, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import fmt
from cv3_p8 import clean_obs
from diag_1107_align import actual_rows, ratio, national_cloud

SH = list(range(-6, 4))
HOURS = list(range(7, 20))
YEARS = [2022, 2023, 2024, 2025]
README = os.path.join(P.ROOT, "OIBC_2026_DATA", "handover 2", "01_participant_dataset", "README.md")
OUT = f"{OUTD}/diag_1107_align2.txt"


# ---------------------------------------------------------------- 공통
def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def best(c: dict, sign: int) -> int:
    """sign = −1이면 가장 작은 상관, +1이면 가장 큰 상관의 k."""
    return max(c, key=lambda k: sign * c[k])


def fmt_row(c: dict, sign: int) -> str:
    k = best(c, sign)
    return " | ".join(f"{c[s]:+.3f}" for s in SH) + f" | {k:+d} ({c[k]:+.3f})"


def fc_station(kind: str, col: str, rnd: int) -> pd.DataFrame:
    st = f"w{kind}_station"
    f = pd.read_parquet(f"{P.PROC}/forecast_w{kind}_train.parquet", columns=[st, "round", "ts", col])
    f = f[f["round"] == rnd].groupby([st, "ts"], as_index=False)[col].mean()
    f["ts"] = f.ts.dt.as_unit("us")
    return f


def obs_station(kind: str, col: str) -> tuple[pd.DataFrame, dict]:
    st = f"w{kind}_station"
    o = pd.read_parquet(f"{P.RAW}/train/observed_w{kind}.parquet", columns=[st, "ts", col])
    o["ts"] = o.ts.dt.as_unit("us")
    o, info = clean_obs(o, st, [col], kind.upper())
    return o.rename(columns={P.OBS_PREFIX + col: col}), info


# ---------------------------------------------------------------- 1·3. 묶음 실적 비율 vs 전국 운량
def ratio_corr(rows: pd.DataFrame, ser: pd.Series) -> tuple[dict, dict, int]:
    """공통 표본(모든 k 값이 있는 행)의 상관과 (묶음, 시)별 평균을 뺀 상관."""
    y = rows.ratio.to_numpy(dtype="float64")
    X = {k: ser.reindex(pd.DatetimeIndex(rows.ts) + pd.Timedelta(hours=k)).to_numpy(dtype="float64") for k in SH}
    ok = np.isfinite(y) & np.all([np.isfinite(X[k]) for k in SH], axis=0)
    raw = {k: corr(y[ok], X[k][ok]) for k in SH}
    cell = pd.MultiIndex.from_arrays([rows.group.to_numpy()[ok], rows.ts.dt.hour.to_numpy()[ok]])

    def anom(v):
        s = pd.Series(v[ok], index=cell)
        return (s - s.groupby(level=[0, 1]).transform("mean")).to_numpy()
    ya = anom(y)
    return raw, {k: corr(ya, anom(X[k])) for k in SH}, int(ok.sum())


# ---------------------------------------------------------------- 2. 기온 짝 상관 (격자: 관측소 × 시간 축)
def grid(df: pd.DataFrame, key: str, col: str, keys: list, axis: pd.DatetimeIndex) -> np.ndarray:
    G = np.full((len(keys), len(axis)), np.nan)
    pk = pd.Index(keys).get_indexer(df[key])
    pt = axis.get_indexer(pd.DatetimeIndex(df.ts))
    ok = (pk >= 0) & (pt >= 0)
    G[pk[ok], pt[ok]] = df[col].to_numpy(dtype="float64")[ok]
    return G


def pair_corr(R: np.ndarray, iR: np.ndarray, T: np.ndarray, iT: np.ndarray, tpos: np.ndarray, day: np.ndarray) -> tuple[dict, dict, int]:
    """기준 R[iR, t] ↔ 비교 T[iT, t + k]. 공통 표본 상관과 (짝, 대상일)별 평균을 뺀 상관, 표본 수."""
    Y = R[iR][:, tpos]
    X = {k: T[iT][:, tpos + k] for k in SH}
    ok = np.isfinite(Y) & np.all([np.isfinite(X[k]) for k in SH], axis=0)
    raw = {k: corr(Y[ok], X[k][ok]) for k in SH}
    pair = np.broadcast_to(np.arange(len(iR))[:, None], Y.shape)[ok]
    dd = np.broadcast_to(day[None, :], Y.shape)[ok]
    cid = pair.astype("int64") * (int(day.max()) + 1) + dd
    _, inv = np.unique(cid, return_inverse=True)
    cnt = np.bincount(inv)

    def anom(v):
        return v - (np.bincount(inv, weights=v) / cnt)[inv]
    ya = anom(Y[ok])
    return raw, {k: corr(ya, anom(X[k][ok])) for k in SH}, int(ok.sum())


# ---------------------------------------------------------------- 4. README 문구
def readme_quotes() -> list[str]:
    pats = [r"시각은 KST", r"`round=10`", r"\*\*`forecast_wb`\*\*", r"B 예보의 기온", r"\| `wb_temp` \|", r"\| `wb_cloud` \|",
            r"\*\*`observed_wb`\*\*", r"학습 구간에만 있습니다", r"\| `ts` \|"]
    with open(README, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    out = []
    for i, line in enumerate(lines, 1):
        if any(re.search(p, line) for p in pats):
            out.append(f"  README {i}행: {line}")
    return out


def main() -> None:
    t0 = time.time()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    _, start, end = next(x for x in FOLDS if x[0] == "fold3")
    periods = {"fold3 검증": lambda t: (t >= start) & (t <= end), "fold3 학습": lambda t: t < start}
    wA = sites.groupby("wa_station").capacity_kw.sum()
    wB = sites.groupby("wb_station").capacity_kw.sum()

    L = [f"D2 후속 시각 정렬 진단 ({datetime.datetime.now():%Y-%m-%d %H:%M}, D2 결과를 본 뒤, 판정에 쓰지 않음, 학습 없음, experiment_log 기록 없음)",
         "규약: 기준 값 ts ↔ 비교 값 ts + k (k = −2면 비교 값의 2시간 앞 라벨과 짝). 각 칸 = Pearson 상관, 끝 칸 = 가장 맞는 k (그 상관).",
         "운량은 음의 상관이라 가장 작은 상관, 기온은 가장 큰 상관을 가장 맞는 k로 본다.", ""]
    head = "  " + " | ".join(f"k={k:+d}" for k in SH) + " | 가장 맞는 k"

    # 1
    g = actual_rows(sites, mirror)
    rb = ratio(g, "group")
    natB = {r: national_cloud(fc_station("b", "wb_cloud", r).rename(columns={"wb_cloud": "cloud"}), "wb_station", wB) for r in (10, 17)}
    L.append("1. B 운량(round 17, 전국 가중) vs 묶음 실적 cs 비율, ts의 시 7~19")
    L.append(f"  구간·계산{'':<14}|" + head[1:])
    for pname, per in periods.items():
        rows = rb[per(rb.ts)].reset_index(drop=True)
        raw, an, n = ratio_corr(rows, natB[17])
        L.append(f"  {pname} 원래{'':<10}| " + fmt_row(raw, -1) + f" | 공통 {n:,}행")
        L.append(f"  {pname} 시각별 평균 뺌{'':<3}| " + fmt_row(an, -1))
    L.append("")
    print(f"1 끝 {fmt(time.time() - t0)}", flush=True)

    # 2
    fa_t, fb_t = fc_station("a", "wa_temp", 17), fc_station("b", "wb_temp", 17)
    oa_t, ia = obs_station("a", "wa_temp")
    ob_t, ib = obs_station("b", "wb_temp")
    lo = min(x.ts.min() for x in (fa_t, fb_t, oa_t, ob_t)) - pd.Timedelta(hours=8)
    hi = max(x.ts.max() for x in (fa_t, fb_t, oa_t, ob_t)) + pd.Timedelta(hours=8)
    axis = pd.date_range(lo.floor("h"), hi.ceil("h"), freq="h").as_unit("us")
    A_keys, B_keys = sorted(sites.wa_station.unique()), sorted(sites.wb_station.unique())
    GfA, GfB = grid(fa_t, "wa_station", "wa_temp", A_keys, axis), grid(fb_t, "wb_station", "wb_temp", B_keys, axis)
    GoA, GoB = grid(oa_t, "wa_station", "wa_temp", A_keys, axis), grid(ob_t, "wb_station", "wb_temp", B_keys, axis)
    pairs = sites[["wa_station", "wb_station"]].drop_duplicates().sort_values(["wa_station", "wb_station"])
    pA = pd.Index(A_keys).get_indexer(pairs.wa_station)
    pB = pd.Index(B_keys).get_indexer(pairs.wb_station)
    selfA, selfB = np.arange(len(A_keys)), np.arange(len(B_keys))
    day_all = np.asarray(pd.DatetimeIndex(axis - pd.Timedelta(hours=1)).tz_localize(None).normalize().asi8 // (86400 * 10**6), dtype="int64")
    day_all = day_all - day_all.min()
    margin = (np.arange(len(axis)) >= -min(SH)) & (np.arange(len(axis)) < len(axis) - max(SH))
    tests = [("(a) A 예보 → B 예보", GfA, pA, GfB, pB), ("(b) B 실측 → B 예보", GoB, selfB, GfB, selfB),
             ("(c) A 실측 → A 예보", GoA, selfA, GfA, selfA), ("(d) 참고: A 실측 → B 실측", GoA, pA, GoB, pB)]
    L.append(f"2. 기온 라벨 규약 검사 (round 17, 모든 시각). 짝 (wa, wb) {len(pairs)}쌍, A 관측소 {len(A_keys)}개, B 관측소 {len(B_keys)}개")
    L.append(f"  실측 정리: A 중복 키 {ia['dup_keys']}·범위 밖 {ia['range_wa_temp']}행, B 중복 키 {ib['dup_keys']}·범위 밖 {ib['range_wb_temp']}행·2021-11 깨짐 구간 {ib['b_window_rows']}행 NaN")
    L.append(f"  검사·구간·계산{'':<22}|" + head[1:] + " | 표본")
    summary = {}
    for name, R, iR, T, iT in tests:
        for pname, per in periods.items():
            tpos = np.nonzero(per(axis) & margin)[0]
            raw, an, n = pair_corr(R, iR, T, iT, tpos, day_all[tpos])
            summary[(name, pname)] = (best(raw, +1), best(an, +1))
            L.append(f"  {name:<20} {pname} 원래      | " + fmt_row(raw, +1) + f" | {n:,}")
            L.append(f"  {name:<20} {pname} 날짜 평균 뺌 | " + fmt_row(an, +1))
    L.append("")
    print(f"2 끝 {fmt(time.time() - t0)}", flush=True)

    # 3
    L.append("3. B 운량(전국 가중) vs 묶음 실적 비율의 가장 맞는 k: 대상일 연도 × round (ts의 시 7~19)")
    L.append("  연도 | round | 원래 k (상관) | 시각별 평균 뺀 k (상관) | 공통 표본")
    yr = pd.Series([d.year for d in P.target_date(rb.ts)], index=rb.index)
    ks = {"원래": set(), "평균 뺌": set()}
    for y in YEARS:
        for r in (10, 17):
            rows = rb[(yr == y).to_numpy()].reset_index(drop=True)
            raw, an, n = ratio_corr(rows, natB[r])
            kr, ka = best(raw, -1), best(an, -1)
            ks["원래"].add(kr)
            ks["평균 뺌"].add(ka)
            L.append(f"  {y} | {r:>5} | {kr:+d} ({raw[kr]:+.3f}) | {ka:+d} ({an[ka]:+.3f}) | {n:,}")
    L.append(f"  가장 맞는 k의 종류: 원래 {sorted(ks['원래'])}, 시각별 평균 뺌 {sorted(ks['평균 뺌'])}")
    L.append("")
    print(f"3 끝 {fmt(time.time() - t0)}", flush=True)

    # 4
    L.append("4. 대회 자료 README (OIBC_2026_DATA/handover 2/01_participant_dataset/README.md) 문구 그대로. 이 폴더의 데이터 설명 문서는 README 하나다.")
    L += readme_quotes()
    L += ["  B 예보·실측의 시각 기준(시간대, 구간 평균인지 순간값인지, 라벨이 구간 끝인지)을 따로 적은 문구는 README에 없다.", "",
          f"실행 시간 {fmt(time.time() - t0)}",
          "주의: 판정·피처 변경 근거로 쓰지 않는다. B를 이동하는 실험을 하려면 새 규칙을 결과 전에 고정해야 하고, 이 진단을 본 뒤라는 기록이 필요하다."]
    text = "\n".join(L) + "\n"
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("\n" + text, flush=True)


if __name__ == "__main__":
    main()
