"""D2 시각 정렬 진단 (2026-11-07, 사용자 지시, 판정에 쓰지 않음, 학습 없음). experiment_log에 쓰지 않는다.

    python src/diag_1107_align.py

실적 비율: 묶음(mirror) 합산 실적 ÷ 같은 행들의 청천 기준 발전량 Σ 설비용량 × d, d = max(ghi_cs/1000, 0.05) (pipeline.cs_denom과 같은 식).
  실적은 data/processed/generation.parquet, exclude 행은 뺀다. ghi_cs는 태양 위치 수식(pipeline.ghi_clear_hourly)이다.
비교 값 (모두 round 17 = D-1 17:00 발행, 또는 GFS D-1 00 UTC 실행):
  (a) A·B 운량 전국 가중 평균: cv3_bc.fc_cloud_nat와 같은 가중(그 관측소를 쓰는 발전소 설비용량 합, sites.csv 정적 값)을 시각 단위로 적용.
      fc_cloud_nat는 대상일 11~15시 평균이고 round 10으로 빈칸을 채우지만, 여기서는 시각마다, round 17만 쓴다(빈 관측소는 그 시각 평균에서 뺀다).
      예보는 data/processed/forecast_w{a,b}_train.parquet (모델 입력과 같은 정리본).
  (b) gfs_kt: gfs_features.gfs_columns (ts 6~20만 값이 있음).
이동 k ∈ {−2, −1, 0, +1, +2}시간: 실적 ts와 비교 값 ts + k를 짝짓는다 (k = +1이면 1시간 뒤 시각의 예보 값과 짝).
상관 = (묶음, ts) 행을 모은 Pearson 상관, ts의 시 7~19, fold3 검증 구간과 fold3 학습 구간(ts < fold3 시작) 각각.
  기본 표본은 다섯 이동값이 모두 있는 공통 행이다. gfs_kt는 ts 6~20 밖이 NaN이라 ts 7(k=−2)·19(k=+2)가 공통 표본에서 빠지므로 이동값마다 따로 잰 값도 함께 낸다.
  운량은 음의 상관이라 "가장 맞는 이동" = 상관이 가장 작은(가장 음의) k, gfs_kt는 상관이 가장 큰 k다.
지점별: A 관측소마다 그 관측소를 쓰는 발전소(sites.wa_station)의 실적 비율과 그 관측소 운량, B도 같은 방식. 가장 맞는 이동 k별 관측소 개수만 낸다.
  공통 표본 200행 미만이거나 분산이 0이면 "표본 부족"으로 센다.
참고 (지시 밖, 2026-11-07 첫 실행 결과를 본 뒤 추가): 같은 공통 표본에서 (묶음 또는 관측소, 실적 ts의 시)별 평균을 두 값 모두에서 뺀 상관.
  하루 안의 시각 패턴(아침·저녁의 실적 비율 차이, 예보 운량의 하루 변화)이 이동 비교에 섞였는지 보기 위한 것이다.
출력: outputs/diag_1107_align.txt (집계만, 원본 행 없음)
"""
from __future__ import annotations
import datetime, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import fmt
from gfs_features import MANIFEST_SHA256, gfs_columns, load_table, manifest_sha

SHIFTS = [-2, -1, 0, 1, 2]
HOURS = list(range(7, 20))
MIN_N = 200
OUT = f"{OUTD}/diag_1107_align.txt"


def actual_rows(sites: pd.DataFrame, mirror: pd.Series) -> pd.DataFrame:
    """발전소 행 (ts 7~19, exclude 제외) + 청천 기준 발전량 cs = cap × d."""
    g = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "energy", "exclude"])
    g["ts"] = g.ts.dt.as_unit("us")
    g = g[~g.exclude & g.ts.dt.hour.isin(HOURS)].drop(columns="exclude").reset_index(drop=True)
    g = g.merge(sites[["site_id", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]], on="site_id", how="left")
    if g[["capacity_kw", "lat", "lon", "wa_station", "wb_station"]].isna().any().any():
        sys.exit("[중단] sites.csv에 없는 발전소 행이 있음")
    ghi = P.ghi_clear_hourly(pd.DatetimeIndex(g.ts), g.lat.to_numpy(), g.lon.to_numpy()).astype("float64")
    g["cs"] = g.capacity_kw.to_numpy() * np.maximum(ghi / 1000.0, P.CS_FLOOR)
    g["group"] = g.site_id.map(mirror)
    if g.group.isna().any():
        sys.exit("[중단] mirror 구성에 없는 발전소 행이 있음")
    return g


def ratio(g: pd.DataFrame, key: str) -> pd.DataFrame:
    """key(묶음 또는 관측소)·ts별 Σ energy ÷ Σ cs."""
    r = g.groupby([key, "ts"], as_index=False).agg(e=("energy", "sum"), cs=("cs", "sum"))
    r["ratio"] = r.e / r.cs
    return r[[key, "ts", "ratio"]]


def station_cloud(kind: str) -> pd.DataFrame:
    """관측소·ts별 round 17 운량 (중복 키는 평균, 개수는 보고)."""
    st, col = f"w{kind}_station", f"w{kind}_cloud"
    f = pd.read_parquet(f"{P.PROC}/forecast_w{kind}_train.parquet", columns=[st, "round", "ts", col])
    f = f[f["round"] == 17]
    dup = int(f.duplicated([st, "ts"]).sum())
    f = f.groupby([st, "ts"], as_index=False)[col].mean()
    f["ts"] = f.ts.dt.as_unit("us")
    return f.rename(columns={col: "cloud"}), dup


def national_cloud(f: pd.DataFrame, st: str, w: pd.Series) -> pd.Series:
    """시각별 관측소 운량의 설비용량 가중 평균 (fc_cloud_nat와 같은 가중, 빈 관측소는 뺀다)."""
    x = f[f[st].isin(w.index)].dropna(subset=["cloud"]).copy()
    x["w"] = x[st].map(w).to_numpy(dtype="float64")
    s = x.assign(v=x.cloud * x.w).groupby("ts")[["v", "w"]].sum()
    return s.v / s.w


def shifted(series: pd.Series, ts: pd.Series, k: int) -> np.ndarray:
    return series.reindex(pd.DatetimeIndex(ts) + pd.Timedelta(hours=k)).to_numpy(dtype="float64")


def corr_table(rows: pd.DataFrame, series: pd.Series) -> tuple[dict, int, dict, dict]:
    """반환 ({k: 공통 표본 상관}, 공통 표본 n, {k: 이동값별 표본 상관}, {k: 이동값별 n})."""
    y = rows.ratio.to_numpy(dtype="float64")
    X = {k: shifted(series, rows.ts, k) for k in SHIFTS}
    ok = np.isfinite(y) & np.all([np.isfinite(X[k]) for k in SHIFTS], axis=0)
    common = {k: float(np.corrcoef(y[ok], X[k][ok])[0, 1]) for k in SHIFTS}
    each, ns = {}, {}
    for k in SHIFTS:
        m = np.isfinite(y) & np.isfinite(X[k])
        each[k], ns[k] = float(np.corrcoef(y[m], X[k][m])[0, 1]), int(m.sum())
    return common, int(ok.sum()), each, ns


def corr_anom(rows: pd.DataFrame, series: pd.Series, key: str = "group") -> tuple[dict, int]:
    """참고: 공통 표본에서 (key, 실적 ts의 시)별 평균을 두 값 모두에서 뺀 뒤의 상관. 하루 안의 시각 패턴을 빼고 날마다의 차이만 본다."""
    y = rows.ratio.to_numpy(dtype="float64")
    X = {k: shifted(series, rows.ts, k) for k in SHIFTS}
    ok = np.isfinite(y) & np.all([np.isfinite(X[k]) for k in SHIFTS], axis=0)
    cell = pd.MultiIndex.from_arrays([rows[key].to_numpy()[ok], rows.ts.dt.hour.to_numpy()[ok]])

    def anom(v):
        s = pd.Series(v[ok], index=cell)
        return (s - s.groupby(level=[0, 1]).transform("mean")).to_numpy()
    ya = anom(y)
    return {k: float(np.corrcoef(ya, anom(X[k]))[0, 1]) for k in SHIFTS}, int(ok.sum())


def best(c: dict, sign: int) -> int:
    """sign = −1이면 가장 작은 상관, +1이면 가장 큰 상관의 k."""
    return max(SHIFTS, key=lambda k: sign * c[k])


def station_best(g: pd.DataFrame, f: pd.DataFrame, st: str, period) -> tuple[dict, dict, int, int]:
    """관측소마다 공통 표본 상관이 가장 작은 k. 반환 ({k: 개수}, {k: 개수, 시각별 평균 뺀 참고}, 표본 부족 개수, 관측소 수)."""
    r = ratio(g[period(g.ts)], st)
    counts, counts_a, short = {k: 0 for k in SHIFTS}, {k: 0 for k in SHIFTS}, 0
    stations = sorted(g[st].unique())
    for s in stations:
        rs = r[r[st] == s].reset_index(drop=True)
        cl = f[f[st] == s].set_index("ts").cloud
        y = rs.ratio.to_numpy(dtype="float64")
        X = {k: shifted(cl, rs.ts, k) for k in SHIFTS}
        ok = np.isfinite(y) & np.all([np.isfinite(X[k]) for k in SHIFTS], axis=0) if len(y) else np.zeros(0, bool)
        if ok.sum() < MIN_N or np.std(y[ok]) == 0 or any(np.std(X[k][ok]) == 0 for k in SHIFTS):
            short += 1
            continue
        c = {k: float(np.corrcoef(y[ok], X[k][ok])[0, 1]) for k in SHIFTS}
        counts[best(c, -1)] += 1
        ca, _ = corr_anom(rs, cl, key=st)
        if all(np.isfinite(list(ca.values()))):
            counts_a[best(ca, -1)] += 1
    return counts, counts_a, short, len(stations)


def main() -> None:
    t0 = time.time()
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit("[중단] GFS manifest.csv SHA256이 다름")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    _, start, end = next(x for x in FOLDS if x[0] == "fold3")
    periods = {"fold3 검증": lambda t: (t >= start) & (t <= end), "fold3 학습": lambda t: t < start}

    g = actual_rows(sites, mirror)
    print(f"실적 행 {len(g):,}개 (ts 7~19, exclude 제외) {fmt(time.time() - t0)}", flush=True)
    fa, dup_a = station_cloud("a")
    fb, dup_b = station_cloud("b")
    wA = sites.groupby("wa_station").capacity_kw.sum()
    wB = sites.groupby("wb_station").capacity_kw.sum()
    natA, natB = national_cloud(fa, "wa_station", wA), national_cloud(fb, "wb_station", wB)
    u = pd.DatetimeIndex(g.ts.unique())
    ts_all = u
    for k in SHIFTS:
        ts_all = ts_all.union(u + pd.Timedelta(hours=k))
    kt =pd.Series(gfs_columns(ts_all, load_table())["gfs_kt"].astype("float64"), index=ts_all)
    print(f"비교 값 준비 {fmt(time.time() - t0)}", flush=True)

    rb = ratio(g, "group")
    L = [f"D2 시각 정렬 진단 ({datetime.datetime.now():%Y-%m-%d %H:%M}, 판정에 쓰지 않음, 학습 없음, experiment_log 기록 없음)",
         "실적 비율 = mirror 묶음 Σ실적 ÷ Σ(설비용량 × max(ghi_cs/1000, 0.05)), exclude 행 제외. 상관은 (묶음, ts) 행을 모은 Pearson, ts의 시 7~19.",
         "이동 k: 실적 ts ↔ 비교 값 ts + k (k = +1이면 1시간 뒤 시각의 값과 짝). 운량은 가장 음의 상관, gfs_kt는 가장 큰 상관을 '가장 맞는 k'로 본다.",
         f"운량은 round 17만, 관측소 가중 = 그 관측소를 쓰는 발전소 설비용량 합(cv3_bc.fc_cloud_nat와 같은 가중을 시각 단위로). 중복 키 A {dup_a}개·B {dup_b}개(평균).",
         f"관측소 수: A {sites.wa_station.nunique()}개, B {sites.wb_station.nunique()}개. fold3 검증 {start:%Y-%m-%d %H:%M} ~ {end:%Y-%m-%d %H:%M}, 학습 = 그 전.",
         ""]
    for pname, per in periods.items():
        rows = rb[per(rb.ts)].reset_index(drop=True)
        L.append(f"[{pname}] (묶음, ts) 행 {len(rows):,}개")
        L.append("  비교 값        | " + " | ".join(f"k={k:+d}" for k in SHIFTS) + " | 가장 맞는 k | 표본")
        for name, ser, sign in (("A 운량 전국", natA, -1), ("B 운량 전국", natB, -1), ("gfs_kt", kt, +1)):
            c, n, each, ns = corr_table(rows, ser)
            L.append(f"  {name:<12} | " + " | ".join(f"{c[k]:+.3f}" for k in SHIFTS) + f" | {best(c, sign):+d}          | 공통 {n:,}행")
            if name == "gfs_kt":
                L.append(f"  {'(이동값별 표본)':<10} | " + " | ".join(f"{each[k]:+.3f}" for k in SHIFTS) + f" | {best(each, sign):+d}          | "
                         + ", ".join(f"{k:+d}: {ns[k]:,}" for k in SHIFTS))
            per_g = []
            for grp in sorted(rows.group.unique()):
                cg, _, _, _ = corr_table(rows[rows.group == grp].reset_index(drop=True), ser)
                per_g.append(f"{grp} {best(cg, sign):+d}")
            L.append(f"  {'':<12}   묶음별 가장 맞는 k: " + ", ".join(per_g))
            ca, na = corr_anom(rows, ser)
            L.append(f"  {'(참고) 시각별 평균 뺀 상관':<12} | " + " | ".join(f"{ca[k]:+.3f}" for k in SHIFTS) + f" | {best(ca, sign):+d}          | 공통 {na:,}행")
        L.append("")
    L.append("지점별 가장 맞는 이동 k (관측소 개수, 공통 표본 상관이 가장 음인 k). 괄호 안은 참고: (관측소, 시)별 평균을 뺀 상관 기준")
    L.append("  구간        | 예보 | " + " | ".join(f"k={k:+d}" for k in SHIFTS) + " | 표본 부족 | 관측소 수")
    for pname, per in periods.items():
        for kind, f, st in (("A", fa, "wa_station"), ("B", fb, "wb_station")):
            counts, counts_a, short, n = station_best(g, f, st, per)
            L.append(f"  {pname:<10} | {kind}    | " + " | ".join(f"{counts[k]:>3}({counts_a[k]:>2})" for k in SHIFTS) + f" | {short:>9} | {n}")
    L += ["", f"실행 시간 {fmt(time.time() - t0)}",
          "주의: 상관은 날씨의 날마다 차이가 대부분이라 이동 k 사이 차이가 작을 수 있다. 판정·피처 변경 근거로 쓰지 않는다."]
    text = "\n".join(L) + "\n"
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("\n" + text, flush=True)


if __name__ == "__main__":
    main()
