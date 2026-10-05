"""평가 구간 예보의 분포 변화 점검 (보고 전용, 데이터 수정 없음).

    python src/check_drift.py

raw 예보(A·B 모든 변수, round 10·17)를 대상일 단위 일평균으로 만든 뒤 두 가지를 본다.

1) 관측소별 계단형 변화 (기압 정의 변경 같은 것)
   - 같은 날 전 관측소 중앙값을 빼서 날씨 변동을 제거한 '관측소 편차'를 만든다.
   - 기준 = 학습 구간 마지막 1년(2024-06~2025-05)의 편차 중앙값, 척도 = 그 기간 7일 이동중앙값의 MAD.
   - 평가 구간 7일 이동중앙값이 기준에서 |z| > Z_TH 이고 그 상태가 MIN_RUN일 이상 이어지면 표시.
   - 시작일이 비슷한 관측소들을 묶어 (변수, round, 시작일, 관측소 수, 변화 폭)으로 보고.
2) 전체(관측소 공통) 변화 — 모든 관측소가 함께 바뀌면 1)로는 안 보이므로
   - 월별 전 관측소 평균·표준편차·0 비율·고유값 수를, 학습 구간 같은 달(연도별 값)의 범위와 비교.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import RAW

BASE_FROM, BASE_TO = pd.Timestamp("2024-06-01").date(), pd.Timestamp("2025-05-31").date()
Z_TH = 6.0
MIN_RUN = 14
ONSET_TOL_DAYS = 5
PROVIDERS = [("wa", "wa_station"), ("wb", "wb_station")]


def daily(prov: str, st: str) -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f"{RAW}/{p}/forecast_{prov}.parquet").assign(part=p)
                   for p in ("train", "test")], ignore_index=True)
    d = d[d.ts.dt.minute == 0]
    d["d"] = (d.ts - pd.Timedelta(hours=1)).dt.date
    vars_ = [c for c in d.columns if c.startswith(prov + "_") and c != st]
    return d, vars_


def runs(mask: np.ndarray):
    """True 연속 구간 (시작, 끝) 인덱스."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1)); start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def station_steps(d: pd.DataFrame, st: str, var: str, r: int, test_start) -> list[dict]:
    x = d[d["round"] == r].groupby([st, "d"])[var].mean().unstack(st).sort_index()
    if x.notna().sum().sum() == 0:
        return []
    dev = x.sub(x.median(axis=1), axis=0)
    roll = dev.rolling(7, center=True, min_periods=4).median()
    idx = pd.Index(x.index)
    base_m = (idx >= BASE_FROM) & (idx <= BASE_TO)
    base = dev[base_m].median()
    mad = (roll[base_m] - base).abs().median() * 1.4826
    floor = max(float(x.stack().std()) * 0.02, 1e-6)        # 변화가 거의 없는 변수의 과민 반응 방지
    scale = mad.clip(lower=floor)
    test_m = idx >= test_start
    z = (roll[test_m] - base) / scale
    out = []
    for s in z.columns:
        zz = z[s].to_numpy()
        for a, b in runs(np.abs(np.nan_to_num(zz)) > Z_TH):
            if b - a + 1 >= MIN_RUN:
                seg = dev[test_m][s].iloc[a:b + 1]
                out.append({"var": var, "round": r, "station": s, "onset": z.index[a],
                            "days": b - a + 1, "shift": float(seg.median() - base[s]),
                            "z_med": float(np.median(zz[a:b + 1]))})
                break                                       # 관측소당 첫 지속 구간만
    return out


def cluster(steps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (var, r), g in steps.groupby(["var", "round"]):
        g = g.sort_values("onset")
        cur = [g.iloc[0]]
        for _, row in g.iloc[1:].iterrows():
            if (row.onset - cur[-1].onset).days <= ONSET_TOL_DAYS:
                cur.append(row)
            else:
                rows.append(cur); cur = [row]
        rows.append(cur)
    out = []
    for c in rows:
        c = pd.DataFrame(c)
        out.append({"변수": c["var"].iloc[0], "round": int(c["round"].iloc[0]),
                    "시작일": min(c.onset), "관측소 수": len(c),
                    "변화폭 중앙값": round(c["shift"].median(), 2),
                    "변화폭 범위": f"{c['shift'].min():.2f} ~ {c['shift'].max():.2f}",
                    "지속일 중앙값": int(c.days.median()),
                    "관측소": ",".join(sorted(c.station))[:60]})
    return pd.DataFrame(out).sort_values(["시작일", "변수", "round"])


def fleet_monthly(d: pd.DataFrame, var: str, r: int) -> pd.DataFrame:
    """월별 전체 통계를 학습 구간 같은 달(연도별)과 비교."""
    x = d[d["round"] == r][["ts", "part", var]].dropna()
    x["ym"] = x.ts.dt.strftime("%Y-%m")
    x["mon"] = x.ts.dt.month
    g = x.groupby(["part", "ym", "mon"])[var].agg(
        mean="mean", std="std", zero=lambda v: (v == 0).mean(), nuniq="nunique").reset_index()
    tr, te = g[g.part == "train"], g[g.part == "test"]
    out = []
    for _, row in te.iterrows():
        ref = tr[tr.mon == row.mon]
        if len(ref) < 2:
            continue
        flags = []
        for k in ("mean", "std", "zero"):
            lo, hi = ref[k].min(), ref[k].max()
            span = max(hi - lo, abs(ref[k].mean()) * 0.05, 1e-6)
            if row[k] < lo - span or row[k] > hi + span:   # 학습 연도 범위를 그 폭만큼 넘으면 표시
                flags.append(f"{k} {row[k]:.3g} (학습 {lo:.3g}~{hi:.3g})")
        if row.nuniq < 0.5 * ref.nuniq.min():
            flags.append(f"고유값 {int(row.nuniq)} (학습 최소 {int(ref.nuniq.min())})")
        if flags:
            out.append({"변수": var, "round": r, "월": row.ym, "내용": "; ".join(flags)})
    return pd.DataFrame(out)


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    test_start = pd.Timestamp("2025-06-01").date()
    all_steps, all_fleet = [], []
    for prov, st in PROVIDERS:
        d, vars_ = daily(prov, st)
        print(f"[{prov}] 변수 {len(vars_)}개: {vars_}", flush=True)
        for v in vars_:
            for r in (10, 17):
                all_steps += station_steps(d, st, v, r, test_start)
                f = fleet_monthly(d, v, r)
                if len(f):
                    all_fleet.append(f)
    steps = pd.DataFrame(all_steps)
    print(f"\n=== 1) 관측소별 계단형 변화 (|z|>{Z_TH}, {MIN_RUN}일 이상 지속) ===")
    if len(steps):
        print(cluster(steps).to_string(index=False))
    else:
        print("없음")
    print("\n=== 2) 전체(관측소 공통) 월별 통계 이탈 (학습 구간 같은 달 범위 대비) ===")
    if all_fleet:
        print(pd.concat(all_fleet).to_string(index=False))
    else:
        print("없음")


if __name__ == "__main__":
    main()
