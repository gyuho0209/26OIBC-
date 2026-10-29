"""진단 (학습 없음, 읽기 전용, 모델 예측 미사용): [STATUS] 학습 끝 시점 발전소 상태. 기준: 2026-10-29 실행 전 고정 (사용자 지시).

    python src/preprocess.py          # 선행: data/processed/generation.parquet (음수 energy 0 처리)
    python src/diag_site_status.py

학습 실적은 대상일 2025-05-30까지만 쓴다. 대상일 = ts − 1시간의 날짜 (pipeline.target_date와 같은 정의).
하루 낮 발전량(kWh/kW) = 그 대상일 행 중 태양고도(features.solar, 구간 중앙) > 0인 행의 energy 합 ÷ sites.csv capacity_kw.
  그날 행이 있으면 값이 있다 (낮 행이 없으면 0).
다른 발전소 중앙값 = 같은 대상일에 행이 있는 다른 발전소(자기 제외)의 하루 낮 발전량 중앙값. 다른 발전소가 없으면 판단 불가.
날 상태 (발전소별, 첫 행의 대상일 ~ 2025-05-30):
  고장 F = 그날 행이 없음(첫 행 이후), 또는 낮 발전량 < 0.02 이고 다른 발전소 중앙값 ≥ 1.0
  정상 N = 행이 있고, 다른 발전소 중앙값 ≥ 1.0 이고, 낮 발전량 ≥ 0.02
  보류 U = 행이 있고, 다른 발전소 중앙값 < 1.0 (또는 판단 불가). 고장일로 세지 않고 고장 구간도 끊지 않는다.
고장 구간 = F로 시작해 N이 나오기 전까지 (사이의 U 포함). 시작 = 첫 F, 끝 = 마지막 F.
  N 없이 2025-05-30에 이르면 "2025-05-30에 걸친"(끝나지 않은) 구간이고, 끝 = 2025-05-30.
  구간 길이 = 끝 − 시작 + 1 (달력 일수, 사이의 U 포함).
보고: (a) 2025-05-30에 걸친 14일 이상 구간이 있는 발전소 수·설비용량 합·구간 길이(최소·중앙값·최대)
      (b) 대상일 2025-05-01~05-30에 행이 하나도 없는 발전소 수·설비용량 합
      (c) 첫 행의 대상일이 2025-01-01 이후(그날 포함)인 발전소 수·설비용량 합
      (d) 학습 구간의 14일 이상 구간 중 30·90·180일 이상인 비율 (끝나지 않은 구간 포함, 수는 따로)
      (참고, 판정에 안 씀) 2025-05-30에 걸친 구간을 길이와 무관하게 센 발전소 수·설비용량 합·최대 길이
판정: (a)·(b)가 모두 0이면 "해당 없음". 아니면 결과만 보고하고 멈춘다.
출력은 집계만. 발전소·날짜 목록은 data/processed/diag_site_status_{sites,runs}.csv에만 저장 (대화·outputs에 내지 않음).
결과: outputs/diag_site_status.csv (집계). experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import features as FT
from validate import OUTD

END = pd.Timestamp("2025-05-30")
MAY = (pd.Timestamp("2025-05-01"), END)
NEW = pd.Timestamp("2025-01-01")
LOW, MED = 0.02, 1.0                                 # kWh/kW: 자기 낮 발전량 기준, 다른 발전소 중앙값 기준
MIN_LEN, LONG = 14, (30, 90, 180)
F_, N_, U_, PRE = 2, 1, 0, -1                        # 날 상태 코드 (PRE = 첫 행 전)
OUT = f"{OUTD}/diag_site_status.csv"
OUT_SITES, OUT_RUNS = f"{P.PROC}/diag_site_status_sites.csv", f"{P.PROC}/diag_site_status_runs.csv"


def daily_yield(sites: pd.DataFrame) -> pd.DataFrame:
    """발전소 × 대상일 낮 발전량 (kWh/kW). 열 = 데이터 첫 대상일 ~ END 달력 날짜, 그날 행이 없으면 NaN."""
    g = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "energy"])
    g["d"] = (g.ts - pd.Timedelta(hours=1)).dt.tz_localize(None).dt.normalize().dt.as_unit("ns")
    g = g[g.d <= END].reset_index(drop=True)
    s = sites.set_index("site_id")
    elev, _, _ = FT.solar(pd.DatetimeIndex(g.ts), g.site_id.map(s.lat).to_numpy(), g.site_id.map(s.lon).to_numpy())
    e = pd.Series(np.where(elev > 0, g.energy.to_numpy(), 0.0)).groupby([g.site_id.to_numpy(), g.d.to_numpy()]).sum()
    y = (e / e.index.get_level_values(0).map(s.capacity_kw).to_numpy()).unstack()
    return y.reindex(columns=pd.date_range(g.d.min(), END, freq="D"))


def others_median(Y: np.ndarray) -> np.ndarray:
    """같은 날 행이 있는 다른 발전소(자기 제외)의 낮 발전량 중앙값. 다른 발전소가 없으면 NaN."""
    M = np.full(Y.shape, np.nan)
    for j in range(Y.shape[1]):
        have = ~np.isnan(Y[:, j])
        v = Y[have, j]
        n = len(v)
        if n >= 2:
            M[have, j] = np.median(np.broadcast_to(v, (n, n))[~np.eye(n, dtype=bool)].reshape(n, n - 1), axis=1)
        if n >= 1:
            M[~have, j] = np.median(v)              # 행 없는 발전소: 행이 있는 발전소 모두가 '다른 발전소'
    return M


def day_status(Y: np.ndarray, M: np.ndarray, first: np.ndarray) -> np.ndarray:
    """날 상태 F/N/U (첫 행 전은 PRE). 행 없음 = F, 다른 발전소 중앙값 < MED 또는 NaN = U."""
    have, ok = ~np.isnan(Y), M >= MED
    S = np.full(Y.shape, U_, dtype=np.int8)
    S[have & ok & (Y < LOW)] = F_
    S[have & ok & (Y >= LOW)] = N_
    S[~have] = F_
    S[np.arange(Y.shape[1])[None, :] < first[:, None]] = PRE
    return S


def runs(st: np.ndarray, own: np.ndarray) -> list[dict]:
    """한 발전소 날 상태 → 고장 구간 [시작, 끝, 길이, F일, U일, U일 중 자기 낮 발전량 ≥ LOW인 날, 끝나지 않음]."""
    seg, start, last_f = [], None, None
    for t, s in enumerate(st):
        if s == F_:
            start = t if start is None else start
            last_f = t
        elif s == N_ and start is not None:
            seg.append((start, last_f, False))
            start = None
    if start is not None:
        seg.append((start, len(st) - 1, True))       # N 없이 END까지 → 끝 = END
    out = []
    for a, b, op in seg:
        x, o = st[a:b + 1], own[a:b + 1]
        out.append({"start": a, "end": b, "len": b - a + 1, "n_F": int((x == F_).sum()), "n_U": int((x == U_).sum()),
                    "n_U_gen": int(((x == U_) & (o >= LOW)).sum()), "open": op})
    return out


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 200)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    yd = daily_yield(sites)
    days, ids = yd.columns, yd.index
    Y = yd.to_numpy(dtype=float)
    have = ~np.isnan(Y)
    first = have.argmax(axis=1)
    assert have.any(axis=1).all(), "학습 구간에 행이 없는 발전소"
    M = others_median(Y)
    S = day_status(Y, M, first)
    print(f"발전소 {len(ids)}곳 (설비용량 {cap[ids].sum():,.1f} kW), 대상일 {days[0].date()} ~ {days[-1].date()} "
          f"({len(days)}일) | {time.time() - t0:.0f}초", flush=True)

    R = []
    for i, sid in enumerate(ids):
        for r in runs(S[i, first[i]:], Y[i, first[i]:]):
            R.append({"site_id": sid, **r, "start": r["start"] + first[i], "end": r["end"] + first[i]})
    R = pd.DataFrame(R, columns=["site_id", "start", "end", "len", "n_F", "n_U", "n_U_gen", "open"])
    R["cap"] = R.site_id.map(cap)
    long_ = R[R.len >= MIN_LEN]
    a = long_[long_["open"]]
    may = (days >= MAY[0]) & (days <= MAY[1])
    no_may = ids[~have[:, may].any(axis=1)]
    new = ids[days[first] >= NEW]
    last_row = np.where(have, np.arange(len(days))[None, :], -1).max(axis=1)

    # ---- 저장 (목록: data/processed만)
    st_ = pd.DataFrame({"site_id": ids, "capacity_kw": cap[ids].to_numpy(), "first_day": days[first].date,
                        "last_row_day": days[last_row].date, "missing_days": (~have).sum(axis=1) - first,
                        "in_a": ids.isin(a.site_id), "in_b": ids.isin(no_may), "in_c": ids.isin(new)})
    st_.to_csv(OUT_SITES, index=False, encoding="utf-8-sig")
    long_.assign(start=days[long_.start.to_numpy()].date, end=days[long_.end.to_numpy()].date).to_csv(
        OUT_RUNS, index=False, encoding="utf-8-sig")

    # ---- 집계
    valid = S != PRE
    agg = []

    def add(item, key, val):
        agg.append({"항목": item, "지표": key, "값": val})

    add("범위", "발전소 수", len(ids))
    add("범위", "설비용량 합 kW", float(cap[ids].sum()))
    add("범위", "대상일 수", len(days))
    add("날 상태", "발전소-일 (첫 행 이후)", int(valid.sum()))
    for lab, c in (("고장 F", F_), ("정상 N", N_), ("보류 U", U_)):
        add("날 상태", f"{lab} 비율%", float((S[valid] == c).mean() * 100))
    add("날 상태", "행 없는 발전소-일 (첫 행 이후)", int((valid & ~have).sum()))
    add("날 상태", "행 없는 날이 있는 발전소 수", int((valid & ~have).any(axis=1).sum()))
    allmed = np.nanmedian(Y, axis=0)
    add("날 상태", "전체 발전소 중앙값 < 1.0인 날 수", int((allmed < MED).sum()))
    add("날 상태", "행 있는 발전소 1곳뿐인 날 수", int((have.sum(axis=0) == 1).sum()))
    add("(a) 2025-05-30에 걸친 14일 이상 구간", "발전소 수", int(a.site_id.nunique()))
    add("(a) 2025-05-30에 걸친 14일 이상 구간", "설비용량 합 kW", float(a.cap.sum()))
    for k, f in (("최소", np.min), ("중앙값", np.median), ("최대", np.max)):
        add("(a) 2025-05-30에 걸친 14일 이상 구간", f"구간 길이 {k} (일)", float(f(a.len)) if len(a) else np.nan)
    add("(a) 2025-05-30에 걸친 14일 이상 구간", "고장일 수 중앙값 (일)", float(a.n_F.median()) if len(a) else np.nan)
    add("(a) 2025-05-30에 걸친 14일 이상 구간", "그중 2025-05에 행 없는 발전소 수", int(a.site_id.isin(no_may).sum()))
    add("(a) 2025-05-30에 걸친 14일 이상 구간", "(해석 점검) 구간 안 U일 중 자기 낮 발전량 ≥ 0.02인 날 합", int(a.n_U_gen.sum()))
    o = R[R["open"]]
    add("(참고, 판정에 안 씀) 2025-05-30에 걸친 구간 (길이 무관)", "발전소 수", int(o.site_id.nunique()))
    add("(참고, 판정에 안 씀) 2025-05-30에 걸친 구간 (길이 무관)", "설비용량 합 kW", float(o.cap.sum()))
    add("(참고, 판정에 안 씀) 2025-05-30에 걸친 구간 (길이 무관)", "구간 길이 최대 (일)", float(o.len.max()) if len(o) else np.nan)
    add("(b) 2025-05에 행 없음", "발전소 수", len(no_may))
    add("(b) 2025-05에 행 없음", "설비용량 합 kW", float(cap[no_may].sum()))
    add("(c) 첫 행 2025-01-01 이후", "발전소 수", len(new))
    add("(c) 첫 행 2025-01-01 이후", "설비용량 합 kW", float(cap[new].sum()))
    add("(d) 14일 이상 구간", "구간 수", len(long_))
    add("(d) 14일 이상 구간", "발전소 수", int(long_.site_id.nunique()))
    add("(d) 14일 이상 구간", "끝나지 않은 구간 수", int(long_["open"].sum()))
    for L in LONG:
        n = int((long_.len >= L).sum())
        add("(d) 14일 이상 구간", f"{L}일 이상 구간 수", n)
        add("(d) 14일 이상 구간", f"{L}일 이상 비율%", n / len(long_) * 100 if len(long_) else np.nan)
    add("(d) 14일 이상 구간", "구간 길이 중앙값 (일)", float(long_.len.median()) if len(long_) else np.nan)
    add("(d) 14일 이상 구간", "(해석 점검) 자기 낮 발전량 ≥ 0.02인 U일이 있는 구간 수", int((long_.n_U_gen > 0).sum()))
    D = pd.DataFrame(agg)
    D.to_csv(OUT, index=False, encoding="utf-8-sig")
    t = D.copy()
    t["값"] = t["값"].map(lambda v: "—" if pd.isna(v) else (f"{int(v):,}" if float(v).is_integer() else f"{v:,.2f}"))
    print("\n=== [STATUS] 집계 ===\n" + t.set_index(["항목", "지표"]).to_string())

    na, nb = int(a.site_id.nunique()), len(no_may)
    verdict = "해당 없음" if na == 0 and nb == 0 else "해당 있음 → 결과만 보고하고 멈춤"
    print(f"\n판정: (a) {na}곳, (b) {nb}곳 → {verdict}")
    print(f"\n저장: {OUT} (집계) | 목록: {OUT_SITES}, {OUT_RUNS} | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
