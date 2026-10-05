"""제출 파일 검사.

    python src/check_submission.py outputs/submissions/<name>

검사: composition.csv (헤더 포함 254행, 253곳 전부 1회씩, G1/G2, 각 묶음 ≥ 20,000 kW)
      forecast.csv    (헤더 포함 17,521행, 결측·음수·비유한값 없음, 타임존 있는 ts,
                       G1·G2 각각 채점 시각 8,760개와 정확히 일치, 중복 없음)
채점 시각은 2025-06-01 01:00 ~ 2026-06-01 00:00 KST 매시로 생성한다.
교차 확인용으로 data/raw/smp.csv 의 ts 열'만' 읽는다 (SMP 값은 읽지 않음).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
MIN_CAP_KW = 20_000
GROUPS = {"G1", "G2"}


def expected_ts() -> pd.DatetimeIndex:
    return pd.date_range("2025-06-01 01:00", "2026-06-01 00:00", freq="h", tz="Asia/Seoul")


def check(sub_dir: str) -> list[str]:
    errs: list[str] = []
    sites = pd.read_csv(f"{RAW}/sites.csv")

    # ---- composition.csv
    cp = os.path.join(sub_dir, "composition.csv")
    with open(cp, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    if n_lines != 254:
        errs.append(f"composition.csv 행 수 {n_lines} (기대 254, 헤더 포함)")
    c = pd.read_csv(cp)
    if list(c.columns) != ["site_id", "group"]:
        errs.append(f"composition.csv 열 {list(c.columns)} (기대 ['site_id', 'group'])")
    else:
        if c.isna().any().any():
            errs.append("composition.csv 결측 있음")
        if c.site_id.duplicated().any():
            errs.append(f"site_id 중복 {c.site_id[c.site_id.duplicated()].tolist()[:5]}")
        miss = set(sites.site_id) - set(c.site_id)
        extra = set(c.site_id) - set(sites.site_id)
        if miss:
            errs.append(f"배정 누락 발전소 {len(miss)}곳: {sorted(miss)[:5]}")
        if extra:
            errs.append(f"sites.csv에 없는 site_id {len(extra)}개: {sorted(extra)[:5]}")
        if not set(c.group) <= GROUPS:
            errs.append(f"잘못된 group 값 {set(c.group) - GROUPS}")
        cap = c.merge(sites[["site_id", "capacity_kw"]], on="site_id").groupby("group").capacity_kw.sum()
        for g in sorted(GROUPS):
            v = float(cap.get(g, 0.0))
            if v < MIN_CAP_KW:
                errs.append(f"{g} 설비용량 {v:,.1f} kW < {MIN_CAP_KW:,} kW")
        print("묶음 설비용량(kW):", {g: round(float(cap.get(g, 0)), 1) for g in sorted(GROUPS)},
              "| 발전소 수:", c.group.value_counts().sort_index().to_dict())

    # ---- forecast.csv
    fp = os.path.join(sub_dir, "forecast.csv")
    with open(fp, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    if n_lines != 17_521:
        errs.append(f"forecast.csv 행 수 {n_lines} (기대 17,521, 헤더 포함)")
    fc = pd.read_csv(fp, dtype={"ts": str})
    if list(fc.columns) != ["group", "ts", "forecast_kwh"]:
        errs.append(f"forecast.csv 열 {list(fc.columns)} (기대 ['group', 'ts', 'forecast_kwh'])")
        return errs
    if fc.isna().any().any():
        errs.append(f"forecast.csv 결측 {int(fc.isna().sum().sum())}개")
    v = pd.to_numeric(fc.forecast_kwh, errors="coerce")
    if v.isna().any() or not np.isfinite(v).all():
        errs.append("forecast_kwh 숫자 아님/비유한값 있음")
    if (v < 0).any():
        errs.append(f"forecast_kwh 음수 {int((v < 0).sum())}개")
    if not fc.ts.str.contains(r"[+-]\d{2}:\d{2}$", regex=True).all():
        errs.append("ts에 타임존 표기 없음 (예: 2025-06-01 01:00:00+09:00)")
    if not set(fc.group) <= GROUPS or set(fc.group) != GROUPS:
        errs.append(f"group 값 {sorted(set(fc.group))} (기대 G1, G2)")
    ts = pd.to_datetime(fc.ts, errors="coerce")
    if ts.isna().any():
        errs.append("ts 파싱 실패 행 있음")
    else:
        fc["t"] = ts.dt.tz_convert("Asia/Seoul")
        if fc.duplicated(["group", "t"]).any():
            errs.append(f"(group, ts) 중복 {int(fc.duplicated(['group', 't']).sum())}개")
        exp = expected_ts()
        for g in sorted(GROUPS):
            got = pd.DatetimeIndex(fc.loc[fc.group == g, "t"])
            if len(got.difference(exp)) or len(exp.difference(got)):
                errs.append(f"{g} 시각 불일치: 누락 {len(exp.difference(got))}, 초과 {len(got.difference(exp))}")
    # 채점 시각 교차 확인 (ts 열만)
    smp_ts = pd.to_datetime(pd.read_csv(f"{RAW}/smp.csv", usecols=["ts"]).ts).dt.tz_convert("Asia/Seoul")
    if not pd.DatetimeIndex(smp_ts).equals(expected_ts()):
        errs.append("내부 기대 시각과 smp.csv 의 ts 목록이 다름 (검사 기준 재확인 필요)")
    print("예측 합계(MWh):", (pd.to_numeric(fc.forecast_kwh, errors="coerce")
                             .groupby(fc.group).sum() / 1e3).round(1).to_dict())
    return errs


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    errs = check(sys.argv[1])
    if errs:
        print("[FAIL] 검사 실패")
        for e in errs:
            print("  -", e)
        return 1
    print("[OK] 검사 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
