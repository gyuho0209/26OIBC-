"""제출 전 검사: 묶음 구성(validate_groups)과 제출 예측(validate_submission), 검사 후 저장(save_submission).

규칙 근거: data/raw/README.md (composition.csv 254행·253곳 전부·G1/G2·각 묶음 ≥ 20,000 kW,
          forecast.csv 17,521행·G1/G2 각 8,760시각·타임존 있는 ts·forecast_kwh ≥ 0). 정본은 문제정의서.
채점 시각은 2025-06-01 01:00 ~ 2026-06-01 00:00 KST 매시. 교차 확인용으로 data/raw/smp.csv 의 ts 열'만' 읽는다
(SMP 값은 읽지 않음 → 평가 구간 SMP를 예측·학습·후처리에 쓰지 않는다는 규칙과 무관).
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
MIN_CAP_KW = 20_000
GROUPS = ("G1", "G2")
N_TS = 8_760
# 묶음 시간당 예측 상한 (설비용량 kW × 1시간 기준 배율). 경고 배율 초과는 경고, 실패 배율 초과는 실패.
# [규정 확인 필요] 문제정의서의 무효 조건 확인 후 조정
CAP_WARN_RATIO = 1.0
CAP_FAIL_RATIO = 1.2
FAILED_NAME = "submission_FAILED.csv"


def expected_ts() -> pd.DatetimeIndex:
    return pd.date_range("2025-06-01 01:00", "2026-06-01 00:00", freq="h", tz="Asia/Seoul")


@dataclass
class Result:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    bad: list[dict] = field(default_factory=list)       # 실패한 칸: {file, row, column, value, reason}

    @property
    def ok(self) -> bool:
        return not self.errors

    def add_bad(self, file: str, rows, column: str, values, reason: str) -> None:
        rows = list(rows)
        if not rows:
            return
        self.errors.append(f"{file}: {reason} {len(rows)}행 (열 {column})")
        for r, v in zip(rows, values):
            self.bad.append({"file": file, "row": int(r), "csv_line": int(r) + 2, "column": column,
                             "value": v, "reason": reason})

    def merge(self, other: "Result") -> "Result":
        self.errors += other.errors
        self.warnings += other.warnings
        self.bad += other.bad
        return self


def validate_groups(comp: pd.DataFrame, sites: pd.DataFrame, min_kw: float = MIN_CAP_KW) -> Result:
    """composition: [site_id, group]. 253곳 전부 1회씩, G1/G2만, 각 묶음 설비용량 ≥ min_kw."""
    res, F = Result(), "composition.csv"
    if list(comp.columns) != ["site_id", "group"]:
        res.errors.append(f"{F}: 열 {list(comp.columns)} (기대 ['site_id', 'group'])")
        return res
    na = comp.isna().any(axis=1)
    res.add_bad(F, comp.index[na], "site_id/group", comp.site_id[na], "결측")
    dup = comp.site_id.duplicated(keep=False)
    res.add_bad(F, comp.index[dup], "site_id", comp.site_id[dup], "site_id 중복")
    extra = ~comp.site_id.isin(sites.site_id) & ~na
    res.add_bad(F, comp.index[extra], "site_id", comp.site_id[extra], "sites.csv에 없는 site_id")
    badg = ~comp.group.isin(GROUPS) & ~na
    res.add_bad(F, comp.index[badg], "group", comp.group[badg], "잘못된 group 값")
    miss = sorted(set(sites.site_id) - set(comp.site_id))
    if miss:
        res.errors.append(f"{F}: 배정 누락 발전소 {len(miss)}곳 {miss[:5]}")
    cap = comp.merge(sites[["site_id", "capacity_kw"]], on="site_id").groupby("group").capacity_kw.sum()
    for g in GROUPS:
        v = float(cap.get(g, 0.0))
        if v < min_kw:
            res.errors.append(f"{F}: {g} 설비용량 {v:,.1f} kW < {min_kw:,.0f} kW")
    return res


def group_capacity(comp: pd.DataFrame, sites: pd.DataFrame) -> pd.Series:
    return comp.merge(sites[["site_id", "capacity_kw"]], on="site_id").groupby("group").capacity_kw.sum()


def validate_submission(forecast: pd.DataFrame, comp: pd.DataFrame, sites: pd.DataFrame,
                        cap_warn_ratio: float = CAP_WARN_RATIO, cap_fail_ratio: float = CAP_FAIL_RATIO,
                        check_smp_ts: bool = True) -> Result:
    """forecast: 파일에 쓸 그대로의 [group, ts(문자열), forecast_kwh]. comp도 함께 검사(validate_groups)."""
    res = validate_groups(comp, sites)
    F = "forecast.csv"
    if list(forecast.columns) != ["group", "ts", "forecast_kwh"]:
        res.errors.append(f"{F}: 열 {list(forecast.columns)} (기대 ['group', 'ts', 'forecast_kwh'])")
        return res
    fc = forecast.reset_index(drop=True)
    if len(fc) != len(GROUPS) * N_TS:
        res.errors.append(f"{F}: 데이터 행 수 {len(fc):,} (기대 {len(GROUPS) * N_TS:,}, 헤더 제외)")
    for c in fc.columns:
        na = fc[c].isna()
        res.add_bad(F, fc.index[na], c, fc[c][na], "결측")
    v = pd.to_numeric(fc.forecast_kwh, errors="coerce")
    nonfin = fc.forecast_kwh.notna() & (v.isna() | ~np.isfinite(v.fillna(0)))
    res.add_bad(F, fc.index[nonfin], "forecast_kwh", fc.forecast_kwh[nonfin], "숫자 아님/비유한값")
    neg = v < 0
    res.add_bad(F, fc.index[neg], "forecast_kwh", v[neg], "음수")
    ts_s = fc.ts.astype("string")
    notz = fc.ts.notna() & ~ts_s.str.contains(r"[+-]\d{2}:\d{2}$", regex=True).fillna(False)
    res.add_bad(F, fc.index[notz], "ts", fc.ts[notz], "타임존 표기 없음")
    t = pd.to_datetime(ts_s.where(~notz), errors="coerce", utc=True).dt.tz_convert("Asia/Seoul")
    unparsed = fc.ts.notna() & ~notz & t.isna()
    res.add_bad(F, fc.index[unparsed], "ts", fc.ts[unparsed], "ts 해석 실패")
    badg = fc.group.notna() & ~fc.group.isin(GROUPS)
    res.add_bad(F, fc.index[badg], "group", fc.group[badg], "잘못된 group 값")
    if set(fc.group.dropna()) != set(GROUPS):
        res.errors.append(f"{F}: group 값 {sorted(set(fc.group.dropna()))} (기대 {list(GROUPS)})")
    ok_t = t.notna()
    dup = ok_t & pd.DataFrame({"g": fc.group, "t": t}).duplicated(keep=False)
    res.add_bad(F, fc.index[dup], "group/ts", fc.ts[dup], "(group, ts) 중복")
    exp = expected_ts()
    for g in GROUPS:
        got = pd.DatetimeIndex(t[(fc.group == g) & ok_t])
        miss, extra = exp.difference(got), got.difference(exp)
        if len(miss) or len(extra):
            res.errors.append(f"{F}: {g} 채점 시각 불일치 — 누락 {len(miss)}, 범위 밖 {len(extra)}")
        out_rows = fc.index[(fc.group == g) & ok_t & ~t.isin(exp)]
        res.add_bad(F, out_rows, "ts", fc.ts[out_rows], "채점 시각 범위 밖")
    # 용량 검사: 묶음 시간당 예측 kWh vs 묶음 설비용량 kW × 1시간
    # [규정 확인 필요] 문제정의서의 무효 조건 확인 후 조정 (cap_warn_ratio, cap_fail_ratio)
    if not validate_groups(comp, sites).errors:
        cap = fc.group.map(group_capacity(comp, sites))
        over_w = v > cap * cap_warn_ratio
        over_f = v > cap * cap_fail_ratio
        if over_w.any():
            res.warnings.append(f"{F}: 설비용량 × {cap_warn_ratio:g} 초과 {int(over_w.sum())}행 "
                                f"(최대 {float((v / cap)[over_w].max()):.3f}배)")
        res.add_bad(F, fc.index[over_f], "forecast_kwh", v[over_f], f"설비용량 × {cap_fail_ratio:g} 초과")
    if check_smp_ts:
        smp_ts = pd.to_datetime(pd.read_csv(f"{RAW}/smp.csv", usecols=["ts"]).ts).dt.tz_convert("Asia/Seoul")
        if not pd.DatetimeIndex(smp_ts).equals(exp):
            res.errors.append("내부 기대 시각과 smp.csv 의 ts 목록이 다름 (검사 기준 재확인 필요)")
    return res


def print_result(res: Result, title: str, max_rows: int = 20) -> None:
    print(f"[{'OK' if res.ok else 'FAIL'}] {title}")
    for e in res.errors:
        print("  - 실패:", e)
    for w in res.warnings:
        print("  - 경고:", w)
    if res.bad:
        b = pd.DataFrame(res.bad)
        print(f"  실패한 칸 {len(b)}개 (처음 {min(max_rows, len(b))}개, csv_line = 헤더 포함 줄 번호):")
        print(b.head(max_rows)[["file", "csv_line", "column", "value", "reason"]].to_string(index=False))


def save_submission(out_dir: str, forecast: pd.DataFrame, comp: pd.DataFrame, sites: pd.DataFrame,
                    **kw) -> Result:
    """저장 전에 검사. 통과하면 forecast.csv·composition.csv 저장, 실패하면 제출용 파일은 만들지 않고
    submission_FAILED.csv(예측 + _errors 열)만 저장한 뒤 실패한 행·열을 출력."""
    os.makedirs(out_dir, exist_ok=True)
    comp = comp[["site_id", "group"]].reset_index(drop=True)
    res = validate_submission(forecast, comp, sites, **kw)
    if not res.ok:
        failed = forecast.reset_index(drop=True).copy()
        reasons = pd.DataFrame([b for b in res.bad if b["file"] == "forecast.csv"])
        failed["_errors"] = (reasons.groupby("row").reason.agg(" | ".join).reindex(failed.index).fillna("")
                             if len(reasons) else "")
        failed.to_csv(os.path.join(out_dir, FAILED_NAME), index=False)
        print_result(res, f"제출 검사 실패 → 제출용 파일 만들지 않음, {FAILED_NAME}만 저장")
        left = [n for n in ("forecast.csv", "composition.csv") if os.path.exists(os.path.join(out_dir, n))]
        if left:
            print(f"  주의: 이전 실행의 {left}가 {out_dir}에 남아 있음 (삭제하지 않음)")
        return res
    forecast.to_csv(os.path.join(out_dir, "forecast.csv"), index=False)
    comp.to_csv(os.path.join(out_dir, "composition.csv"), index=False)
    print_result(res, f"제출 검사 통과 → {out_dir} 저장")
    return res
