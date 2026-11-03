"""제출 전 검사: 묶음 구성(validate_groups)과 제출 예측(validate_submission), 검사 후 저장(save_submission),
학습 전 평가 구간 가용성 검사(check_eval_availability, R5).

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

import leakcheck as LC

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
# 평가 구간 가용성 검사 (R5) 임계값. 비율은 0~1. 결과를 본 뒤 바꾸지 않는다.
AV_EVAL_NAN_FAIL = 0.99      # F3 실패: 평가 구간 결측률 ≥ 이 값
AV_NAN_GAP_WARN = 0.05       # W1 경고: 평가 결측률 − 학습 결측률 > 이 값 (5%p)
AV_TOP_EVAL_WARN = 0.99      # W2 경고: 평가 구간 최빈값 비율 ≥ 이 값이면서
AV_TOP_TRAIN_MAX = 0.95      #          학습 구간 최빈값 비율 < 이 값 (0·기본값으로 채워진 피처 의심)
AV_SITE_ROWS = N_TS          # W3 경고: 발전소별 평가 구간 행 수 < 이 값 (전 발전소 1년 운영은 가정)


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


def _top_share(s: pd.Series) -> tuple[float, float]:
    """(결측 제외 최빈값 비율, 최빈값). 값이 하나도 없으면 (NaN, NaN)."""
    vc = s.value_counts(dropna=True)
    if not len(vc):
        return float("nan"), float("nan")
    return float(vc.iloc[0] / vc.sum()), vc.index[0]


def _numeric(d) -> bool:
    return pd.api.types.is_numeric_dtype(d) and not pd.api.types.is_bool_dtype(d)


def check_eval_availability(Xtr: pd.DataFrame, Xev: pd.DataFrame, *, kinds: dict,
                            ev_site=None, ev_used=None) -> tuple[Result, pd.DataFrame]:
    """평가 구간 가용성 검사 (R5). 데이터는 바꾸지 않는다.
    Xtr = 학습 피처 행렬(학습에 쓰는 행), Xev = 평가 구간 피처 행렬(제출 추론 행 전체), 열 = 모델 피처(순서 포함).
    kinds = 열별 원천 종류 (pipeline.kind_map_for). ev_site = Xev 행별 site_id (W3, 없으면 W3 생략).
    ev_used = 예측값을 실제로 쓰는 Xev 행 (태양고도>0). 평가 구간 결측률·최빈값 비율은 이 행에서만 계산
    (학습 행도 태양고도>0이라 같은 기준). 없으면 전체 행.
    실패: F1 피처 이름·순서 불일치 (category·object형 등 숫자형이 아닌 dtype 차이 포함)
          F2 원천 종류 정적 검사 실패 (leakcheck.kind_problems)
          F3 평가 구간 결측률 ≥ AV_EVAL_NAN_FAIL
    경고: W1 평가 결측률 − 학습 결측률 > AV_NAN_GAP_WARN
          W2 평가 최빈값 비율 ≥ AV_TOP_EVAL_WARN 이면서 학습 최빈값 비율 < AV_TOP_TRAIN_MAX
          W3 발전소별 평가 구간 행 수 < AV_SITE_ROWS (해당 발전소·행 수만 보고)
          W4 숫자형 dtype 차이 (int↔float)
    반환: (Result, 보고서 [feature, source_kinds, train_nan, eval_nan, train_top_share, eval_top_share, status])."""
    res = Result()
    ftr, fev = list(Xtr.columns), list(Xev.columns)
    sev, stro = set(fev), set(ftr)
    feats = ftr + [c for c in fev if c not in stro]
    code = {f: [] for f in feats}

    def flag(c, k):
        if k not in code[c]:
            code[c].append(k)

    if ftr != fev:                                   # F1 이름·순서
        miss, extra = [c for c in ftr if c not in sev], [c for c in fev if c not in stro]
        moved = [a for a, b in zip([c for c in ftr if c in sev], [c for c in fev if c in stro]) if a != b]
        res.errors.append(f"F1 피처 이름·순서 불일치: 평가에 없음 {miss}, 평가에만 있음 {extra}, "
                          f"순서 다름 {len(moved)}개 {moved[:5]}")
        for c in miss + extra + moved:
            flag(c, "F1")
    dt_f1, dt_w4 = [], []                            # dtype: 숫자형끼리 차이는 W4, 그 외는 F1
    for c in [c for c in ftr if c in sev]:
        a, b = Xtr[c].dtype, Xev[c].dtype
        if a != b:
            (dt_w4 if _numeric(a) and _numeric(b) else dt_f1).append(f"{c} ({a}→{b})")
            flag(c, "W4" if _numeric(a) and _numeric(b) else "F1")
    if dt_f1:
        res.errors.append(f"F1 dtype 불일치(숫자형 아님) {len(dt_f1)}개: {dt_f1}")
    probs = LC.kind_problems(feats, kinds)           # F2 원천 종류
    if probs:
        res.errors.append(f"F2 원천 종류 정적 검사 실패 {len({f for f, _ in probs})}개: "
                          + "; ".join(f"{f}: {r}" for f, r in probs))
        for f, _ in probs:
            flag(f, "F2")

    used = np.ones(len(Xev), dtype=bool) if ev_used is None else np.asarray(ev_used, dtype=bool)
    rows, f3, w1, w2 = [], [], [], []
    for c in feats:
        tn = float(Xtr[c].isna().mean()) if c in stro else float("nan")
        en = float(Xev[c][used].isna().mean()) if c in sev else float("nan")
        tt, _ = _top_share(Xtr[c]) if c in stro else (float("nan"), None)
        et, ev = _top_share(Xev[c][used]) if c in sev else (float("nan"), None)
        if en >= AV_EVAL_NAN_FAIL:
            flag(c, "F3")
            f3.append(f"{c} ({en:.1%})")
        if en - tn > AV_NAN_GAP_WARN:
            flag(c, "W1")
            w1.append(f"{c} (학습 {tn:.2%} → 평가 {en:.2%})")
        if et >= AV_TOP_EVAL_WARN and tt < AV_TOP_TRAIN_MAX:
            flag(c, "W2")
            w2.append(f"{c} (최빈값 {ev}, 학습 {tt:.1%} → 평가 {et:.1%})")
        k = LC.kinds_of(kinds.get(c))
        fails = [x for x in code[c] if x.startswith("F")]
        warns = [x for x in code[c] if x.startswith("W")]
        st = "; ".join(([f"FAIL:{','.join(fails)}"] if fails else []) + ([f"WARN:{','.join(warns)}"] if warns else [])) or "OK"
        if any(x in LC.REVIEW_KINDS for x in k):
            st += " [규정 확인 필요]"
        rows.append({"feature": c, "source_kinds": "+".join(k), "train_nan": tn, "eval_nan": en,
                     "train_top_share": tt, "eval_top_share": et, "status": st})
    if f3:
        res.errors.append(f"F3 평가 구간 결측률 ≥ {AV_EVAL_NAN_FAIL:.0%} {len(f3)}개: {f3}")
    if w1:
        res.warnings.append(f"W1 결측률 증가 > {AV_NAN_GAP_WARN:.0%}p {len(w1)}개: {w1}")
    if w2:
        res.warnings.append(f"W2 평가 최빈값 비율 ≥ {AV_TOP_EVAL_WARN:.0%} & 학습 < {AV_TOP_TRAIN_MAX:.0%} "
                            f"{len(w2)}개 (0·기본값으로 채워진 피처 의심): {w2}")
    if ev_site is not None:                          # W3 발전소별 행 수
        n = pd.Series(np.asarray(ev_site)).value_counts()
        short = n[n < AV_SITE_ROWS].sort_index()
        if len(short):
            res.warnings.append(f"W3 발전소별 평가 구간 행 수 < {AV_SITE_ROWS:,} {len(short)}곳: {short.to_dict()}")
    if dt_w4:
        res.warnings.append(f"W4 숫자형 dtype 차이 {len(dt_w4)}개: {dt_w4}")
    return res, pd.DataFrame(rows)


def check_external_uniform(frame: pd.DataFrame, cols: list[str]) -> list[str]:
    """외부 자료 열이 같은 ts의 모든 행에서 같은 값인지 ([공식, 1:1 답변 10/28] 발전소별로 나눠 붙이기 금지).
    결측은 그 ts의 모든 행이 결측일 때만 같다고 본다. 반환: 어긴 열 이름 (F4). 데이터는 바꾸지 않는다."""
    bad = []
    for c in cols:
        a = frame.groupby("ts", sort=False)[c].agg(["min", "max", "count", "size"])
        has = a["count"] > 0
        if (has & ((a["min"] != a["max"]) | (a["count"] != a["size"]))).any():
            bad.append(c)
    return bad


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
