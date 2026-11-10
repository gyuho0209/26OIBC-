"""[P21] P13 황혼 행 채우기: P13 발전소별 예측에서 지금 0으로 예측하는 황혼 행만 학습 구간 고정 통계로 바꾸고 묶음 합 뒤 DG. 모델 학습 없음.
규칙: CLAUDE.md [P21]·[P21-SUB]·[P21-LB] (2026-11-11 02:43 실행 전 고정, 커밋 402795d). 설계·계산 순서: 그 커밋의 docs/PLAN_p21_20261111.md.
근거: 진단 Q1 (docs/DIAG_E_20261109.md 13장, src/diag_e_20261109/diag_q.py). 저녁 정의는 진단 Q1c와 같다.

    python src/cv3_p21.py --check-only        # 규칙 문구·해시·기준 확인 (계산 없음)
    python src/cv3_p21.py --run               # 사전 확인 → 4칸 계산 → Q1c 대조 → 아침 포함 결정 → 판정 v2 보고 (기록 없음)
    python src/cv3_p21.py --run --log         # 같은 계산 + experiment_log 기록 (cv3p21:P21:<세트>:<fold>, memo:황혼 행 P21 판정)

고도(ts) = features.solar(ts)의 태양 고도(구간 중앙 ts − 30분), 고도(ts − 1시간) = features.solar(ts − 1시간).
  저녁: 고도(ts) ≤ 0, 고도(ts − 1시간) > 0, 칸 = (ts 달력 월, floor(고도(ts − 1시간) ÷ 5°))
  아침: −5° < 고도(ts) ≤ 0, 고도(ts − 1시간) < 고도(ts), 칸 = (ts 달력 월, floor(고도(ts) ÷ 1°))
  값 = 칸별 이용률 clip(실적 ÷ 설비용량, 0, 1.2)의 train SMP·k·설비용량 가중 중앙값 × 설비용량. 통계 행 = 원본 생성량의 학습 구간 같은 고도 조건 행(exclude 처리 없음).
  대상 = 고도 조건 + 지금 발전소 예측(0.5 × 학생m + 0.5 × CatBoostm 세트 중앙값) = 0. 통계가 없으면 0 유지.
  B′ = B + (묶음·시각별 새 값 합), 예측 = B′ × (1 + s(t − t̄)), 0 미만은 0.
평가 구간 실적·SMP는 읽지 않는다. 출력: outputs/p21_report.txt, outputs/p21_stats_fold2.csv·fold3.csv (집계만).
"""
from __future__ import annotations
import argparse, datetime, hashlib, os, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import features as FT
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD, log_experiment
from cv3_seedsets import SETS, ensemble, load_saved
from cv3_bc import day_w
from cv3_dg import years
from cv3_fx import RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, dg_params
from cv3_p2 import dg_apply
import cv3_p3 as C3
import cv3_p8 as Q8
import cv3_p13 as N13
import cv3_p14 as N14
from cv3_p6 import remaining_submissions, SUB_KEEP
from rejudge_tiers import v2_stats, tier_v2

M_ = 1e6
RULE_COMMIT = "402795d"
RULE_KEY = "[P21] P13 황혼 행 채우기 판정 (2026-11-11 02:43 실행 전 고정, 결과 확인 전)"
EVE_TEXT = ("저녁(주 정의): 대상 = 고도(ts) ≤ 0 이고 고도(ts − 1시간) > 0 이고 지금 발전소 예측이 0인 행. "
            "칸 = (ts의 달력 월, floor(고도(ts − 1시간) ÷ 5°))")
MORN_TEXT = ("아침(추가): 대상 = −5° < 고도(ts) ≤ 0 이고 고도(ts − 1시간) < 고도(ts) 이고 지금 발전소 예측이 0인 행. "
             "칸 = (ts의 달력 월, floor(고도(ts) ÷ 1°))")
VALUE_TEXT = ("값(둘 다) = 칸별 이용률 u = clip(실적 ÷ 설비용량, 0, 1.2)의 가중 중앙값 × 설비용량, "
              "가중치 = train SMP(ts) × k(ts) × 설비용량(가중치가 유한하고 0보다 큰 행만)")
MORN_RULE_TEXT = "fold2·fold3 각각 S1·S2 평균 W(저녁+아침) < W(저녁만)이면 아침을 포함하고, 하나라도 아니면 저녁만 쓴다"
Q1C_TEXT = "S1·fold2 −128,393원, S2·fold2 −128,289원, S1·fold3 −271,194원, S2·fold3 −272,061원"
SUB_TEXT = "생성 조건(이 실험 전용): 판정 v2 리더보드 후보([J2]) + 가드 위반 없음 + fold2·fold3 각각 두 세트 평균 ΔW < 0"
SUB_APPROVAL = "(사용자 사전 승인 2026-11-11, 결과 전: 생성 조건을 충족하면 승인 없이 제출 파일을 만들고 [P21-SUB] 점검까지 한다"
GEN_SHA = "A2C334A5D2DD0983BE78C7AC138E25A013CF70FD9D027515953129EA79964E95"     # data/raw/train/generation.parquet
RULE_TEXTS = (RULE_KEY, EVE_TEXT, MORN_TEXT, VALUE_TEXT, MORN_RULE_TEXT, Q1C_TEXT, SUB_TEXT, SUB_APPROVAL, GEN_SHA)
Q1C = {("S1", "fold2"): -128_393.0, ("S2", "fold2"): -128_289.0, ("S1", "fold3"): -271_194.0, ("S2", "fold3"): -272_061.0}
Q1C_TOL = 1_000.0                                    # 원
UCLIP = 1.2
KINDS = ("eve", "morn")
KIND_KO = {"eve": "저녁", "morn": "아침"}
HOURS_PRE = {"eve": tuple(range(14, 24)), "morn": tuple(range(2, 12))}   # 고도를 구하는 ts 시 (속도용)
HOURS_OK = {"eve": tuple(range(15, 23)), "morn": tuple(range(3, 11))}    # 조건 행이 있어야 하는 ts 시 (밖이면 멈춤)
PCTS = (1, 5, 25, 50, 75, 95, 99)
MEMO = "memo:황혼 행 P21 판정"
REPORT = os.path.join(OUTD, "p21_report.txt")
LAST = ["시작 전"]


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def file_sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest().upper()


# ---------------------------------------------------------------- 정의 (selftest가 직접 시험)
def elev(ts, site_ids, latlon: pd.DataFrame, shift_h: int = 0) -> np.ndarray:
    """features.solar의 태양 고도(도, 구간 중앙). shift_h시간 앞 시각의 고도. 진단 Q의 elev_at과 같은 계산."""
    t = pd.DatetimeIndex(ts) - pd.Timedelta(hours=shift_h)
    ll = latlon.reindex(pd.Index(np.asarray(site_ids)))
    return FT.solar(t, ll.lat.to_numpy(), ll.lon.to_numpy())[0].astype("float64")


def cond(kind: str, e0: np.ndarray, e1: np.ndarray) -> np.ndarray:
    """고도 조건. e0 = 고도(ts), e1 = 고도(ts − 1시간)."""
    if kind == "eve":
        return (e0 <= 0) & (e1 > 0)
    if kind == "morn":
        return (e0 > -5.0) & (e0 <= 0) & (e1 < e0)
    raise ValueError(kind)


def cell_bin(kind: str, e0: np.ndarray, e1: np.ndarray) -> np.ndarray:
    """칸의 고도 구간 번호: 저녁 floor(e1 ÷ 5), 아침 floor(e0 ÷ 1)."""
    if kind == "eve":
        return np.floor(np.asarray(e1, dtype="float64") / 5.0).astype(int)
    if kind == "morn":
        return np.floor(np.asarray(e0, dtype="float64") / 1.0).astype(int)
    raise ValueError(kind)


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    """가중 중앙값: 값 순(안정 정렬) 누적 가중치가 처음으로 전체의 절반 이상이 되는 값 (진단 Q의 wmedian)."""
    o = np.argsort(v, kind="stable")
    v, w = np.asarray(v)[o], np.asarray(w)[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2.0)])


def stat_rows(gen: pd.DataFrame, end: pd.Timestamp, kind: str, latlon: pd.DataFrame, inclusive: bool = False) -> pd.DataFrame:
    """통계 행: 원본 생성량에서 ts < end(inclusive면 ≤ end)이고 고도 조건인 행. 원래 행 순서를 지킨다. 열 m(월)·b(구간) 추가."""
    g = gen[(gen.ts <= end) if inclusive else (gen.ts < end)]
    g = g[g.ts.dt.hour.isin(HOURS_PRE[kind]).to_numpy()]
    e0, e1 = elev(g.ts, g.site_id, latlon, 0), elev(g.ts, g.site_id, latlon, 1)
    sel = cond(kind, e0, e1)
    hh = g.ts.dt.hour.to_numpy()[sel]
    if (~np.isin(hh, HOURS_OK[kind])).any():
        sys.exit(f"[중단] {KIND_KO[kind]} 조건 행이 ts 시 {HOURS_OK[kind][0]}~{HOURS_OK[kind][-1]} 밖에 있음: {sorted(set(hh.tolist()) - set(HOURS_OK[kind]))}")
    out = g[sel].copy()
    out["b"] = cell_bin(kind, e0[sel], e1[sel])
    out["m"] = pd.DatetimeIndex(out.ts).month
    return out


def stat_table(rows: pd.DataFrame, smp: pd.Series, cap: pd.Series) -> tuple[dict, pd.DataFrame]:
    """칸별 이용률의 train SMP·k·설비용량 가중 중앙값. 반환 ({(m, b): 값}, 표[m, b, n_rows, w_sum, value])."""
    ts_g = pd.Series(pd.DatetimeIndex(rows.ts), index=rows.index)
    capr = rows.site_id.map(cap).to_numpy(dtype="float64")
    w = ts_g.map(smp).to_numpy(dtype="float64") * k_of(ts_g) * capr
    u = np.clip(rows.energy.to_numpy(dtype="float64") / capr, 0, UCLIP)
    keep = np.isfinite(w) & (w > 0)
    if np.isnan(u[keep]).any():
        sys.exit(f"[중단] 통계 행 이용률에 NaN {int(np.isnan(u[keep]).sum())}개 (규칙에 처리 방법 없음)")
    df = pd.DataFrame({"m": rows.m.to_numpy()[keep], "b": rows.b.to_numpy()[keep], "u": u[keep], "w": w[keep]})
    stats, tab = {}, []
    for (m, b), x in df.groupby(["m", "b"]):
        v = wmedian(x.u.to_numpy(), x.w.to_numpy())
        stats[(int(m), int(b))] = v
        tab.append({"m": int(m), "b": int(b), "n_rows": len(x), "w_sum": float(x.w.sum()), "value": v})
    return stats, pd.DataFrame(tab, columns=["m", "b", "n_rows", "w_sum", "value"])


def lookup(stats: dict, m: np.ndarray, b: np.ndarray) -> np.ndarray:
    """칸 통계(이용률). 없으면 NaN."""
    return np.array([stats.get((int(a), int(c)), np.nan) for a, c in zip(m, b)], dtype="float64")


def fill_add(n_bundle: int, pos: np.ndarray, val: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """바꾼 행(ok)의 새 값(kWh)을 묶음 행 위치(pos)별로 더한 배열. 바꾼 행은 지금 0이라 B′ = B + 이 값 = 발전소 값을 바꾼 뒤 묶음 합."""
    return np.bincount(pos[ok], weights=val[ok], minlength=n_bundle).astype("float64")


def gate(final: str, guard_bad: list, fold_mean: dict, remaining: int) -> bool:
    """[P21-SUB] 생성 조건(이 실험 전용): 최종 판정 리더보드 후보(채택이면 CAP으로 리더보드 후보) + 가드 위반 없음 + 두 fold 평균 ΔW < 0.
    [SUB-1106]의 A 기준은 쓰지 않고, 남은 제출 2회 이하이면 만들지 않는 규칙만 그대로 둔다."""
    return final == CAP_TIER and not guard_bad and all(v < 0 for v in fold_mean.values()) and remaining > SUB_KEEP


def morning_included(w_e: dict, w_em: dict) -> bool:
    """아침 포함 결정: fold2·fold3 각각 S1·S2 평균 W(저녁+아침) < W(저녁만). w_*[(s, f)] = W(원)."""
    return all(np.mean([w_em[(s, f)] for s in RUN_SETS]) < np.mean([w_e[(s, f)] for s in RUN_SETS]) for f in JUDGE)


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    miss = [k for k in RULE_TEXTS if k not in text]
    if miss:
        sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {miss}")
    i, j = text.find("[P21-SUB] (2026-11-11 02:43"), text.find("[P21-LB] (2026-11-11 02:43")
    if not (0 <= i < j) or SUB_APPROVAL not in text[i:j] or SUB_TEXT not in text[i:j]:
        sys.exit("[사전 확인 실패] CLAUDE.md [P21-SUB]의 생성 조건·사전 승인 문구 위치가 다름")
    done("규칙 확인: CLAUDE.md [P21]·[P21-SUB] 문구 = 코드 (저녁·아침 정의, 값·가중치, 아침 포함 결정, Q1c 대조 값, 생성 조건, 사전 승인, 원본 생성량 해시)")


def check_gen() -> None:
    p = f"{P.RAW}/train/generation.parquet"
    sha = file_sha(p)
    if sha != GEN_SHA:
        sys.exit(f"[사전 확인 실패] 원본 생성량 SHA256 {sha} ≠ 규칙 값 {GEN_SHA}")
    done(f"원본 생성량 SHA256 = 규칙 값 ({GEN_SHA[:16]}…)")


def precheck(par, mirror, cap, smp, smp_df, log) -> None:
    check_rule()
    check_gen()
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    N14.check_p13_base(par, mirror, cap, smp, smp_df, log)
    done("기준 P13+DG 확인 (cv3_p14.check_p13_base)")


# ---------------------------------------------------------------- 계산
def gen_with_exclude() -> pd.DataFrame:
    """원본 생성량 + data/processed/generation.parquet의 exclude (참고 출력용). 키가 다르면 멈춘다."""
    g = Q8.gen_raw_cache()
    ex = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    ex["ts"] = ex.ts.dt.as_unit("us")
    if len(ex) == len(g) and np.array_equal(g.site_id.astype(str).to_numpy(), ex.site_id.astype(str).to_numpy()) \
            and np.array_equal(g.ts.to_numpy(), ex.ts.to_numpy()):
        return g.assign(exclude=ex.exclude.to_numpy())
    m = g.assign(site_id=g.site_id.astype(str)).merge(ex.assign(site_id=ex.site_id.astype(str)), on=["site_id", "ts"], how="left", validate="one_to_one")
    if m.exclude.isna().any():
        sys.exit("[중단] 원본 생성량과 처리된 생성량의 키가 다름")
    return g.assign(exclude=m.exclude.astype(bool).to_numpy())


def fold_stats(f: str, gen: pd.DataFrame, smp, cap, latlon) -> dict:
    """fold 학습 구간(ts < fold 시작) 통계. 키 (kind, 'raw'|'excl') → (stats, 표, 통계 행 수)."""
    st = Q8.fold_of(f)[1]
    out = {}
    for kind in KINDS:
        rows = stat_rows(gen, st, kind, latlon)
        for var, r in (("raw", rows), ("excl", rows[~rows.exclude.to_numpy()])):
            s_, tab = stat_table(r, smp, cap)
            out[(kind, var)] = (s_, tab, len(r))
    return out


def fold_frame(f: str, mirror, cap, latlon) -> dict:
    """검증 구간 발전소 행(저장 예측 키)의 고도·월·구간. 키는 두 세트·두 모델이 같아야 한다."""
    ref = None
    for s in RUN_SETS:
        for tag in (N13.STM_TAG, N13.CBM_TAG):
            k = load_saved(tag, s, f)[["site_id", "ts", "energy"]]
            if ref is None:
                ref = k.reset_index(drop=True)
            elif not ref.equals(k.reset_index(drop=True)):
                sys.exit(f"[중단] {tag} {s} {f} 저장 예측 행이 다름")
    e0, e1 = elev(ref.ts, ref.site_id, latlon, 0), elev(ref.ts, ref.site_id, latlon, 1)
    return {"keys": ref, "e0": e0, "e1": e1, "m": pd.DatetimeIndex(ref.ts).month.to_numpy(),
            "b": {k: cell_bin(k, e0, e1) for k in KINDS}, "c": {k: cond(k, e0, e1) for k in KINDS},
            "cap": ref.site_id.map(cap).to_numpy(dtype="float64"), "group": ref.site_id.map(mirror).to_numpy()}


def oracle_stats(fr: dict, smp, kind: str) -> dict:
    """참고(오라클): 검증 구간 같은 고도 조건 행으로 직접 맞춘 칸 통계 (진단 Q의 오라클과 같은 방식)."""
    k = fr["keys"]
    ts_k = pd.Series(pd.DatetimeIndex(k.ts))
    w = ts_k.map(smp).to_numpy(dtype="float64") * k_of(ts_k) * fr["cap"]
    u = np.clip(k.energy.to_numpy(dtype="float64") / fr["cap"], 0, UCLIP)
    ok = fr["c"][kind] & np.isfinite(w) & (w > 0)
    df = pd.DataFrame({"m": fr["m"][ok], "b": fr["b"][kind][ok], "u": u[ok], "w": w[ok]})
    return {(int(m), int(b)): wmedian(x.u.to_numpy(), x.w.to_numpy()) for (m, b), x in df.groupby(["m", "b"])}


def cell(s: str, f: str, fr: dict, FS: dict, ORA: dict, par, mirror, cap, smp, smp_df) -> dict:
    """한 칸: 기준(cv3_p13.bundle_w_p13 그대로)과 변형별 W·일 단위 W·바꾼 행."""
    gp, fp, rp, dp, S, C = N13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
    rs = ensemble(load_saved(N13.STM_TAG, s, f), SETS[s]).reset_index(drop=True)
    rc = ensemble(load_saved(N13.CBM_TAG, s, f), SETS[s]).reset_index(drop=True)
    if not (rs[["site_id", "ts", "energy"]].equals(fr["keys"]) and rc[["site_id", "ts", "energy"]].equals(fr["keys"])):
        sys.exit(f"[중단] {s} {f} 세트 중앙값 행이 저장 예측 키와 다름")
    ks, kc = rs.kwh.to_numpy(dtype="float64"), rc.kwh.to_numpy(dtype="float64")
    site = C3.blend(ks, kc)
    key = pd.DataFrame({"group": fr["group"], "ts": fr["keys"].ts.to_numpy()})
    pos = key.merge(gp[["group", "ts"]].reset_index(drop=True).reset_index().rename(columns={"index": "pos"}), on=["group", "ts"], how="left",
                    validate="many_to_one").pos.to_numpy()
    if np.isnan(pos.astype("float64")).any():
        sys.exit(f"[중단] {s} {f} 발전소 행의 묶음 위치를 못 찾음")
    pos = pos.astype(np.int64)
    n = len(gp)
    B = C3.blend(S, C)
    if np.abs(np.bincount(pos, weights=site, minlength=n) - B).max() > 1e-6:
        sys.exit(f"[중단] {s} {f} 발전소 결합값의 묶음 합 ≠ cv3_p13 결합 묶음 (1e-6 kWh 초과)")
    s_, tb, _ = par[f]
    t = years(gp.ts)
    if not np.array_equal(dg_apply(B, s_, t, tb), fp):
        sys.exit(f"[중단] {s} {f} 기준 묶음 B + DG ≠ cv3_p13.bundle_w_p13")
    a_ = gp.actual.to_numpy(dtype="float64")
    wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
    zero = site == 0
    if (site < 0).any():
        sys.exit(f"[중단] {s} {f} 발전소 결합값에 음수")
    tg = {k: fr["c"][k] & zero for k in KINDS}
    for k in KINDS:
        if not ((ks[tg[k]] == 0).all() and (kc[tg[k]] == 0).all()):
            sys.exit(f"[중단] {s} {f} {KIND_KO[k]} 대상 행에서 학생m·CatBoostm이 둘 다 0이 아님")

    def add_for(kind: str, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.full(len(site), np.nan)
        idx = np.flatnonzero(tg[kind])
        u[idx] = lookup(stats, fr["m"][idx], fr["b"][kind][idx])
        ok = tg[kind] & np.isfinite(u)
        val = np.where(ok, u * fr["cap"], 0.0)
        if (val[ok] < 0).any() or not np.isfinite(val[ok]).all():
            sys.exit(f"[중단] {s} {f} {KIND_KO[kind]} 새 값이 음수이거나 유한하지 않음")
        return fill_add(n, pos, val, ok), ok, val

    def evaluate(add: np.ndarray) -> tuple[float, np.ndarray]:
        fc = dg_apply(B + add, s_, t, tb)
        return float((wt * np.abs(fc - a_)).sum()), fc

    out = {"W_base": rp["W"], "d_base": dp, "res_base": rp, "gp": gp, "n_cond_nonzero": {k: int((fr["c"][k] & ~zero).sum()) for k in KINDS},
           "n_target": {k: int(tg[k].sum()) for k in KINDS}}
    adds = {}
    for k in KINDS:
        add, ok, val = add_for(k, FS[(k, "raw")][0])
        adds[k] = (add, ok, val)
        out[f"n_fill_{k}"] = int(ok.sum())
        out[f"kwh_fill_{k}"] = float(val[ok].sum())
        out[f"u_{k}"] = (val[ok] / fr["cap"][ok])
        out[f"v_{k}"] = val[ok]
        out[f"W_{k}"], _ = evaluate(add)
        out[f"W_ora_{k}"], _ = evaluate(add_for(k, ORA[k])[0])
        out[f"addx_{k}"] = add_for(k, FS[(k, "excl")][0])[0]
    em = adds["eve"][0] + adds["morn"][0]
    out["W_em"], _ = evaluate(em)
    out["W_x_e"], _ = evaluate(out["addx_eve"])
    out["W_x_em"], _ = evaluate(out["addx_eve"] + out["addx_morn"])
    # 바꾼 행이 없는 묶음·시각은 B′ = B
    for lab, add in (("eve", adds["eve"][0]), ("em", em)):
        untouched = add == 0
        if not np.array_equal((B + add)[untouched], B[untouched]):
            sys.exit(f"[중단] {s} {f} 바꾼 행이 없는 묶음·시각에서 B′ ≠ B ({lab})")
        new_site = site.copy()
        okm = adds["eve"][1] | (adds["morn"][1] if lab == "em" else False)
        new_site[okm] = (adds["eve"][2] + (adds["morn"][2] if lab == "em" else 0.0))[okm]
        if not np.array_equal(new_site[~okm], site[~okm]) or np.abs(np.bincount(pos, weights=new_site, minlength=n) - (B + add)).max() > 1e-6:
            sys.exit(f"[중단] {s} {f} 바꾼 뒤 발전소 값의 묶음 합 ≠ B′ ({lab})")
    out["adds"] = {"eve": adds["eve"][0], "em": em}
    out["B"], out["t"], out["s_"], out["tb"], out["a"], out["wt"] = B, t, s_, tb, a_, wt
    return out


def finish(c: dict, lab: str, smp, smp_df) -> None:
    """후보(lab = 'eve' 또는 'em')의 settle·일 단위 W."""
    fc = dg_apply(c["B"] + c["adds"][lab], c["s_"], c["t"], c["tb"])
    gp = c["gp"]
    res = settle(gp[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
    if abs(res["W"] - float((c["wt"] * np.abs(fc - c["a"])).sum())) >= 1.0:
        sys.exit("[중단] settle W ≠ 직접 계산 W")
    c["res_cand"], c["d_cand"], c["W_cand"], c["fc_cand"] = res, day_w(gp, fc, smp), res["W"], fc
    if abs(c["d_cand"].sum() - res["W"]) >= 1.0:
        sys.exit("[중단] 일 단위 W 합 ≠ fold W")


def run(a) -> None:
    lines: list[str] = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    latlon = sites.set_index("site_id")[["lat", "lon"]]
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv", encoding="utf-8-sig")
    if a.check_only:
        check_rule()
        check_gen()
        return
    if a.log and log.experiment.isin([f"cv3p21:P21:{s}:{f}" for s in RUN_SETS for f in JUDGE] + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p21 또는 memo:황혼 행 P21 판정 행이 이미 있음 → 추가 안 함")
    par = dg_params(sites, cap)
    precheck(par, mirror, cap, smp, smp_df, log)
    gen = gen_with_exclude()
    FS, FR, ORA, NB = {}, {}, {}, {}
    for f in JUDGE:
        FS[f] = fold_stats(f, gen, smp, cap, latlon)
        FR[f] = fold_frame(f, mirror, cap, latlon)
        ORA[f] = {k: oracle_stats(FR[f], smp, k) for k in KINDS}
        tabs = []
        for (k, var), (_, tab, nr) in FS[f].items():
            tabs.append(tab.assign(kind=k, variant=var, stat_rows_total=nr))
        pd.concat(tabs, ignore_index=True)[["kind", "variant", "m", "b", "n_rows", "w_sum", "value", "stat_rows_total"]].to_csv(
            os.path.join(OUTD, f"p21_stats_{f}.csv"), index=False, encoding="utf-8-sig")
        done(f"{f} 통계: " + ", ".join(f"{KIND_KO[k]}({var}) 통계 행 {FS[f][(k, var)][2]:,}·칸 {len(FS[f][(k, var)][0])}" for k in KINDS for var in ("raw", "excl"))
             + f" → outputs/p21_stats_{f}.csv")
        for s in RUN_SETS:
            NB[(s, f)] = cell(s, f, FR[f], FS[f], ORA[f], par, mirror, cap, smp, smp_df)
            done(f"{s} {f} 계산 (기준 = cv3_p13.bundle_w_p13, 발전소 결합 묶음 합 = 기준 B, 바꾼 행 밖 = 그대로)")
    cells = [(s, f) for f in JUDGE for s in RUN_SETS]
    # Q1c 대조
    out(f"===== [P21] 황혼 행 채우기 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} (규칙 커밋 {RULE_COMMIT}) =====")
    out("=== Q1c 대조 (저녁만 ΔW vs 진단 Q1c, 허용 1,000원) ===")
    bad_q = []
    for s, f in cells:
        dw = NB[(s, f)]["W_eve"] - NB[(s, f)]["W_base"]
        diff = dw - Q1C[(s, f)]
        out(f"  {s} {f}: 저녁만 ΔW {dw:+,.0f}원, Q1c {Q1C[(s, f)]:+,.0f}원, 차 {diff:+,.0f}원")
        if abs(diff) > Q1C_TOL:
            bad_q.append((s, f))
    if bad_q:
        open(REPORT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        sys.exit(f"[중단] 저녁만 ΔW가 진단 Q1c와 1,000원 넘게 다름: {bad_q}")
    done("Q1c 대조 통과 (4칸 모두 1,000원 이내)")
    w_e = {c: NB[c]["W_eve"] for c in cells}
    w_em = {c: NB[c]["W_em"] for c in cells}
    inc = morning_included(w_e, w_em)
    lab = "em" if inc else "eve"
    out("\n=== 아침 포함 결정 (fold2·fold3 각각 S1·S2 평균 W(저녁+아침) < W(저녁만)) ===")
    for f in JUDGE:
        me, mem = (np.mean([d[(s, f)] for s in RUN_SETS]) for d in (w_e, w_em))
        out(f"  {f}: W(저녁만) {me:,.0f}원, W(저녁+아침) {mem:,.0f}원, 차 {mem - me:+,.0f}원 → {'줄어듦' if mem < me else '줄지 않음'}")
    out(f"  → 아침 포함: {'예 (후보 = 저녁+아침)' if inc else '아니오 (후보 = 저녁만)'}")
    for c in cells:
        finish(NB[c], lab, smp, smp_df)
    W, D = {}, {}
    rows = []
    for s, f in cells:
        v = NB[(s, f)]
        W[("base", s, f)], W[("cand", s, f)] = v["W_base"], v["W_cand"]
        D[("base", s, f)], D[("cand", s, f)] = v["d_base"], v["d_cand"]
        rows.append({"세트": s, "fold": f, "기준 P13+DG W (원)": f"{v['W_base']:,.0f}", "P21+DG W (원)": f"{v['W_cand']:,.0f}",
                     "ΔW (원)": f"{v['W_cand'] - v['W_base']:+,.0f}", "ΔW ÷ 기준 %": f"{(v['W_cand'] - v['W_base']) / v['W_base'] * 100:+.3f}"})
    out("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))
    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        out(f"  {s}: " + " / ".join(f"{dws[s][f] / M_:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M_:+.3f} 백만 원")
    out("  두 세트 평균: " + " / ".join(f"{dmean[f] / M_:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M_:+.3f} 백만 원")
    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    out("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 P13+DG) ===")
    out(f"A = {st['A']:+.3f} 백만 원")
    out(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    out(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    out(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    out("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
        + f" → 위반 {','.join(bad) if bad else '없음'}")
    out(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P21-LB]를 따름)")
    rem = remaining_submissions()
    sg = gate(final, bad, dmean, rem)
    out(f"[P21-SUB] (이 실험 전용, [SUB-1106] A 기준 미적용) 최종 {final} | 가드 위반 없음 {not bad} | fold2 ΔW < 0 {dmean['fold2'] < 0}, fold3 ΔW < 0 {dmean['fold3'] < 0} "
        f"| 남은 제출 {rem}회 > {SUB_KEEP} {rem > SUB_KEEP} → " + ("생성 조건 충족 → 사용자 사전 승인으로 제출 파일 생성·[P21-SUB] 점검 (제출은 하지 않음)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
    # ---- 참고 출력
    out("\n=== (참고, 판정에 안 씀) 저녁만·아침만 ΔW, 오라클, exclude 뺀 통계 (원) ===")
    rr = []
    for s, f in cells:
        v = NB[(s, f)]
        b0 = v["W_base"]
        rr.append({"세트": s, "fold": f, "저녁만": f"{v['W_eve'] - b0:+,.0f}", "아침만": f"{v['W_morn'] - b0:+,.0f}", "저녁+아침": f"{v['W_em'] - b0:+,.0f}",
                   "오라클 저녁": f"{v['W_ora_eve'] - b0:+,.0f}", "오라클 아침": f"{v['W_ora_morn'] - b0:+,.0f}",
                   "exclude 뺀 통계(후보 구성)": f"{(v['W_x_em'] if inc else v['W_x_e']) - b0:+,.0f}"})
    out(pd.DataFrame(rr).to_string(index=False))
    for f in JUDGE:
        m = {k: float(np.mean([NB[(s, f)][k] - NB[(s, f)]["W_base"] for s in RUN_SETS])) for k in ("W_eve", "W_morn", "W_ora_eve", "W_ora_morn", "W_em", "W_x_e", "W_x_em")}
        re_ = m["W_eve"] / m["W_ora_eve"] if m["W_ora_eve"] else float("nan")
        rm_ = m["W_morn"] / m["W_ora_morn"] if m["W_ora_morn"] else float("nan")
        out(f"  {f} 두 세트 평균(M): 저녁만 {m['W_eve'] / M_:+.3f}, 아침만 {m['W_morn'] / M_:+.3f}, 저녁+아침 {m['W_em'] / M_:+.3f} | "
            f"오라클 저녁 {m['W_ora_eve'] / M_:+.3f}(고정 ÷ 오라클 {re_:.3f}), 오라클 아침 {m['W_ora_morn'] / M_:+.3f}(고정 ÷ 오라클 {rm_:.3f}) | "
            f"exclude 뺀 통계 저녁만 {m['W_x_e'] / M_:+.3f}, 저녁+아침 {m['W_x_em'] / M_:+.3f}")
    out("\n=== (참고) 대상·바꾼 행 (세트 S1 기준, 두 세트 같으면 같음) ===")
    for f in JUDGE:
        for s in RUN_SETS:
            v = NB[(s, f)]
            out(f"  {s} {f}: " + "; ".join(
                f"{KIND_KO[k]} 조건∧예측 0 {v['n_target'][k]:,}행(조건 중 예측이 0이 아닌 행 {v['n_cond_nonzero'][k]:,}), 바꾼 행 {v[f'n_fill_{k}']:,}"
                f"(통계 없음 {(v['n_target'][k] - v[f'n_fill_{k}']) / max(v['n_target'][k], 1):.2%}), 새 값 합 {v[f'kwh_fill_{k}']:,.0f} kWh" for k in KINDS))
    for f in JUDGE:
        v = NB[("S1", f)]
        for k in KINDS:
            if len(v[f"u_{k}"]):
                out(f"  {f} {KIND_KO[k]} 바뀐 행 이용률 백분위 " + ", ".join(f"{p}% {np.percentile(v[f'u_{k}'], p):.4f}" for p in PCTS)
                    + " | kWh 백분위 " + ", ".join(f"{p}% {np.percentile(v[f'v_{k}'], p):.3f}" for p in PCTS))
    out("\n=== (참고) 후보의 월별 ΔW (대상일 월, 두 세트 평균, 백만 원) ===")
    for f in JUDGE:
        mm = [((NB[(s, f)]["d_cand"] - NB[(s, f)]["d_base"])) for s in RUN_SETS]
        x = (mm[0] + mm[1]) / 2
        mon = x.groupby([d.month for d in x.index]).sum()
        out(f"  {f}: " + ", ".join(f"{int(k)}월 {vv / M_:+.3f}" for k, vv in mon.items()))
    out("\n=== (참고) 시간대별 ΔW (ts 시, 두 세트 평균, 백만 원) ===")
    for f in JUDGE:
        parts = []
        for labb, hrs in BANDS:
            vals = []
            for s in RUN_SETS:
                v = NB[(s, f)]
                h = v["gp"].ts.dt.hour.to_numpy()
                d = v["wt"] * (np.abs(v["fc_cand"] - v["a"]) - np.abs(dg_apply(v["B"], v["s_"], v["t"], v["tb"]) - v["a"]))
                vals.append(float(d[np.isin(h, hrs)].sum()))
            parts.append(f"{labb} {np.mean(vals) / M_:+.3f}")
        out(f"  {f}: " + ", ".join(parts))
    ref = {s: float((NB[(s, "fold3")]["d_cand"] - NB[(s, "fold3")]["d_base"])[[REF_FROM <= d <= REF_TO for d in NB[(s, "fold3")]["d_base"].index]].sum()) for s in RUN_SETS}
    out(f"\n(참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW: S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {np.mean(list(ref.values())) / M_:+.3f} 백만 원")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    out(f"\n기록: {REPORT}")
    if not a.log:
        print("(experiment_log 기록 안 함, 기록은 --run --log)", flush=True)
        return
    text0 = ("[P21] P13 발전소별 예측에서 지금 0으로 예측하는 황혼 행만 학습 구간 고정 통계(원본 생성량, (월, 고도 구간)별 이용률의 train SMP·k·설비용량 가중 중앙값 × 설비용량)로 바꾸고 "
             f"묶음 합 뒤 DG, 모델 학습 없음, 후보 = {'저녁+아침' if inc else '저녁만'}")
    log_experiment([(f"cv3p21:P21:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     NB[(s, f)]["res_cand"]["S"], NB[(s, f)]["res_cand"]["W"], NB[(s, f)]["res_cand"]["R"], NB[(s, f)]["res_cand"]["AE"]) for s in RUN_SETS for f in JUDGE])
    em_f = {f: float(np.mean([w_em[(s, f)] - w_e[(s, f)] for s in RUN_SETS])) for f in JUDGE}
    memo = (f"{text0}, src/cv3_p21.py: 기준 P13+DG(cv3_p13 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 아침 포함 {'예' if inc else '아니오'} (W(저녁+아침) − W(저녁만) 두 세트 평균 fold2 {em_f['fold2'] / M_:+.3f}M, fold3 {em_f['fold3'] / M_:+.3f}M). "
            f"Q1c 대조 통과(저녁만 4칸 1,000원 이내). [P21-SUB] 생성 조건 {'충족' if sg else '불충족'}(이 실험 전용: 리더보드 후보 + 가드 위반 없음 + 두 fold ΔW < 0, 남은 제출 {rem}회). "
            f"참고 fold3 2025-01~05 {np.mean(list(ref.values())) / M_:+.3f}M. 근거 진단 Q1(DIAG_E 13장). 규칙 CLAUDE.md [P21] 2026-11-11 02:43 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p21 행 4개와 {MEMO} 추가", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="사전 확인 → 계산 → 판정 보고")
    ap.add_argument("--log", action="store_true", help="--run과 함께: experiment_log 기록")
    ap.add_argument("--check-only", action="store_true", help="규칙 문구·원본 생성량 해시만 확인")
    a = ap.parse_args()
    if not (a.run or a.check_only):
        ap.error("--run 또는 --check-only")
    run(a)


if __name__ == "__main__":
    main()
