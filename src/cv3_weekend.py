"""주말 여부 피처 실험: E4 + is_weekend 1개. 시드 세트 S1·S2, 3구간, mirror.

    python src/cv3_seedsets.py                  # 선행: 기준 E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_weekend.py                   # 사전 확인 → 학습 → 보고
    python src/cv3_weekend.py --resume          # 중단된 실행 이어서 (사전 확인은 다시 함)
    python src/cv3_weekend.py --report-only     # 저장된 예측으로 보고만

사양 (2026-10-22 실행 전 고정, experiment_log "memo:주말 피처 사양"):
  is_weekend = 대상일(ts − 1시간의 날짜)이 토·일이면 1, 아니면 0. 공휴일은 쓰지 않음 (pipeline.site_frame).
  피처 생성 시각: ts만으로 계산하는 달력 값 → 언제든 사용 가능. 원천 시각 고정값, 원천 종류 calendar (doy_sin·hour와 같은 방식).
  E4 84개 → 85개 (cfg "weekend": True). 다른 설정(파라미터·가중치·학습 행)·구성(mirror)은 E4와 같음.
  [DIAG] 근거: outputs/report_newvars_20261022.md a) 요일 상한 5.63백만 원 (fold별 2.26/2.56/12.06).
사전 확인 (학습할 fold가 남았을 때, 하나라도 다르면 학습 안 함):
  (a) 사양 메모가 실험 로그에 있음  (b) 전원 연결  (c) 자체 테스트(selftest.py) 전체 일치
  (d) E4 시드 42 fold1 재현 = 로그 cv3:E4:mirror:fold1 (57.140587M)
  (e) 평가 구간 예보로 만든 예측 프레임(train_final과 같은 방식)에서 is_weekend 결측 0, 값 0·1, 대상일 요일과 일치,
      평가 구간 가용성 검사(validators.check_eval_availability, is_weekend 열) 실패 없음
기준: 저장된 E4 S1·S2 예측 그대로 (재학습 없음, 로그 cv3seed:E4:<세트>:<fold>와 1원 이내 확인). 후보 − E4를 같은 시드 세트끼리 비교.
저장 (덮어쓰지 않음, 행 추가만):
  data/processed/cv3_seedpred_E4wkend_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...]
  outputs/weekend_importance.csv (세트·fold·시드별 피처 gain %·순위), outputs/weekend_fold_times.csv, outputs/weekend_status.txt
  experiment_log.csv  cv3wkend:<세트>:<fold>, memo:주말 피처 판정 (이미 있으면 추가 안 함)

판정: 판정 v2 (CLAUDE.md, rejudge_tiers.tier_v2). 판정 상한 [CAP]에 따라 최고 판정은 리더보드 후보. 운영 모델 E4 유지.
사전 등록 메모 (해석용, 판정 불변): [DIAG] 상한이 fold3에 몰려 있었으므로 fold별 ΔW와 '개선이 fold3에서만 나는지'를 따로 표시.
참고 출력(판정에 안 씀): 봄(대상일 3~5월) 11~15시 묶음 잔차의 주말·평일 중앙값(E4 → 후보), 피처 중요도 순위, 학습 시간.
"""
from __future__ import annotations
import argparse, csv, datetime, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from validators import expected_ts, check_eval_availability, print_result
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, FOLD_NAMES, fmt, ensemble, load_saved, daily_W, pred_path as seed_pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from rejudge_tiers import v2_stats, tier_v2, check_log

TAG = "E4wkend"
CFG = {**E4, "weekend": True}
NEW = [c for c in P.feats_for(CFG) if c not in set(P.feats_for(E4))]
RUN_SETS = ["S1", "S2"]
M = 1e6
CAP = "리더보드 후보"                                 # 판정 상한 메모 (CLAUDE.md [CAP])
SPEC_MEMO = "memo:주말 피처 사양"                     # 실행 전 고정한 사양·판정 규칙 (experiment_log)
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
TIMES = f"{OUTD}/weekend_fold_times.csv"
STATUS = f"{OUTD}/weekend_status.txt"
IMP = f"{OUTD}/weekend_importance.csv"
MEMO_JUDGE = "memo:주말 피처 판정"
SPRING, PEAK = (3, 4, 5), range(11, 16)
LAST = ["시작 전"]                                    # 마지막으로 끝난 단계


def pred_path(s: str, fold: str) -> str:
    return seed_pred_path(TAG, s, fold)


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def print_features() -> None:
    f = P.feats_for(CFG)
    print(f"주말 피처 실험 피처 {len(f)}개 (E4 {len(P.feats_for(E4))}개 + {NEW})", flush=True)


def log_time(s: str, fold: str, sec: float, p0: str, p1: str) -> None:
    new = not os.path.exists(TIMES)
    with open(TIMES, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["finished_at", "set", "fold", "seconds", "duration", "power_start", "power_end"])
        w.writerow([f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", s, fold, round(sec, 1), fmt(sec), p0, p1])


def spec_fixed() -> bool:
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    t = log.loc[log.experiment == SPEC_MEMO, "change"]
    return bool(len(t)) and "is_weekend" in t.iloc[-1] and "판정 v2" in t.iloc[-1] and NEW == ["is_weekend"]


def check_eval_frames(sites: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """(e) 평가 구간 예보로 만든 예측 프레임(train_final과 같은 방식)에서 is_weekend 생성 확인. 이상이 있으면 종료.
    반환: (round 17 프레임의 [site_id, elev] + NEW 열 — 가용성 검사용, 걸린 초)."""
    t0 = time.time()
    idx = expected_ts().as_unit("us")
    base = pd.MultiIndex.from_product([sites.site_id, idx], names=["site_id", "ts"]).to_frame(index=False)
    PE = P.predict_frames(base, sites, P.load_forecasts("test"))
    probs = []
    for r in P.ROUNDS:
        d = PE[r]
        x = d.is_weekend
        want = ((pd.DatetimeIndex(d.ts) - pd.Timedelta(hours=1)).dayofweek >= 5).astype("int8")
        n_nan, vals = int(x.isna().sum()), sorted(pd.unique(x.dropna()).tolist())
        mism = int((x.to_numpy() != want).sum())
        day = d.elev.to_numpy() > 0
        print(f"  평가 구간 round {r} 예측 프레임: {len(d):,}행 (발전소 {d.site_id.nunique()} × {len(idx):,}시각), "
              f"is_weekend 결측 {n_nan}, 값 {vals}, 대상일 요일과 불일치 {mism}, 주말 비율 {x.mean() * 100:.2f}% "
              f"(태양고도>0 행 {x[day].mean() * 100:.2f}%)", flush=True)
        if n_nan or mism or not set(vals) <= {0, 1}:
            probs.append(f"round {r}: 결측 {n_nan}, 불일치 {mism}, 값 {vals}")
    if probs:
        sys.exit(f"[시작 안 함] 평가 구간 is_weekend 생성 이상: {probs}")
    days = pd.Series(P.target_date(PE[17].ts.drop_duplicates())).drop_duplicates()
    print(f"  평가 구간 대상일 {len(days)}일 중 주말 {int(sum(d.weekday() >= 5 for d in days))}일", flush=True)
    return PE[17][["site_id", "elev"] + NEW].copy(), time.time() - t0


def availability(F, ev: pd.DataFrame) -> None:
    """(e) 가용성 검사 R5를 is_weekend 열에 적용 (학습 = E4 학습 행 전체, 평가 = 제출 추론 행). 실패하면 종료."""
    tr = F[17][~F[17].exclude.to_numpy()]
    res, rep = check_eval_availability(tr[NEW], ev[NEW], kinds={c: P.kind_map_for(CFG)[c] for c in NEW},
                                       ev_site=ev.site_id.to_numpy(), ev_used=ev.elev.to_numpy() > 0)
    print("  가용성 검사(R5, is_weekend 열):\n" + rep.to_string(index=False), flush=True)
    print_result(res, "가용성 검사 is_weekend")
    if res.errors:
        sys.exit("[시작 안 함] 평가 구간 가용성 검사 실패")


def precheck(F, gen_raw, smp, smp_df, mirror, log, skip_selftest: bool) -> None:
    """(c) 자체 테스트 전체 일치, (d) E4 시드 42 fold1 재현. 하나라도 다르면 종료 (학습 안 함)."""
    if skip_selftest:
        print("  (자체 테스트는 --skip-selftest로 건너뜀)", flush=True)
    else:
        print("  자체 테스트 실행 (src/selftest.py)", flush=True)
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest.py")],
                           cwd=P.ROOT)
        if r.returncode != 0:
            sys.exit(f"[시작 안 함] 자체 테스트 불일치 (종료 코드 {r.returncode})")
        done("사전 확인: 자체 테스트 전체 일치")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)          # LGB_PARAMS 기본 시드 42 (cv3.py와 같은 경로)
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    d = W - ref
    print(f"  E4 시드 42 {name} 재현: 재실행 {W / M:.6f}M | 로그 {ref / M:.6f}M | 차이 {d:+,.3f}원 "
          f"({fmt(time.time() - tf)}, {power_str()})", flush=True)
    if abs(d) >= 0.5 or round(ref / M, 6) != REPRO_REF_M:
        sys.exit(f"[시작 안 함] E4 시드 42 fold1 재현 실패 (차이 {d:+,.3f}원)")
    done(f"사전 확인: E4 시드 42 fold1 재현 {W / M:.6f}M, 차이 {d:+.3f}원")


def run_fold_imp(cfg, s, seeds, F, gen_raw, start, end, smp, fold):
    """cv3_seedsets.run_fold와 같은 계산 + 시드별 피처 중요도(gain %, 순위)."""
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    day = PR[17][["site_id", "ts"]].copy()
    imp = []
    for sd in seeds:
        kwh, models, feats = P.train_predict({**cfg, "params": {"seed": sd}}, F, PR, tr_mask, smp, return_models=True)
        day[f"kwh_{sd}"] = kwh
        g = pd.Series(models[0].feature_importance("gain"), index=feats)
        g = g / g.sum() * 100
        imp.append(pd.DataFrame({"set": s, "fold": fold, "seed": sd, "feature": g.index, "gain_pct": g.to_numpy(),
                                 "rank": g.rank(ascending=False, method="min").astype(int).to_numpy()}))
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = va.merge(day, on=["site_id", "ts"], how="left")
    cols = [f"kwh_{sd}" for sd in seeds]
    va[cols] = va[cols].fillna(0.0)
    return va, pd.concat(imp, ignore_index=True)


def train(sites, smp, smp_df, mirror, resume: bool, skip_selftest: bool) -> None:
    exist = [p for s in RUN_SETS for f in FOLD_NAMES if os.path.exists(p := pred_path(s, f))]
    if exist and not resume:
        sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
    t0 = time.time()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    todo = [(s, f) for s in RUN_SETS for f in FOLD_NAMES if not os.path.exists(pred_path(s, f))]
    print(f"남은 학습: {len(todo)}개 fold {todo} | {power_str()}", flush=True)
    F = gen_raw = None
    if todo:
        ev, sec = check_eval_frames(sites)
        done(f"사전 확인: 평가 구간 is_weekend 생성 ({fmt(sec)})")
        gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
        gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
        gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
        gen["ts"] = gen.ts.dt.as_unit("us")
        F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
        done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
        availability(F, ev)
        del ev
        done("사전 확인: 평가 구간 가용성 검사(is_weekend) 실패 없음")
        precheck(F, gen_raw, smp, smp_df, mirror, log, skip_selftest)

    for s in RUN_SETS:
        rows = []
        for name, start, end in FOLDS:
            p = pred_path(s, name)
            if os.path.exists(p):
                va = pd.read_parquet(p)
                va["ts"] = va.ts.dt.as_unit("us")
                how = "저장본 사용"
            else:
                tf, p0 = time.time(), power_str()
                va, imp = run_fold_imp(CFG, s, SETS[s], F, gen_raw, start, end, smp, name)
                va.to_parquet(p, index=False)
                imp.to_csv(IMP, mode="a", header=not os.path.exists(IMP), index=False, encoding="utf-8-sig")
                sec, p1 = time.time() - tf, power_str()
                log_time(s, name, sec, p0, p1)
                how = f"{fmt(sec)}, 전원 {p0}→{p1}"
            r = settle(aggregate(ensemble(va, SETS[s]), mirror), smp_df)
            rb = settle(aggregate(ensemble(load_saved("E4", s, name), SETS[s]), mirror), smp_df)
            rows.append((f"cv3wkend:{s}:{name}",
                         f"3구간 {name} | 주말 피처(E4 + is_weekend, 피처 {len(P.feats_for(CFG))}개) "
                         f"시드세트 {s} {SETS[s]} | 구성 mirror",
                         r["S"], r["W"], r["R"], r["AE"]))
            print(f"  {s} {name}: W={r['W'] / M:.3f}M (E4 {rb['W'] / M:.3f}M, ΔW {(r['W'] - rb['W']) / M:+.3f}M) ({how})",
                  flush=True)
            done(f"{s} {name} 학습·저장")
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():
            if int(logged.sum()) != len(rows):
                sys.exit(f"[중단] {s} 로그 행이 일부만 있음 → 확인 필요")
            print(f"  {s} 로그 행은 이미 있음 → 추가 안 함", flush=True)
        else:
            log_experiment(rows)
        done(f"{s} 로그 기록 (누적 {fmt(time.time() - t0)})")


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v, kind="mergesort")
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2)])


def spring_peak(pv: pd.DataFrame, mirror: pd.Series, cap: pd.Series, smp: pd.Series) -> dict:
    """봄(대상일 3~5월) 11~15시 묶음 잔차(실적 − 예측). 주말·평일별 (두 묶음 합쳐):
    잔차 중앙값 % = 잔차 ÷ 그 시각 묶음 가동 설비용량(예측 행이 있는 발전소 합) × 100의 SMP·k 가중 중앙값, W(원), 일수."""
    g = aggregate(pv, mirror)
    op = pv.assign(group=pv.site_id.map(mirror), cap=pv.site_id.map(cap)).groupby(["group", "ts"]).cap.sum()
    g = g.join(op.rename("opcap"), on=["group", "ts"])
    t1 = g.ts - pd.Timedelta(hours=1)
    m = t1.dt.month.isin(SPRING).to_numpy() & g.ts.dt.hour.isin(PEAK).to_numpy()
    wt = g.ts.map(smp).to_numpy() * k_of(g.ts)
    r = (g.actual - g.forecast).to_numpy()
    out = {}
    for lab, wk in (("주말", True), ("평일", False)):
        mm = m & ((t1.dt.dayofweek >= 5).to_numpy() == wk)
        out[lab] = {"잔차 중앙값%": wmedian(r[mm] / g.opcap.to_numpy()[mm] * 100, wt[mm]),
                    "W": float((PENALTY_RATE * wt[mm] * np.abs(r[mm])).sum()),
                    "일수": int(t1[mm].dt.date.nunique())}
    return out


def report(smp, smp_df, mirror, cap, save_memo: bool) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print_features()
    W, D, SP = {}, {}, {}
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            for kind, c in (("cand", TAG), ("base", "E4")):
                pv = ensemble(load_saved(c, s, f), SETS[s])
                W[(kind, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv, mirror, smp)
                assert abs(D[(kind, s, f)].sum() - W[(kind, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
                SP[(kind, s, f)] = spring_peak(pv, mirror, cap, smp)
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    check_log({k: v for k, v in W.items() if k[0] == "base"},
              {("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}, log, "기준 E4")
    print("기준 E4 저장 예측의 fold W = 로그 cv3seed:E4 (1원 이내) 확인", flush=True)

    # fold별·세트별 W, ΔW (사전 등록 메모: fold3에서만 개선인지 표시)
    dw = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in FOLD_NAMES} for s in RUN_SETS}
    dw["평균"] = {f: np.mean([dw[s][f] for s in RUN_SETS]) for f in FOLD_NAMES}
    t = pd.DataFrame([{"세트": s, "fold": f, "E4": W[("base", s, f)] / M, "후보": W[("cand", s, f)] / M,
                       "ΔW": dw[s][f] / M} for s in RUN_SETS for f in FOLD_NAMES])
    print("\n=== fold별 W (백만원), 후보 = E4 + is_weekend ===\n"
          + t.pivot(index="세트", columns="fold", values=["E4", "후보", "ΔW"]).round(3).to_string())
    print("\n=== 사전 등록 메모: 개선(ΔW < 0) fold, fold3에서만 개선인지 (해석용, 판정 불변) ===")
    for s in RUN_SETS + ["평균"]:
        imp_f = [f for f in FOLD_NAMES if dw[s][f] < 0]
        only3 = imp_f == ["fold3"]
        print(f"  {s}: ΔW " + "/".join(f"{dw[s][f] / M:+.3f}" for f in FOLD_NAMES)
              + f" | 개선 fold {imp_f if imp_f else '없음'} | fold3에서만 개선: {'예' if only3 else '아니오'}")

    # 판정 v2
    st = v2_stats(W, D)
    raw = tier_v2(st)
    final = CAP if raw == "채택" else raw
    pct = 100.0
    ok_set = all(v < 0 for v in st["R_set"].values())
    print("\n=== 판정 v2 (fold별 W 변화율 통합, 두 세트 S1·S2) ===")
    print(f"  A (두 세트 평균 ΔW의 3 fold 평균) = {st['A']:+.3f}M")
    print("  fold별 변화율 r = " + ", ".join(f"{f} {v * pct:+.3f}%" for f, v in st["r"].items())
          + f" | R = {st['R'] * pct:+.3f}%")
    print(f"  R 부트스트랩 80번째 백분위 = {st['R_q80'] * pct:+.3f}%, 95번째 백분위 = {st['R_q95'] * pct:+.3f}%")
    print("  세트별 R: " + ", ".join(f"{s} {v * pct:+.3f}%" for s, v in st["R_set"].items()))
    print("  fold 가드 하한(두 세트 평균 ΔW의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {'있음' if st['guard'] else '없음'}")
    print("  조건별 충족:")
    print(f"    [J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} "
          f"| 가드 위반 없음: {not st['guard']}")
    print(f"    [J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not st['guard']}")
    print(f"    [J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    note = " (v2 결과 채택 → 판정 상한으로 리더보드 후보)" if raw == "채택" else ""
    print(f"\n판정 v2 결과: {raw} → 최종 판정: {final}{note}  (최고 판정 '{CAP}', 운영 모델 E4 유지)")

    # 참고: 봄 11~15시 주말·평일 잔차
    print("\n=== (참고) 봄(3~5월) 11~15시 묶음 잔차 중앙값 % (실적 − 예측, 가동 설비용량 대비, SMP·k 가중), E4 → 후보 ===")
    rows = []
    for s in RUN_SETS + ["평균"]:
        for f in FOLD_NAMES:
            ss = RUN_SETS if s == "평균" else [s]
            row = {"세트": s, "fold": f}
            for lab in ("주말", "평일"):
                for kind, nm in (("base", "E4"), ("cand", "후보")):
                    row[f"{lab} {nm}"] = np.mean([SP[(kind, x, f)][lab]["잔차 중앙값%"] for x in ss])
                row[f"{lab} ΔW(백만원)"] = np.mean([SP[("cand", x, f)][lab]["W"] - SP[("base", x, f)][lab]["W"] for x in ss]) / M
            row["주말−평일 E4"] = row["주말 E4"] - row["평일 E4"]
            row["주말−평일 후보"] = row["주말 후보"] - row["평일 후보"]
            row["주말 일수"] = SP[("base", ss[0], f)]["주말"]["일수"]
            rows.append(row)
    print(pd.DataFrame(rows).set_index(["세트", "fold"]).round(3).to_string())

    # 참고: 피처 중요도
    if os.path.exists(IMP):
        im = pd.read_csv(IMP)
        nf = len(P.feats_for(CFG))
        wk = im[im.feature == "is_weekend"].groupby(["set", "fold"]).agg(gain_pct=("gain_pct", "mean"),
                                                                        rank_mean=("rank", "mean"),
                                                                        rank_min=("rank", "min"), rank_max=("rank", "max"))
        print(f"\n=== (참고) is_weekend 피처 중요도 (gain %, 순위는 {nf}개 중, 시드 3개) ===\n" + wk.round(3).to_string())
        f3 = im[im.fold == "fold3"].groupby("feature").gain_pct.mean().sort_values(ascending=False)
        rk = int((f3.index == "is_weekend").argmax()) + 1
        print(f"  fold3 두 세트·시드 평균 gain 기준 is_weekend 순위: {rk}위 / {nf}개 ({f3['is_weekend']:.3f}%)")
        print("  fold3 상위 10: " + ", ".join(f"{k} {v:.1f}" for k, v in f3.head(10).items()))
    if os.path.exists(TIMES):
        print("\n(참고) fold별 학습 시간 (시드 3개, 이 실험)\n" + pd.read_csv(TIMES).to_string(index=False))

    if save_memo:
        if (log.experiment == MEMO_JUDGE).any():
            print(f"\n'{MEMO_JUDGE}' 로그 행은 이미 있음 → 추가 안 함")
        else:
            dws = {s: "/".join(f"{dw[s][f] / M:+.2f}" for f in FOLD_NAMES) for s in RUN_SETS + ["평균"]}
            only3 = [f for f in FOLD_NAMES if dw["평균"][f] < 0] == ["fold3"]
            text = (f"주말 피처(E4 + is_weekend, 피처 {len(P.feats_for(CFG))}개, src/cv3_weekend.py): "
                    f"판정 v2 {raw} → 최종 {final}. A {st['A']:+.2f}M, R {st['R'] * pct:+.3f}%, "
                    f"R 80번째 {st['R_q80'] * pct:+.3f}%, R 95번째 {st['R_q95'] * pct:+.3f}%, "
                    f"R_S1 {st['R_set']['S1'] * pct:+.3f}%, R_S2 {st['R_set']['S2'] * pct:+.3f}%, "
                    f"가드 {'위반' if st['guard'] else '위반 없음'}. ΔW S1 {dws['S1']}, S2 {dws['S2']}, 두 세트 평균 {dws['평균']}. "
                    f"사전 등록 메모(해석용): 두 세트 평균 기준 fold3에서만 개선 {'예' if only3 else '아니오'}. "
                    f"사양·판정은 실행 전 고정({SPEC_MEMO}). 운영 모델 E4 유지, 제출 파일 생성 안 함.")
            log_experiment([(MEMO_JUDGE, text, "NA", "NA", "NA", "NA")])
            print(f"\n'{MEMO_JUDGE}' 로그 행 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    cap = sites.set_index("site_id").capacity_kw
    if not a.report_only:
        print_features()
        if not spec_fixed():
            sys.exit(f"[시작 안 함] 실험 로그에 '{SPEC_MEMO}'(is_weekend 정의, 판정 v2)가 없음 → 실행 전에 고정할 것")
        done("사전 확인: 사양이 실험 로그에 고정돼 있음")
        if on_ac_power() is not True:
            sys.exit(f"[시작 안 함] 전원 상태: {power_str()} → 전원을 연결하고 다시 실행")
        done(f"사전 확인: 전원 ({power_str()})")
        train(sites, smp, smp_df, mirror, a.resume, a.skip_selftest)
    report(smp, smp_df, mirror, cap, save_memo=not a.report_only)
    done("보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    ap.add_argument("--skip-selftest", action="store_true", help="사전 확인에서 자체 테스트만 건너뜀 (직전에 따로 돌렸을 때)")
    a = ap.parse_args()
    mode = "보고만" if a.report_only else ("이어서" if a.resume else "새로")
    status(f"시작 ({mode})")
    try:
        run(a)
    except SystemExit as e:
        if e.code not in (None, 0):
            status(f"중단: {e.code}")
        raise
    except BaseException as e:
        status(f"오류로 중단: {type(e).__name__}: {e}")
        with open(STATUS, "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc() + "\n")
        raise
    status("완료")


if __name__ == "__main__":
    main()
