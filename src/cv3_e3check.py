"""E4 vs E3 재검증: 예전 feat:E3 설정을 시드 세트 S1·S2 × 3구간(mirror)으로 다시 학습해 E4 저장본과 판정 v2 방식으로 비교.

    python src/cv3_seedsets.py                  # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_e3check.py                   # 사전 확인 → 학습 → 보고
    python src/cv3_e3check.py --resume          # 중단된 실행 이어서 (사전 확인은 다시 함)
    python src/cv3_e3check.py --report-only     # 저장된 예측으로 보고만

E3 = 예전 feat:E3 (src/exp_features.py, experiment_log feat:E3) 설정 그대로:
  {mode: per_round, m2, cs, ctx, weight: smpkcap} → round 17 프레임 모델과 round 10 프레임 모델을 따로 학습해 예측 평균.
  피처 46개씩 (예보 원값 14 + 태양기하·달력·설비용량·위경도 9 + _m2 14 + 청천일사 3 + 문맥 lead1·day·fleet 6).
  피처 생성 시각은 E4와 같음: round 10·17 = D-1 10·17시 발행 예보, 나머지는 결정적/정적 값 → 예측 시점에 사용 가능.
  train_predict 시작 시 누출 검사(leakcheck, round 10·17 프레임 각각)를 통과해야 학습함.
해석 기준 (2026-10-08 실행 전 고정, experiment_log "memo:E4 vs E3 재검증 해석 기준"):
  비교 = 판정 v2 계산 방식으로 'E4 − E3' (E4를 후보, E3를 기준으로 rejudge_tiers.v2_stats·tier_v2)
  tier_v2 = 채택 또는 리더보드 후보 → "E4 선택 재확인"
            차이 없음(유지)        → "E4 선택 근거 불확실(운영은 E4 유지)"
            기각                   → "재검토 필요" (보고만 하고 멈춤, A의 부호를 함께 보고)
사전 확인 (학습할 fold가 남았을 때, 하나라도 다르면 학습 안 함):
  (a) 해석 기준 메모가 실험 로그에 있음  (b) 전원 연결  (c) 자체 테스트 전체 일치
  (d) E4 시드 42 fold1 재현 = 로그 cv3:E4:mirror:fold1 (57.140587M)
저장 (덮어쓰지 않음, 행 추가만):
  data/processed/cv3_seedpred_E3pr_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...]
  outputs/e3check_fold_times.csv, outputs/e3check_status.txt
  experiment_log.csv  cv3e3:<세트>:<fold>, memo:E4 vs E3 재검증 결과 (이미 있으면 추가 안 함)
"""
from __future__ import annotations
import argparse, csv, datetime, os, subprocess, sys, time, traceback
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, FOLD_NAMES, fmt, run_fold, ensemble, load_saved, daily_W
from cv3_blend_seedsets import on_ac_power, power_str
from rejudge_tiers import v2_stats, tier_v2, check_log

TAG = "E3pr"
CFG = {"mode": "per_round", "m2": True, "cs": True, "ctx": True, "weight": "smpkcap"}    # feat:E3 그대로
RUN_SETS = ["S1", "S2"]
M = 1e6
RULE_MEMO = "memo:E4 vs E3 재검증 해석 기준"
INTERP = {"채택": "E4 선택 재확인", "리더보드 후보": "E4 선택 재확인",
          "차이 없음(유지)": "E4 선택 근거 불확실(운영은 E4 유지)", "기각": "재검토 필요"}
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
TIMES = f"{OUTD}/e3check_fold_times.csv"
STATUS = f"{OUTD}/e3check_status.txt"
MEMO_RESULT = "memo:E4 vs E3 재검증 결과"
LAST = ["시작 전"]                                    # 마지막으로 끝난 단계


def pred_path(s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}.parquet"


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def log_time(s: str, fold: str, sec: float, p0: str, p1: str) -> None:
    new = not os.path.exists(TIMES)
    with open(TIMES, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["finished_at", "set", "fold", "seconds", "duration", "power_start", "power_end"])
        w.writerow([f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", s, fold, round(sec, 1), fmt(sec), p0, p1])


def rule_fixed() -> bool:
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    t = log.loc[log.experiment == RULE_MEMO, "change"]
    return bool(len(t)) and "per_round" in t.iloc[-1] and "재검토 필요" in t.iloc[-1]


def print_config() -> None:
    f = P.feats_for(CFG)
    print(f"E3 설정 {CFG} | 피처 {len(f)}개 × round 10·17 모델 2개 (예측 평균)\n  피처: {f}", flush=True)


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
        gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
        gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
        gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
        gen["ts"] = gen.ts.dt.as_unit("us")
        F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
        done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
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
                va = run_fold(CFG, SETS[s], F, gen_raw, start, end, smp)
                va.to_parquet(p, index=False)
                sec, p1 = time.time() - tf, power_str()
                log_time(s, name, sec, p0, p1)
                how = f"{fmt(sec)}, 전원 {p0}→{p1}"
            r = settle(aggregate(ensemble(va, SETS[s]), mirror), smp_df)
            rb = settle(aggregate(ensemble(load_saved("E4", s, name), SETS[s]), mirror), smp_df)
            rows.append((f"cv3e3:{s}:{name}",
                         f"3구간 {name} | E3 재검증(feat:E3 설정 per_round, 피처 {len(P.feats_for(CFG))}개 × round 10·17 모델) "
                         f"시드세트 {s} {SETS[s]} | 구성 mirror",
                         r["S"], r["W"], r["R"], r["AE"]))
            print(f"  {s} {name}: E3 W={r['W'] / M:.3f}M (E4 {rb['W'] / M:.3f}M, E4 − E3 {(rb['W'] - r['W']) / M:+.3f}M) ({how})",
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


def report(smp, smp_df, mirror, save_memo: bool) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print_config()
    W, D = {}, {}                                    # cand = E4, base = E3
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            for kind, c in (("cand", "E4"), ("base", TAG)):
                pv = ensemble(load_saved(c, s, f), SETS[s])
                W[(kind, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv, mirror, smp)
                assert abs(D[(kind, s, f)].sum() - W[(kind, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    check_log({k: v for k, v in W.items() if k[0] == "cand"},
              {("cand", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}, log, "E4 저장본")
    print("E4 저장 예측의 fold W = 로그 cv3seed:E4 (1원 이내) 확인", flush=True)

    t = pd.DataFrame([{"세트": s, "fold": f, "E3": W[("base", s, f)] / M, "E4": W[("cand", s, f)] / M,
                       "E4−E3": (W[("cand", s, f)] - W[("base", s, f)]) / M} for s in RUN_SETS for f in FOLD_NAMES])
    print("\n=== fold별 W (백만원), E4 − E3 (음수 = E4가 좋음) ===\n"
          + t.pivot(index="세트", columns="fold", values=["E3", "E4", "E4−E3"]).round(3).to_string())

    st = v2_stats(W, D)
    raw = tier_v2(st)
    interp = INTERP[raw]
    pct = 100.0
    print("\n=== 판정 v2 계산 방식 (후보 = E4, 기준 = E3, 두 세트 S1·S2) ===")
    print(f"  A (두 세트 평균 E4 − E3, 3 fold 평균) = {st['A']:+.3f}M")
    print("  fold별 변화율 r = " + ", ".join(f"{f} {v * pct:+.3f}%" for f, v in st["r"].items())
          + f" | R = {st['R'] * pct:+.3f}%")
    print(f"  R 부트스트랩 80번째 백분위 = {st['R_q80'] * pct:+.3f}%, 95번째 백분위 = {st['R_q95'] * pct:+.3f}%")
    print("  세트별 R: " + ", ".join(f"{s} {v * pct:+.3f}%" for s, v in st["R_set"].items()))
    print("  fold 가드 하한(두 세트 평균 ΔW 합의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {'있음' if st['guard'] else '없음'}")
    if os.path.exists(TIMES):
        print("\n(참고) fold별 학습 시간 (시드 3개, 이 실험)\n" + pd.read_csv(TIMES).to_string(index=False))
    sign = "E4가 평균적으로 좋음(A<0)" if st["A"] < 0 else "E3가 평균적으로 좋음(A>0)" if st["A"] > 0 else "A=0"
    print(f"\ntier_v2 결과: {raw} → 해석: {interp}  ({sign})")

    if save_memo:
        if (log.experiment == MEMO_RESULT).any():
            print(f"\n'{MEMO_RESULT}' 로그 행은 이미 있음 → 추가 안 함")
        else:
            dws = {s: "/".join(f"{(W[('cand', s, f)] - W[('base', s, f)]) / M:+.2f}" for f in FOLD_NAMES) for s in RUN_SETS}
            text = (f"E4 vs E3 재검증(E3 = feat:E3 per_round): tier_v2 {raw} → {interp} ({sign}). "
                    f"A(E4−E3) {st['A']:+.2f}M, R {st['R'] * pct:+.3f}%, R 80번째 {st['R_q80'] * pct:+.3f}%, "
                    f"R 95번째 {st['R_q95'] * pct:+.3f}%, R_S1 {st['R_set']['S1'] * pct:+.3f}%, "
                    f"R_S2 {st['R_set']['S2'] * pct:+.3f}%, 가드 {'위반' if st['guard'] else '위반 없음'}. "
                    f"E4−E3 S1 {dws['S1']}, S2 {dws['S2']}. 해석 기준은 실행 전 고정(memo:E4 vs E3 재검증 해석 기준).")
            log_experiment([(MEMO_RESULT, text, "NA", "NA", "NA", "NA")])
            print(f"\n'{MEMO_RESULT}' 로그 행 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        print_config()
        if not rule_fixed():
            sys.exit(f"[시작 안 함] 실험 로그에 '{RULE_MEMO}'가 없음 → 실행 전에 고정할 것")
        done("사전 확인: 해석 기준이 실험 로그에 고정돼 있음")
        if on_ac_power() is not True:
            sys.exit(f"[시작 안 함] 전원 상태: {power_str()} → 전원을 연결하고 다시 실행")
        done(f"사전 확인: 전원 ({power_str()})")
        train(sites, smp, smp_df, mirror, a.resume, a.skip_selftest)
    report(smp, smp_df, mirror, save_memo=not a.report_only)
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
