"""E4-noBr10 실험: E4에서 B 예보 round 10 관련 피처(wb_*_r10, wb_*_d)를 뺀 모델. 시드 세트 S1·S2, 3구간, mirror.

    python src/cv3_seedsets.py                  # 선행: 기준 E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_nobr10.py                    # 사전 확인 → 학습 → 보고
    python src/cv3_nobr10.py --resume           # 중단된 실행 이어서 (사전 확인은 다시 함)
    python src/cv3_nobr10.py --report-only      # 저장된 예측으로 보고만

아이디어 출처: B 예보 round 10과 round 17 값이 2022-05~2024-12에 대부분 같고(CLAUDE.md 주의사항), 평가 구간에서는 다름
  → 학습 때 거의 복사본이던 B round 10 피처가 평가 구간에서 다르게 들어가는 위험을 없앤 모델. 최고 판정은 리더보드 후보.
바꾸는 것 하나: 피처. E4 84개에서 wb_*_r10 21개 + wb_cloud_m2_d·wb_uv_idx_m2_d를 뺀 61개 (cfg "drop_cols").
  E4 피처의 부분집합이라 새 열 없음. 피처 생성 시각은 E4와 같음: round 10·17 = D-1 10·17시 발행 예보,
  태양기하·달력·설비용량·위경도·청천일사 = 결정적/정적 값 → 예측 시점(D-1 17:00)에 사용 가능.
  train_predict 시작 시 누출 검사(leakcheck)를 통과해야 학습함. 파라미터·가중치·학습 행은 E4와 같음.
사전 확인 (학습할 fold가 남았을 때, 하나라도 다르면 학습 안 함):
  (a) 전원 연결  (b) 자체 테스트(selftest.py) 전체 일치  (c) E4 시드 42 fold1 재현 = 로그 cv3:E4:mirror:fold1 (57.140587M)
  (d) CLAUDE.md에 이 실험의 판정 규칙("E4-noBr10 판정")이 실행 전에 고정돼 있음
기준: 저장된 E4 S1·S2 예측 그대로 (재학습 없음, 로그 W와 1원 이내 확인). 후보 − E4를 같은 시드 세트끼리 짝지어 비교.
저장 (덮어쓰지 않음, 행 추가만):
  data/processed/cv3_seedpred_E4nobr10_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...]
  outputs/nobr10_fold_times.csv  fold별 학습 시간·전원 상태
  outputs/nobr10_status.txt      시작·완료·중단(원인, 마지막으로 끝난 단계)
  experiment_log.csv             memo:E4-noBr10 피처 목록, cv3nobr10:<세트>:<fold>, memo:E4-noBr10 판정 (이미 있으면 추가 안 함)

판정 (CLAUDE.md "E4-noBr10 판정", 2026-10-08 실행 전 고정):
  기준 1 (전체 비열등성): 두 시드 세트 평균 ΔW(3 fold 평균) ≤ +0.5백만 원 + 판정 v2 fold 가드 위반 없음
         (rejudge_tiers.v2_stats: fold별 두 세트 평균 ΔW 합의 날짜 부트스트랩 5번째 백분위 > 0 인 fold가 있으면 위반)
  기준 2 (실전 모사 구간): fold3 검증 중 대상일 2025-01-01~2025-05-31만으로 계산한 두 세트 평균 ΔW ≤ 0
         (날짜 부트스트랩 90% 구간은 함께 보고만, 판정에 안 씀. 1000회, rng 시드 42)
  둘 다 통과 → 리더보드 후보(강건성), 하나라도 실패 → 차이 없음(유지). 채택 불가 (운영 모델 E4 유지).
참고 출력(판정에 안 씀): fold별 W, 2025-01~05 구간의 E4·후보 W, 2025-01~05 구간의 월별 ΔW, fold별 학습 시간.
"""
from __future__ import annotations
import argparse, csv, datetime, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, N_BOOT, BOOT_SEED, FOLD_NAMES, fmt, run_fold, ensemble, load_saved, daily_W
from cv3_blend_seedsets import on_ac_power, power_str
from rejudge_tiers import v2_stats, check_log

TAG = "E4nobr10"
DROP = [c for c in P.feats_for(E4) if c.startswith("wb_") and (c.endswith("_r10") or c.endswith("_d"))]
CFG = {**E4, "drop_cols": DROP}
RUN_SETS = ["S1", "S2"]
M = 1e6
MARGIN_M = 0.5                                       # 기준 1: 두 세트 평균 ΔW ≤ +0.5백만 원
WIN = (datetime.date(2025, 1, 1), datetime.date(2025, 5, 31))   # 기준 2: fold3 안의 대상일 구간
WIN_FOLD = "fold3"
VERDICT_PASS, VERDICT_FAIL = "리더보드 후보(강건성)", "차이 없음(유지)"
RULE_KEY = "E4-noBr10 판정 (비열등성, 2026-10-08 실행 전 고정"
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
TIMES = f"{OUTD}/nobr10_fold_times.csv"
STATUS = f"{OUTD}/nobr10_status.txt"
MEMO_FEATS, MEMO_JUDGE = "memo:E4-noBr10 피처 목록", "memo:E4-noBr10 판정"
LAST = ["시작 전"]                                    # 마지막으로 끝난 단계


def pred_path(s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}.parquet"


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def print_features() -> None:
    f = P.feats_for(CFG)
    print(f"E4-noBr10 피처 {len(f)}개 (E4 {len(P.feats_for(E4))}개 − {len(DROP)}개)\n  뺀 열: {DROP}\n  전체: {f}", flush=True)


def log_features(log: pd.DataFrame) -> None:
    if (log.experiment == MEMO_FEATS).any():
        print(f"  '{MEMO_FEATS}' 로그 행은 이미 있음 → 추가 안 함", flush=True)
        return
    f = P.feats_for(CFG)
    text = (f"E4-noBr10 피처 {len(f)}개 = E4 {len(P.feats_for(E4))}개 − B round 10 관련 {len(DROP)}개. "
            f"뺀 열: {', '.join(DROP)}. 전체 목록: {', '.join(f)}")
    log_experiment([(MEMO_FEATS, text, "NA", "NA", "NA", "NA")])


def log_time(s: str, fold: str, sec: float, p0: str, p1: str) -> None:
    new = not os.path.exists(TIMES)
    with open(TIMES, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["finished_at", "set", "fold", "seconds", "duration", "power_start", "power_end"])
        w.writerow([f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", s, fold, round(sec, 1), fmt(sec), p0, p1])


def rule_fixed() -> bool:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        return RULE_KEY in fh.read()


def precheck(F, gen_raw, smp, smp_df, mirror, log, skip_selftest: bool) -> None:
    """(b) 자체 테스트 전체 일치, (c) E4 시드 42 fold1 재현. 하나라도 다르면 종료 (학습 안 함)."""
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
        log_features(log)
        done("피처 목록 기록")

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
            rows.append((f"cv3nobr10:{s}:{name}",
                         f"3구간 {name} | E4-noBr10(E4 − B round 10 관련 {len(DROP)}개, 피처 {len(P.feats_for(CFG))}개) "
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


def in_win(D: pd.Series) -> pd.Series:
    idx = pd.Index(D.index)
    return D[(idx >= WIN[0]) & (idx <= WIN[1])]


def report(smp, smp_df, mirror, save_memo: bool) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print_features()
    W, D = {}, {}
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            for kind, c in (("cand", TAG), ("base", "E4")):
                pv = ensemble(load_saved(c, s, f), SETS[s])
                W[(kind, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv, mirror, smp)
                assert abs(D[(kind, s, f)].sum() - W[(kind, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    check_log({k: v for k, v in W.items() if k[0] == "base"},
              {("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}, log, "기준 E4")
    print("기준 E4 저장 예측의 fold W = 로그 cv3seed:E4 (1원 이내) 확인", flush=True)

    # 참고: fold별 W
    t = pd.DataFrame([{"세트": s, "fold": f, "E4": W[("base", s, f)] / M, "후보": W[("cand", s, f)] / M,
                       "ΔW": (W[("cand", s, f)] - W[("base", s, f)]) / M} for s in RUN_SETS for f in FOLD_NAMES])
    print("\n=== (참고) fold별 W (백만원), 후보 = E4-noBr10 ===\n"
          + t.pivot(index="세트", columns="fold", values=["E4", "후보", "ΔW"]).round(3).to_string())

    # 기준 1
    st = v2_stats(W, D)
    pass1 = st["A"] <= MARGIN_M and not st["guard"]
    print("\n=== 기준 1 (전체 비열등성): 두 세트 평균 ΔW ≤ +0.5백만 원 + 판정 v2 fold 가드 위반 없음 ===")
    print(f"  두 세트 평균 ΔW(3 fold 평균) A = {st['A']:+.3f}M (기준 ≤ +{MARGIN_M}M)")
    print("  fold 가드 하한(두 세트 평균 ΔW 합의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {'있음' if st['guard'] else '없음'}")
    print(f"  세트별 3 fold 평균 ΔW: " + ", ".join(
        f"{s} {np.mean([(W[('cand', s, f)] - W[('base', s, f)]) / M for f in FOLD_NAMES]):+.3f}M" for s in RUN_SETS))
    print(f"  → 기준 1 {'통과' if pass1 else '실패'}")

    # 기준 2
    win = {s: (in_win(D[("cand", s, WIN_FOLD)]), in_win(D[("base", s, WIN_FOLD)])) for s in RUN_SETS}
    dw = {s: float((c.sum() - b.sum()) / M) for s, (c, b) in win.items()}
    A2 = float(np.mean(list(dw.values())))
    x = np.mean([(c - b).to_numpy() for c, b in win.values()], axis=0) / M        # 두 세트 평균 일별 ΔW
    rng = np.random.default_rng(BOOT_SEED)
    reps = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].sum(axis=1)
    lo, hi = np.percentile(reps, [5, 95])
    pass2 = A2 <= 0
    n_days = len(x)
    print(f"\n=== 기준 2 (실전 모사 구간): {WIN_FOLD} 검증 중 대상일 {WIN[0]}~{WIN[1]} ({n_days}일), 두 세트 평균 ΔW ≤ 0 ===")
    print(f"  세트별 ΔW: " + ", ".join(f"{s} {v:+.3f}M" for s, v in dw.items()) + f" | 두 세트 평균 {A2:+.3f}M")
    print(f"  날짜 부트스트랩 90% 구간 (참고, 판정에 안 씀): [{lo:+.3f}, {hi:+.3f}]M")
    print(f"  → 기준 2 {'통과' if pass2 else '실패'}")

    # 참고: 2025-01~05 구간의 E4·후보 W, 월별 ΔW
    rows = []
    for s, (c, b) in win.items():
        rows.append({"세트": s, "E4 W": b.sum() / M, "후보 W": c.sum() / M, "ΔW": (c.sum() - b.sum()) / M})
    print("\n=== (참고) 2025-01~05 구간 W (백만원) ===\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    mon = {}
    for s, (c, b) in win.items():
        d = (c - b) / M
        mon[s] = d.groupby(pd.to_datetime(pd.Index(d.index)).strftime("%Y-%m")).sum()
    mt = pd.DataFrame(mon)
    mt["두 세트 평균"] = mt.mean(axis=1)
    print("\n=== (참고) 2025-01~05 구간 월별 ΔW (백만원) ===\n" + mt.round(3).to_string())
    if os.path.exists(TIMES):
        print("\n(참고) fold별 학습 시간 (시드 3개, 이 실험)\n" + pd.read_csv(TIMES).to_string(index=False))

    final = VERDICT_PASS if (pass1 and pass2) else VERDICT_FAIL
    print(f"\n최종 판정: {final}  (기준 1 {'통과' if pass1 else '실패'}, 기준 2 {'통과' if pass2 else '실패'}; "
          f"채택 불가, 운영 모델 E4 유지)")

    if save_memo:
        if (log.experiment == MEMO_JUDGE).any():
            print(f"\n'{MEMO_JUDGE}' 로그 행은 이미 있음 → 추가 안 함")
        else:
            dws = {s: "/".join(f"{(W[('cand', s, f)] - W[('base', s, f)]) / M:+.2f}" for f in FOLD_NAMES) for s in RUN_SETS}
            text = (f"E4-noBr10(B round 10 관련 {len(DROP)}개 제외, 피처 {len(P.feats_for(CFG))}개): 최종 {final}. "
                    f"기준 1: 두 세트 평균 ΔW {st['A']:+.2f}M (≤ +{MARGIN_M}), fold 가드 "
                    f"{'위반' if st['guard'] else '위반 없음'} → {'통과' if pass1 else '실패'}. "
                    f"기준 2: {WIN[0]}~{WIN[1]} 두 세트 평균 ΔW {A2:+.2f}M (≤ 0), 90% 구간 [{lo:+.2f}, {hi:+.2f}] "
                    f"→ {'통과' if pass2 else '실패'}. ΔW S1 {dws['S1']}, S2 {dws['S2']}. "
                    f"판정 규칙은 CLAUDE.md에 실행 전 고정. 채택 불가, 운영 모델 E4 유지.")
            log_experiment([(MEMO_JUDGE, text, "NA", "NA", "NA", "NA")])
            print(f"\n'{MEMO_JUDGE}' 로그 행 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        print_features()
        if not rule_fixed():
            sys.exit("[시작 안 함] CLAUDE.md에 'E4-noBr10 판정' 규칙이 없음 → 실행 전에 고정할 것")
        done("사전 확인: 판정 규칙이 CLAUDE.md에 고정돼 있음")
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
