"""A 예보 중심 모델 실험: E4에서 B 예보 피처를 wb_cloud·wb_precip_prob 계열만 남김. 시드 세트 S1·S2, 3구간, mirror.

    python src/cv3_seedsets.py                  # 선행: 기준 E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_acenter.py                   # 사전 확인 → 학습 → 보고
    python src/cv3_acenter.py --resume          # 중단된 실행 이어서 (사전 확인은 다시 함)
    python src/cv3_acenter.py --report-only     # 저장된 예측으로 보고만

아이디어 출처: A·B 결합 실험에서 B 전용이 모든 fold에서 크게 나빴던 결과를 보고 나옴 → 최고 판정은 "리더보드 후보" (채택 불가).
바꾸는 것 하나: 피처. B 쪽은 wb_cloud 계열(원값·_m2·_lead1·_day·_fleet와 각 _r10, _m2_d)과 wb_precip_prob 계열
  (원값·_m2와 각 _r10), ghi_cs_clr_b만 남기고 나머지 wb_*는 뺌 (pipeline.b_keep_feats). E4 피처의 부분집합이라 새 열 없음
  (E4에 없는 _d0·wb_precip_prob_m2_d 등은 추가하지 않음). A 피처·공통 피처·파라미터·가중치·학습 행은 E4와 같음.
  피처 생성 시각은 E4와 같음: round 10·17 = D-1 10·17시 발행 예보, 태양기하·달력·설비용량·위경도·청천일사 = 결정적/정적 값
  → 예측 시점(D-1 17:00)에 사용 가능. train_predict 시작 시 누출 검사(leakcheck)를 다시 통과해야 학습함.
사전 확인 (학습할 fold가 남았을 때, 하나라도 다르면 학습 안 함):
  (a) 전원 연결 (배터리면 시작 안 함)  (b) 자체 테스트(selftest.py) 전체 일치
  (c) E4 시드 42 fold1 재현: mirror W = 로그 cv3:E4:mirror:fold1 (57.140587M), 0원 차이 (|차이| < 0.5원)
기준: 저장된 E4 S1·S2 예측 그대로 (재학습 없음). 후보 − E4를 같은 시드 세트끼리 짝지어 비교.
저장 (덮어쓰지 않음, 행 추가만):
  data/processed/cv3_seedpred_E4acen_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...]
  outputs/acenter_fold_times.csv  fold별 학습 시간·전원 상태
  outputs/acenter_status.txt      시작·완료·중단(원인, 마지막으로 끝난 단계)
  experiment_log.csv              memo:A 중심 피처 목록, cv3acen:<세트>:<fold>, memo:A 중심 판정 (이미 있으면 추가 안 함)
학습 중 느려지거나 배터리로 바뀌어도 멈추지 않음 (fold별 시간·전원 상태만 기록).

판정 (실행 전에 고정):
  (1) 시드 세트 규칙: S1·S2 각각 3 fold 중 2개 이상 W 감소 + 3 fold 평균 ΔW < 0
      + 날짜 단위 부트스트랩(fold별 날짜 복원추출, 1000회, rng 시드 42) 90% 구간 상한 < 0
  (2) 판정 단계 규칙 (CLAUDE.md, rejudge_tiers.tier): 채택 / 리더보드 후보 / 차이 없음(유지) / 기각
  상한: (2)가 "채택"이면 "리더보드 후보"로 낮춤 (운영 모델 E4 유지).
참고 출력(판정에 안 씀): fold별 W (E4, 후보), 맑은 날(17시 예보 운량 < 30) 11~15시 편향(%, 장애 제외), fold별 학습 시간.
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
from diag_sameday_split import day_cloud, bad_rows
from rejudge_tiers import seed_rule, tier

B_KEEP = ["wb_cloud", "wb_precip_prob"]
CFG = {**E4, "b_keep": B_KEEP}
TAG = "E4acen"
RUN_SETS = ["S1", "S2"]
CAP = "리더보드 후보"                                 # 이 실험의 최고 판정
M = 1e6
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
TIMES = f"{OUTD}/acenter_fold_times.csv"
STATUS = f"{OUTD}/acenter_status.txt"
MEMO_FEATS, MEMO_JUDGE = "memo:A 중심 피처 목록", "memo:A 중심 판정"
LAST = ["시작 전"]                                    # 마지막으로 끝난 단계


def pred_path(s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}.parquet"


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def feature_lists() -> tuple[list[str], list[str]]:
    """(후보 피처, E4에서 빠진 피처)."""
    e4, cand = P.feats_for(E4), P.feats_for(CFG)
    return cand, [c for c in e4 if c not in cand]


def print_features() -> None:
    cand, dropped = feature_lists()
    wb = [c for c in cand if c.startswith("wb_")]
    print(f"A 중심 피처 {len(cand)}개 (E4 {len(P.feats_for(E4))}개 − wb_* {len(dropped)}개)\n"
          f"  남긴 wb_* {len(wb)}개 + ghi_cs_clr_b: {wb}\n  전체: {cand}\n  뺀 열: {dropped}", flush=True)


def log_features(log: pd.DataFrame) -> None:
    if (log.experiment == MEMO_FEATS).any():
        print(f"  '{MEMO_FEATS}' 로그 행은 이미 있음 → 추가 안 함", flush=True)
        return
    cand, dropped = feature_lists()
    wb = [c for c in cand if c.startswith("wb_")]
    text = (f"A 중심 모델(E4 − B 예보 일부) 피처 {len(cand)}개 = E4 {len(P.feats_for(E4))}개 − wb_* {len(dropped)}개. "
            f"남긴 wb_* {len(wb)}개: {', '.join(wb)} (+ ghi_cs_clr_b). 뺀 열: {', '.join(dropped)}. "
            f"전체 목록: {', '.join(cand)}")
    log_experiment([(MEMO_FEATS, text, "NA", "NA", "NA", "NA")])


def log_time(s: str, fold: str, sec: float, p0: str, p1: str) -> None:
    new = not os.path.exists(TIMES)
    with open(TIMES, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["finished_at", "set", "fold", "seconds", "duration", "power_start", "power_end"])
        w.writerow([f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", s, fold, round(sec, 1), fmt(sec), p0, p1])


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
            rows.append((f"cv3acen:{s}:{name}",
                         f"3구간 {name} | A 중심(E4 − wb_* 일부, B는 {'·'.join(B_KEEP)} 계열 + ghi_cs_clr_b, "
                         f"피처 {len(P.feats_for(CFG))}개) 시드세트 {s} {SETS[s]} | 구성 mirror",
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


def report(sites, smp, smp_df, mirror, save_memo: bool) -> None:
    pd.set_option("display.width", 250)
    print_features()
    W, D, clear_bias = {}, {}, []
    bad = bad_rows()
    cloud = day_cloud()
    cap = sites.set_index("site_id").capacity_kw
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            for kind, pv in (("E4", ensemble(load_saved("E4", s, f), SETS[s])),
                             ("후보", ensemble(load_saved(TAG, s, f), SETS[s]))):
                W[(kind, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv, mirror, smp)
                x = pv.merge(bad, on=["site_id", "ts"], how="left")
                x = x[x["drop"].isna() & x.ts.dt.hour.between(11, 15)]
                x = x[P.target_date(x.ts).map(cloud).to_numpy() < 30]
                clear_bias.append({"세트": s, "fold": f, "모델": kind,
                                   "편향%": (x.kwh - x.energy).sum() / x.site_id.map(cap).sum() * 100})

    t = pd.DataFrame([{"세트": s, "fold": f, "E4": W[("E4", s, f)] / M, "후보": W[("후보", s, f)] / M}
                      for s in RUN_SETS for f in FOLD_NAMES])
    t["ΔW"] = t.후보 - t.E4
    print("\n=== (참고) fold별 W (백만원), 후보 = A 중심 모델 ===\n"
          + t.pivot(index="세트", columns="fold", values=["E4", "후보", "ΔW"]).round(3).to_string())

    rng = np.random.default_rng(BOOT_SEED)
    rows, sets = [], {}
    for s in RUN_SETS:
        dW = [(W[("후보", s, f)] - W[("E4", s, f)]) / M for f in FOLD_NAMES]
        reps = np.zeros(N_BOOT)
        for f in FOLD_NAMES:
            a, b = D[("후보", s, f)], D[("E4", s, f)]
            assert a.index.equals(b.index)
            dd = (a - b).to_numpy() / M
            reps += dd[rng.integers(0, len(dd), size=(N_BOOT, len(dd)))].sum(axis=1) / len(FOLD_NAMES)
        lo, hi = np.percentile(reps, [5, 95])
        sets[s] = {"dW": dW, "hi": hi}
        rows.append({"세트": s, **{f"ΔW {f}": v for f, v in zip(FOLD_NAMES, dW)}, "감소 fold": sum(d < 0 for d in dW),
                     "평균 ΔW": float(np.mean(dW)), "90% 하한": lo, "90% 상한": hi, "시드 세트 규칙": seed_rule(dW, hi)})
    r = pd.DataFrame(rows).set_index("세트")
    print("\n=== 후보 − E4 (같은 시드 세트), ΔW 백만원, 평균 ΔW의 날짜 부트스트랩 90% 구간 ===\n" + r.round(3).to_string())
    avg = float(r["평균 ΔW"].mean())
    raw = tier(sets)
    final = CAP if raw == "채택" else raw
    note = " (규칙상 채택 조건 충족 → 상한 적용)" if raw == "채택" else ""
    print(f"\n판정 단계 규칙 결과: {raw} → 최종 판정: {final}{note}  (두 세트 평균 ΔW {avg:+.3f}M, "
          f"시드 세트 규칙 S1 {bool(r.loc['S1', '시드 세트 규칙'])} / S2 {bool(r.loc['S2', '시드 세트 규칙'])}; "
          f"최고 판정 '{CAP}', 운영 모델 E4 유지)")

    cb = pd.DataFrame(clear_bias).groupby(["fold", "모델"])["편향%"].mean().unstack("모델")[["E4", "후보"]]
    cb["차이(%p)"] = cb.후보 - cb.E4
    print("\n(참고) 맑은 날(17시 예보 운량 < 30) 11~15시 편향 %, 장애 제외, S1·S2 평균\n" + cb.round(3).to_string())
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES)
        print("\n(참고) fold별 학습 시간 (시드 3개, 이 실험)\n" + tm.to_string(index=False))

    if save_memo:
        log = pd.read_csv(f"{OUTD}/experiment_log.csv")
        if (log.experiment == MEMO_JUDGE).any():
            print(f"\n'{MEMO_JUDGE}' 로그 행은 이미 있음 → 추가 안 함")
        else:
            text = (f"A 중심 모델(B는 wb_cloud·wb_precip_prob 계열 + ghi_cs_clr_b만): 최종 {final}{note}. "
                    f"ΔW S1 {'/'.join(f'{v:+.2f}' for v in sets['S1']['dW'])}, "
                    f"S2 {'/'.join(f'{v:+.2f}' for v in sets['S2']['dW'])}, 두 세트 평균 {avg:+.2f}. "
                    f"90% 상한 S1 {sets['S1']['hi']:+.2f}, S2 {sets['S2']['hi']:+.2f}. "
                    f"B 전용 결과를 보고 나온 아이디어라 최고 판정은 리더보드 후보(채택 불가), 운영 모델 E4 유지.")
            log_experiment([(MEMO_JUDGE, text, "NA", "NA", "NA", "NA")])
            print(f"\n'{MEMO_JUDGE}' 로그 행 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        print_features()
        if on_ac_power() is not True:
            sys.exit(f"[시작 안 함] 전원 상태: {power_str()} → 전원을 연결하고 다시 실행")
        done(f"사전 확인: 전원 ({power_str()})")
        train(sites, smp, smp_df, mirror, a.resume, a.skip_selftest)
    report(sites, smp, smp_df, mirror, save_memo=not a.report_only)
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
