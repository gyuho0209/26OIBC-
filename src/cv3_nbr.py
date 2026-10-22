"""지역 문맥 예보 피처 실험: E4 + 이웃 지점 운량(nbr·nbrdiff × A/B × round 17/10). 시드 세트 S1·S2, 3구간, mirror.

    python src/cv3_seedsets.py                  # 선행: 기준 E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_nbr.py                       # 사전 확인 → 학습 → 보고
    python src/cv3_nbr.py --resume              # 중단된 실행 이어서 (사전 확인은 다시 함)
    python src/cv3_nbr.py --report-only         # 저장된 예측으로 보고만

사양 (2026-10-08 실행 전 고정, experiment_log "memo:지역 문맥 사양"):
  이웃 = 같은 제공사의 다른 관측소 중 반경 50 km 안 (pipeline.NBR_KM). 관측소 위치 = sites.csv 소속 발전소 좌표 중앙값
         (상대 거리만, 원래 위치 복원 안 함). 단순 평균, 자기 관측소 제외.
  피처 8개 = {wa,wb}_cloud_nbr (같은 ts 이웃 지점 _m2 운량 평균), {wa,wb}_cloud_nbrdiff (자기 _m2 − nbr), 각각 round 17·10(_r10).
  E4 84개 → 92개 (cfg "nbr": True). 다른 설정(파라미터·가중치·학습 행)은 E4와 같음.
  피처 생성 시각: 같은 발행분(D-1 10·17시) 예보의 같은 시각 값 + 정적 메타(sites.csv) → 예측 시점(D-1 17:00)에 사용 가능.
  누출 검사 원천 시각: nbr = 같은 ts 전 관측소 _m2 원천 시각 최댓값(보수적, fleet과 같음), nbrdiff = max(자기 _m2, nbr).
  사전 겹침 측정: 이웃 평균의 95~96%가 자기 값+fleet로 설명됨 → 기대 효과 1백만 원 미만.
사전 확인 (학습할 fold가 남았을 때, 하나라도 다르면 학습 안 함):
  (a) 사양 메모가 실험 로그에 있음  (b) 전원 연결  (c) 자체 테스트(selftest.py) 전체 일치
  (d) E4 시드 42 fold1 재현 = 로그 cv3:E4:mirror:fold1 (57.140587M)
기준: 저장된 E4 S1·S2 예측 그대로 (재학습 없음, 로그 W와 1원 이내 확인). 후보 − E4를 같은 시드 세트끼리 짝지어 비교.
저장 (덮어쓰지 않음, 행 추가만):
  data/processed/cv3_seedpred_E4nbr50_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...]
  outputs/nbr_fold_times.csv, outputs/nbr_status.txt
  experiment_log.csv  memo:지역 문맥 피처 목록, cv3nbr:<세트>:<fold>, memo:지역 문맥 판정 (이미 있으면 추가 안 함)

판정: 판정 v2 (CLAUDE.md "판정 단계 v2", rejudge_tiers.tier_v2). 판정 상한 메모에 따라 최고 판정은 리더보드 후보
  (v2 결과가 채택이면 리더보드 후보로 낮춤). 운영 모델 E4 유지.
참고 출력(판정에 안 씀): fold별 W, fold별 변화율, fold별 학습 시간.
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
from rejudge_tiers import v2_stats, tier_v2, check_log

TAG = "E4nbr50"
CFG = {**E4, "nbr": True}
NEW = [c for c in P.feats_for(CFG) if c not in set(P.feats_for(E4))]
RUN_SETS = ["S1", "S2"]
M = 1e6
CAP = "리더보드 후보"                                 # 판정 상한 메모 (CLAUDE.md)
SPEC_MEMO = "memo:지역 문맥 사양"                     # 실행 전 고정한 사양 (experiment_log)
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
TIMES = f"{OUTD}/nbr_fold_times.csv"
STATUS = f"{OUTD}/nbr_status.txt"
MEMO_FEATS, MEMO_JUDGE = "memo:지역 문맥 피처 목록", "memo:지역 문맥 판정"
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
    print(f"지역 문맥 피처 {len(f)}개 (E4 {len(P.feats_for(E4))}개 + {len(NEW)}개, 반경 {P.NBR_KM:.0f} km)\n"
          f"  추가 열: {NEW}\n  전체: {f}", flush=True)


def log_features(log: pd.DataFrame) -> None:
    if (log.experiment == MEMO_FEATS).any():
        print(f"  '{MEMO_FEATS}' 로그 행은 이미 있음 → 추가 안 함", flush=True)
        return
    f = P.feats_for(CFG)
    text = (f"지역 문맥 피처 {len(f)}개 = E4 {len(P.feats_for(E4))}개 + {len(NEW)}개 (반경 {P.NBR_KM:.0f} km). "
            f"추가 열: {', '.join(NEW)}. 전체 목록: {', '.join(f)}")
    log_experiment([(MEMO_FEATS, text, "NA", "NA", "NA", "NA")])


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
    return bool(len(t)) and "반경 50 km" in t.iloc[-1] and "기대 효과 1백만 원 미만" in t.iloc[-1] and P.NBR_KM == 50.0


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
        F = P.train_frames(gen, sites, P.load_forecasts("train", nbr=bool(CFG.get("nbr"))), smp)   # 이웃 운량은 cfg로만 계산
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
            rows.append((f"cv3nbr:{s}:{name}",
                         f"3구간 {name} | 지역 문맥(E4 + 이웃 운량 {len(NEW)}개, 반경 {P.NBR_KM:.0f} km, "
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
    print("\n=== (참고) fold별 W (백만원), 후보 = 지역 문맥 ===\n"
          + t.pivot(index="세트", columns="fold", values=["E4", "후보", "ΔW"]).round(3).to_string())

    # 판정 v2
    st = v2_stats(W, D)
    raw = tier_v2(st)
    final = CAP if raw == "채택" else raw
    pct = 100.0
    print("\n=== 판정 v2 (fold별 W 변화율 통합, 두 세트 S1·S2) ===")
    print(f"  A (두 세트 평균 ΔW의 3 fold 평균) = {st['A']:+.3f}M")
    print("  fold별 변화율 r = " + ", ".join(f"{f} {v * pct:+.3f}%" for f, v in st["r"].items())
          + f" | R = {st['R'] * pct:+.3f}%")
    print(f"  R 부트스트랩 80번째 백분위 = {st['R_q80'] * pct:+.3f}%, 95번째 백분위 = {st['R_q95'] * pct:+.3f}%")
    print("  세트별 R: " + ", ".join(f"{s} {v * pct:+.3f}%" for s, v in st["R_set"].items()))
    print("  fold 가드 하한(두 세트 평균 ΔW 합의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {'있음' if st['guard'] else '없음'}")
    print("  조건: 채택 = A ≤ −2M & R 95번째 < 0 & R_S1·R_S2 < 0 & 가드 없음 / "
          "리더보드 후보 = R 80번째 < 0 & R_S1·R_S2 < 0 & 가드 없음 / 그 외 |A| < 2M → 차이 없음(유지)")
    if os.path.exists(TIMES):
        print("\n(참고) fold별 학습 시간 (시드 3개, 이 실험)\n" + pd.read_csv(TIMES).to_string(index=False))
    note = " (v2 결과 채택 → 판정 상한으로 리더보드 후보)" if raw == "채택" else ""
    print(f"\n판정 v2 결과: {raw} → 최종 판정: {final}{note}  (최고 판정 '{CAP}', 운영 모델 E4 유지)")

    if save_memo:
        if (log.experiment == MEMO_JUDGE).any():
            print(f"\n'{MEMO_JUDGE}' 로그 행은 이미 있음 → 추가 안 함")
        else:
            dws = {s: "/".join(f"{(W[('cand', s, f)] - W[('base', s, f)]) / M:+.2f}" for f in FOLD_NAMES) for s in RUN_SETS}
            text = (f"지역 문맥(E4 + 이웃 운량 {len(NEW)}개, 반경 {P.NBR_KM:.0f} km, 피처 {len(P.feats_for(CFG))}개): "
                    f"판정 v2 {raw} → 최종 {final}. A {st['A']:+.2f}M, R {st['R'] * pct:+.3f}%, "
                    f"R 80번째 {st['R_q80'] * pct:+.3f}%, R_S1 {st['R_set']['S1'] * pct:+.3f}%, R_S2 {st['R_set']['S2'] * pct:+.3f}%, "
                    f"가드 {'위반' if st['guard'] else '위반 없음'}. ΔW S1 {dws['S1']}, S2 {dws['S2']}. "
                    f"사양·판정은 실행 전 고정(memo:지역 문맥 사양). 운영 모델 E4 유지.")
            log_experiment([(MEMO_JUDGE, text, "NA", "NA", "NA", "NA")])
            print(f"\n'{MEMO_JUDGE}' 로그 행 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        print_features()
        if not spec_fixed():
            sys.exit(f"[시작 안 함] 실험 로그에 '{SPEC_MEMO}'(반경 50 km, 기대 효과 메모)가 없음 → 실행 전에 고정할 것")
        done("사전 확인: 사양이 실험 로그에 고정돼 있음")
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
