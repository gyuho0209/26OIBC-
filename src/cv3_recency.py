"""E4 + 최근 데이터 가중치 (반감기 365일) 실험: 시드 세트 S1·S2, 3구간, mirror.

    python src/cv3_seedsets.py                 # 선행: 기준 E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_recency.py                  # 학습 → 보고
    python src/cv3_recency.py --resume         # 중단된 실행 이어서
    python src/cv3_recency.py --report-only    # 저장된 예측으로 보고만

바꾸는 것 하나: 학습 가중치 = train SMP × k × 설비용량 × 0.5^(경과일 / 365)
  경과일 = 학습 행 중 가장 늦은 시각(fold 시작 직전) − 그 행 시각 → 학습 구간 안의 정보만 사용 (pipeline.recency_weight).
  피처는 E4와 같음 (D-1 10·17시 발행 예보, 결정적 값 → 누출 검사 통과 대상).
기준: 저장된 E4 S1·S2 예측 그대로 (재학습 없음). 후보 − 기준을 같은 시드 세트끼리 짝지어 비교.
저장: data/processed/cv3_seedpred_E4rec365_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...] (덮어쓰지 않음)
      experiment_log.csv 에 cv3rec:<세트>:<fold> 행 추가.
전원이 배터리면 시작하지 않음 (--allow-battery로 무시).

판정 (실행 전에 고정, 결과를 보고 바꾸지 않음):
  (1) 시드 세트 규칙: S1·S2 각각에서 3개 fold 중 2개 이상 W 감소 + 3 fold 평균 ΔW < 0
      + 날짜 단위 부트스트랩(fold별 날짜 복원추출, 1000회, rng 시드 42) 90% 구간 상한 < 0
  (2) CLAUDE.md 차이 없음 규칙: |두 세트 평균 ΔW| < 2백만 원이면 "차이 없음(유지)"
  최종: (1)을 두 세트 모두 만족하고 두 세트 평균 ΔW ≤ −2백만 원 → "채택",
        아니면 |두 세트 평균 ΔW| < 2백만 원 → "차이 없음(유지)", 그 외 → "기각".
참고 출력(판정에 안 씀): fold별 맑은 날(17시 예보 운량 < 30) 11~15시 편향(%, 장애 제외).
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4
from cv3_seedsets import SETS, N_BOOT, BOOT_SEED, FOLD_NAMES, fmt, run_fold, ensemble, load_saved, daily_W
from cv3_blend_seedsets import on_ac_power, power_str
from diag_sameday_split import day_cloud, bad_rows

HL = 365
CFG = {**E4, "recency_hl": HL}
TAG = f"E4rec{HL}"
RUN_SETS = ["S1", "S2"]
NO_DIFF = 2e6
M = 1e6


def pred_path(s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}.parquet"


def train(sites, smp, smp_df, mirror, resume: bool) -> None:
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
        print(f"[단계 0 완료] 학습 프레임 준비 {fmt(time.time() - t0)}", flush=True)

    for i, s in enumerate(RUN_SETS, 1):
        ts0, rows = time.time(), []
        for name, start, end in FOLDS:
            tf = time.time()
            p = pred_path(s, name)
            if os.path.exists(p):
                va = pd.read_parquet(p)
                va["ts"] = va.ts.dt.as_unit("us")
                how = "저장본 사용"
            else:
                va = run_fold(CFG, SETS[s], F, gen_raw, start, end, smp)
                va.to_parquet(p, index=False)
                how = f"{fmt(time.time() - tf)}, {power_str()}"
            r = settle(aggregate(ensemble(va, SETS[s]), mirror), smp_df)
            rb = settle(aggregate(ensemble(load_saved("E4", s, name), SETS[s]), mirror), smp_df)
            rows.append((f"cv3rec:{s}:{name}", f"3구간 {name} | E4 + 최근 가중치(반감기 {HL}일) 시드세트 {s} {SETS[s]} | 구성 mirror",
                         r["S"], r["W"], r["R"], r["AE"]))
            print(f"  {s} {name}: W={r['W'] / M:.3f}M (E4 {rb['W'] / M:.3f}M, ΔW {(r['W'] - rb['W']) / M:+.3f}M) ({how})",
                  flush=True)
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():
            if int(logged.sum()) != len(rows):
                sys.exit(f"[중단] {s} 로그 행이 일부만 있음 → 확인 필요")
            print(f"  {s} 로그 행은 이미 있음 → 추가 안 함", flush=True)
        else:
            log_experiment(rows)
        print(f"[단계 {i}/{len(RUN_SETS)} 완료] {s} {fmt(time.time() - ts0)} | 누적 {fmt(time.time() - t0)}", flush=True)


def report(sites, smp, smp_df, mirror) -> None:
    pd.set_option("display.width", 250)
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
    print("\n=== W (백만원), 후보 = E4 + 최근 가중치(반감기 365일) ===\n"
          + t.pivot(index="세트", columns="fold", values=["E4", "후보", "ΔW"]).round(3).to_string())

    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for s in RUN_SETS:
        dW = {f: (W[("후보", s, f)] - W[("E4", s, f)]) / M for f in FOLD_NAMES}
        reps = np.zeros(N_BOOT)
        for f in FOLD_NAMES:
            a, b = D[("후보", s, f)], D[("E4", s, f)]
            assert a.index.equals(b.index)
            dd = (a - b).to_numpy() / M
            reps += dd[rng.integers(0, len(dd), size=(N_BOOT, len(dd)))].sum(axis=1) / len(FOLD_NAMES)
        lo, hi = np.percentile(reps, [5, 95])
        n_down = sum(v < 0 for v in dW.values())
        mean_d = float(np.mean(list(dW.values())))
        rows.append({"세트": s, **{f"ΔW {f}": dW[f] for f in FOLD_NAMES}, "감소 fold": n_down, "평균 ΔW": mean_d,
                     "90% 하한": lo, "90% 상한": hi, "시드 세트 규칙": n_down >= 2 and mean_d < 0 and hi < 0})
    r = pd.DataFrame(rows).set_index("세트")
    print("\n=== 후보 − E4 (같은 시드 세트), ΔW 백만원, 평균 ΔW의 날짜 부트스트랩 90% 구간 ===\n" + r.round(3).to_string())
    both = bool(r["시드 세트 규칙"].all())
    avg = float(r["평균 ΔW"].mean())
    final = "채택" if both and avg * M <= -NO_DIFF else ("차이 없음(유지)" if abs(avg) * M < NO_DIFF else "기각")
    print(f"\n최종 판정: {final}  (시드 세트 규칙 두 세트 모두 충족 {both}, 두 세트 평균 ΔW {avg:+.3f}M; "
          f"채택 = 둘 다 충족 & ≤ −2M / |평균| < 2M → 차이 없음 / 그 외 기각)")

    cb = pd.DataFrame(clear_bias).groupby(["fold", "모델"])["편향%"].mean().unstack("모델")[["E4", "후보"]]
    cb["차이(%p)"] = cb.후보 - cb.E4
    print("\n(참고, 판정에 안 씀) 맑은 날(17시 예보 운량 < 30) 11~15시 편향 %, 장애 제외, S1·S2 평균\n" + cb.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    ap.add_argument("--allow-battery", action="store_true", help="배터리 상태여도 학습 시작")
    a = ap.parse_args()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        if on_ac_power() is False and not a.allow_battery:
            sys.exit("[시작 안 함] 배터리로 동작 중 → 전원을 연결하고 다시 실행 (무시하려면 --allow-battery)")
        train(sites, smp, smp_df, mirror, a.resume)
    report(sites, smp, smp_df, mirror)


if __name__ == "__main__":
    main()
