"""시드 세트별 앙상블 흔들림 + 불확실성 피처 c) 재판정 (3구간, mirror).

    python src/preprocess.py
    python src/cv3_bias.py                      # 선행: S0 기준 E4 앙상블 예측 (cv3_pred_E4ens3_<fold>.parquet)
    python src/cv3_seedsets.py                  # 학습 → 보고
    python src/cv3_seedsets.py --resume         # 중단된 실행 이어서: 저장된 fold는 읽어서 쓰고 남은 fold만 학습
    python src/cv3_seedsets.py --report-only    # 저장된 예측으로 보고만

시드 세트 (서로 겹치지 않음). 앙상블 = 세트 안 3개 시드의 발전소별 예측 중앙값.
  S0 = 7·42·123      (기존. E4는 cv3_pred_E4ens3 재사용, c)는 재실행해 cv3unc 로그와 같은지 확인 → 다르면 중단)
  S1 = 2024·31337·1234
  S2 = 11·99·777
실험: E4, c) = E4 + 주변 불확실성 피처 (unc "sp": round 17 = D-1 17:00 발행분만 사용 → 예측 시점에 사용 가능)
저장: data/processed/cv3_seedpred_<E4|uncC>_<세트>_<fold>.parquet  [site_id, ts, energy, kwh_<시드>...]
      이미 있는 파일은 덮어쓰지 않고 중단. experiment_log.csv에는 행 추가만.

c) 판정 (실행 전에 고정, 결과를 보고 바꾸지 않음). S1, S2 각각에서
  (1) 3개 fold 중 2개 이상 W 감소, (2) 3 fold 평균 ΔW < 0, (3) 날짜 단위 부트스트랩 90% 구간 상한 < 0
  을 모두 만족하면 "채택 후보", 아니면 "차이 없음". S0는 참고용.
  ΔW = 같은 시드 세트의 c) − E4 (짝지은 비교). 일 단위 W는 대상일(ts − 1h) 기준 합계.
  부트스트랩: fold마다 그 fold의 날짜를 복원추출(층화) → fold별 ΔW 합계 → 3 fold 평균.
              1000회, rng 시드 42, 5~95 백분위.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4

SETS = {"S0": [7, 42, 123], "S1": [2024, 31337, 1234], "S2": [11, 99, 777]}
CFGS = {"E4": E4, "uncC": {**E4, "unc": ["sp"]}}
PLAN = [("uncC", "S0"), ("E4", "S1"), ("E4", "S2"), ("uncC", "S1"), ("uncC", "S2")]
CHECK_LOG = "cv3unc:c) 주변 불확실성"       # c)×S0 재현 확인 대상 로그 행
TOL = 500.0                                 # 원. 로그 값(백만원 소수 셋째 자리)과 같은지 판단
N_BOOT, BOOT_SEED = 1000, 42
FOLD_NAMES = [f[0] for f in FOLDS]


def pred_path(cfg: str, s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_seedpred_{cfg}_{s}_{fold}.parquet"


def fmt(sec: float) -> str:
    return f"{int(sec // 60)}분 {int(sec % 60):02d}초"


def run_fold(cfg, seeds, F, gen_raw, start, end, smp, tr_extra=None) -> pd.DataFrame:
    """fold 하나: 이전 데이터로만 학습, 시드별 예측을 열로 (야간·미예측 행은 0).
    tr_extra: F 행 순서의 bool 배열이면 학습 행을 그 안으로 더 줄임 (기본 None = 기존과 동일)."""
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    if tr_extra is not None:
        tr_mask = tr_mask & tr_extra                 # to_numpy()가 읽기 전용일 수 있어 새 배열로
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    day = PR[17][["site_id", "ts"]].copy()
    for sd in seeds:
        day[f"kwh_{sd}"] = P.train_predict({**cfg, "params": {"seed": sd}}, F, PR, tr_mask, smp)
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = va.merge(day, on=["site_id", "ts"], how="left")
    cols = [f"kwh_{sd}" for sd in seeds]
    va[cols] = va[cols].fillna(0.0)
    return va


def ensemble(va: pd.DataFrame, seeds) -> pd.DataFrame:
    kwh = np.median(va[[f"kwh_{sd}" for sd in seeds]].to_numpy(), axis=1)
    return va[["site_id", "ts", "energy"]].assign(kwh=kwh)


def load_saved(c: str, s: str, fold: str) -> pd.DataFrame:
    """이전 실행이 저장한 시드별 예측 (읽기만). 열 구성이 다르면 중단."""
    va = pd.read_parquet(pred_path(c, s, fold))
    want = ["site_id", "ts", "energy"] + [f"kwh_{sd}" for sd in SETS[s]]
    if list(va.columns) != want:
        sys.exit(f"저장된 예측 열이 예상과 다름: {pred_path(c, s, fold)} {list(va.columns)}")
    va["ts"] = va.ts.dt.as_unit("us")
    return va


def train(sites, smp, smp_df, mirror, resume: bool) -> None:
    exist = [p for c, s in PLAN for f in FOLD_NAMES if os.path.exists(p := pred_path(c, s, f))]
    if exist and not resume:
        sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
    t0 = time.time()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    todo = [(c, s, f) for c, s in PLAN for f in FOLD_NAMES if not os.path.exists(pred_path(c, s, f))]
    print(f"남은 학습: {len(todo)}개 fold {todo}", flush=True)
    F = gen_raw = None
    if todo:                                         # 학습할 fold가 있을 때만 학습 프레임 준비
        gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
        gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
        gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
        gen["ts"] = gen.ts.dt.as_unit("us")
        F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
        print(f"[단계 0 완료] 학습 프레임 준비 {fmt(time.time() - t0)}", flush=True)

    for i, (c, s) in enumerate(PLAN, 1):
        ts0, rows, W = time.time(), [], {}
        for name, start, end in FOLDS:
            tf = time.time()
            p = pred_path(c, s, name)
            if os.path.exists(p):                    # --resume: 이전 실행 결과 재사용 (덮어쓰지 않음)
                va, how = load_saved(c, s, name), "저장본 사용"
            else:
                va = run_fold(CFGS[c], SETS[s], F, gen_raw, start, end, smp)
                va.to_parquet(p, index=False)
                how = fmt(time.time() - tf)
            r = settle(aggregate(ensemble(va, SETS[s]), mirror), smp_df)
            W[name] = r["W"]
            rows.append((f"cv3seed:{c}:{s}:{name}",
                         f"3구간 {name} | {c} 시드세트 {s} {SETS[s]} 중앙값 앙상블 | 구성 mirror",
                         r["S"], r["W"], r["R"], r["AE"]))
            print(f"  {c}×{s} {name}: W={r['W'] / 1e6:.3f}M ({how})", flush=True)
        if (c, s) == ("uncC", "S0"):
            ok = True
            for name in FOLD_NAMES:
                ref = log.loc[log.experiment == f"{CHECK_LOG}:{name}", "val_W"].iloc[-1]
                d = W[name] - ref
                ok &= abs(d) < TOL
                print(f"  재현 확인 {name}: 재실행 {W[name] / 1e6:.6f}M | 로그 {ref / 1e6:.6f}M | 차이 {d:+,.1f}원",
                      flush=True)
            if not ok:
                print("[중단] c)×S0 재실행 값이 로그와 다름 → 이후 단계 실행 안 함 (예측 파일은 저장, 로그 행 미기록)",
                      flush=True)
                sys.exit(2)
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():                             # 이전 실행에서 이미 기록한 단계는 다시 쓰지 않음
            n = int(logged.sum())
            if n != len(rows):
                sys.exit(f"[중단] {c}×{s} 로그 행이 일부만 있음 ({n}/{len(rows)}) → 확인 필요")
            print(f"  {c}×{s} 로그 행은 이미 있음 → 추가 안 함", flush=True)
        else:
            log_experiment(rows)
        print(f"[단계 {i}/{len(PLAN)} 완료] {c}×{s} {fmt(time.time() - ts0)} | 누적 {fmt(time.time() - t0)}",
              flush=True)


def daily_W(pv: pd.DataFrame, mirror: pd.Series, smp: pd.Series) -> pd.Series:
    """mirror 2묶음의 일 단위 W (원). 대상일 = ts − 1h."""
    g = pv.assign(group=pv.site_id.map(mirror)).groupby(["group", "ts"], as_index=False).agg(
        a=("energy", "sum"), p=("kwh", "sum"))
    w = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * (g.p - g.a).abs().to_numpy()
    return pd.Series(w).groupby(P.target_date(g.ts).to_numpy()).sum()


def load_ens(c: str, s: str, fold: str) -> pd.DataFrame:
    if (c, s) == ("E4", "S0"):
        pv = pd.read_parquet(f"{P.PROC}/cv3_pred_E4ens3_{fold}.parquet")
    else:
        pv = ensemble(pd.read_parquet(pred_path(c, s, fold)), SETS[s])
    pv["ts"] = pv.ts.dt.as_unit("us")
    return pv


def report(smp, smp_df, mirror) -> None:
    pd.set_option("display.width", 250)
    D, W = {}, {}                                         # (cfg, set, fold) → 일 단위 W / fold W (원)
    for c in CFGS:
        for s in SETS:
            for f in FOLD_NAMES:
                pv = load_ens(c, s, f)
                D[(c, s, f)] = daily_W(pv, mirror, smp)
                W[(c, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                assert abs(D[(c, s, f)].sum() - W[(c, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
    M = 1e6

    # ---- ⑤ E4 앙상블 흔들림 (c)와 분리)
    e = pd.DataFrame({s: [W[("E4", s, f)] / M for f in FOLD_NAMES] for s in SETS}, index=FOLD_NAMES).T
    e["3fold 평균"] = e.mean(axis=1)
    noise = pd.DataFrame({"표준편차": e.std(ddof=1), "범위(최대−최소)": e.max() - e.min()}).T
    print("\n=== E4 시드 3개 앙상블 W (백만원), 시드 세트별 ===\n" + e.round(3).to_string())
    print("\n=== E4 앙상블 세트 간 흔들림 (백만원, 세트 3개) ===\n" + noise.round(3).to_string())

    # ---- c) 판정
    rng = np.random.default_rng(BOOT_SEED)
    rows, boot_fold = [], []
    for s in SETS:
        dW = {f: (W[("uncC", s, f)] - W[("E4", s, f)]) / M for f in FOLD_NAMES}
        reps = np.zeros(N_BOOT)
        for f in FOLD_NAMES:
            a, b = D[("uncC", s, f)], D[("E4", s, f)]
            assert a.index.equals(b.index)
            dd = (a - b).to_numpy() / M
            fr = dd[rng.integers(0, len(dd), size=(N_BOOT, len(dd)))].sum(axis=1)
            reps += fr / len(FOLD_NAMES)
            lo_f, hi_f = np.percentile(fr, [5, 95])
            boot_fold.append({"세트": s, "fold": f, "ΔW": dW[f], "90% 하한": lo_f, "90% 상한": hi_f})
        lo, hi = np.percentile(reps, [5, 95])
        n_down = sum(v < 0 for v in dW.values())
        mean_d = float(np.mean(list(dW.values())))
        ok = n_down >= 2 and mean_d < 0 and hi < 0
        rows.append({"세트": s, **{f"ΔW {f}": dW[f] for f in FOLD_NAMES}, "감소 fold": n_down,
                     "평균 ΔW": mean_d, "90% 하한": lo, "90% 상한": hi,
                     "판정": ("참고" if s == "S0" else ("채택 후보" if ok else "차이 없음"))})
    t = pd.DataFrame(rows).set_index("세트")
    wc = pd.DataFrame({s: [W[("uncC", s, f)] / M for f in FOLD_NAMES] for s in SETS}, index=FOLD_NAMES).T
    print("\n=== c) 주변 불확실성 W (백만원), 시드 세트별 ===\n" + wc.round(3).to_string())
    print("\n=== c) − E4 (같은 시드 세트), ΔW 백만원, 평균 ΔW의 날짜 부트스트랩 90% 구간 ===\n"
          + t.round(3).to_string())
    print("\n(fold별 ΔW 부트스트랩 90% 구간, 참고)\n"
          + pd.DataFrame(boot_fold).set_index(["세트", "fold"]).round(3).to_string())
    final = "채택 후보" if all(t.loc[s, "판정"] == "채택 후보" for s in ("S1", "S2")) else "차이 없음"
    print(f"\nc) 최종 판정 (S1·S2 모두 채택 후보일 때만 채택 후보): {final}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    a = ap.parse_args()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        train(sites, smp, smp_df, mirror, a.resume)
    report(smp, smp_df, mirror)


if __name__ == "__main__":
    main()
