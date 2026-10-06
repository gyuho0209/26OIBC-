"""예보 A·B 전용 모델 결합 실험: 시드 세트 S1·S2, 3구간, mirror.

    python src/cv3_seedsets.py                  # 선행: 기준 E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_ab_split.py                  # 학습 → 보고
    python src/cv3_ab_split.py --resume         # 중단된 실행 이어서
    python src/cv3_ab_split.py --report-only    # 저장된 예측으로 보고만

A 전용: E4 피처 중 wa_* · ghi_cs_clr_a + 공통(태양기하·달력·설비용량·위경도·ghi_cs) — pipeline.source_feats.
B 전용: wb_* · ghi_cs_clr_b + 공통. 피처 생성 시각은 E4와 같음 (D-1 10·17시 발행 예보, 결정적 값 → 누출 검사 대상).
A↔B 대체 금지: A 전용은 A 기본·파생이 비었던 행(round 10·17 프레임 중 하나라도, a_src_missing)을 학습에서 뺀다
  → B로 채운 값을 보지 않음. B 전용도 같은 규칙(b_src_missing). 예측 행이 빈칸이면 결합에서 E4 값을 쓴다.
결합 (고정): 발전소별 kWh = 0.5 × E4 + 0.25 × A′ + 0.25 × B′  (A′ = A가 빈 행이면 E4, 아니면 A 전용; B′ 같음)
기준: 저장된 E4 S1·S2 예측 그대로 (재학습 없음). 결합 − E4를 같은 시드 세트끼리 짝지어 비교.
저장: data/processed/cv3_seedpred_E4src{A,B}_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>..., src_missing]
      (덮어쓰지 않음). experiment_log.csv 에 cv3ab:{A전용|B전용|결합}:<세트>:<fold> 행 추가.
전원이 배터리면 시작하지 않음 (--allow-battery로 무시).

판정 (실행 전에 고정, 최근 가중치 실험과 같은 규칙):
  (1) 시드 세트 규칙: S1·S2 각각에서 3개 fold 중 2개 이상 W 감소 + 3 fold 평균 ΔW < 0
      + 날짜 단위 부트스트랩(fold별 날짜 복원추출, 1000회, rng 시드 42) 90% 구간 상한 < 0
  최종: (1)을 두 세트 모두 만족하고 두 세트 평균 ΔW ≤ −2백만 원 → "채택",
        아니면 |두 세트 평균 ΔW| < 2백만 원 → "차이 없음(유지)", 그 외 → "기각".
참고 출력(판정에 안 씀): fold별 W (E4, A 전용(A′), B 전용(B′), 결합), A′·B′ 오차 상관
  (mirror 묶음 시각별 합계 오차, 낮 시간 전체·11~15시 / 발전소 단위 전체 행).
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

SRCS = ("A", "B")
RUN_SETS = ["S1", "S2"]
WEIGHTS = (0.5, 0.25, 0.25)                         # E4, A′, B′
NO_DIFF = 2e6
M = 1e6
KIND = {"A": "A전용", "B": "B전용"}


def cfg_of(src: str) -> dict:
    return {**E4, "source": src}


def pred_path(src: str, s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_seedpred_E4src{src}_{s}_{fold}.parquet"


def src_missing(F: dict, src: str) -> np.ndarray:
    """F 행 순서의 bool: 그 제공사 예보가 round 10·17 프레임 중 하나라도 빈칸(대체 전)."""
    c = f"{src.lower()}_src_missing"
    return (F[17][c].to_numpy() | F[10][c].to_numpy())


def combine(e4: np.ndarray, a: np.ndarray, b: np.ndarray, a_miss: np.ndarray, b_miss: np.ndarray) -> np.ndarray:
    """0.5 × E4 + 0.25 × A′ + 0.25 × B′ (빈 행은 E4)."""
    a2, b2 = np.where(a_miss, e4, a), np.where(b_miss, e4, b)
    return WEIGHTS[0] * e4 + WEIGHTS[1] * a2 + WEIGHTS[2] * b2


def run_src_fold(src, s, F, gen_raw, start, end, smp) -> pd.DataFrame:
    miss = src_missing(F, src)
    va = run_fold(cfg_of(src), SETS[s], F, gen_raw, start, end, smp, tr_extra=~miss)
    sel = ((F[17].ts >= start) & (F[17].ts <= end)).to_numpy()
    flag = pd.DataFrame({"site_id": F[17].site_id[sel].to_numpy(), "ts": F[17].ts[sel].to_numpy(),
                         "src_missing": miss[sel]})
    va = va.merge(flag, on=["site_id", "ts"], how="left")
    va["src_missing"] = va.src_missing.fillna(False).astype(bool)   # 야간 행 (예측 0)
    return va


def load_src(src: str, s: str, fold: str) -> pd.DataFrame:
    va = pd.read_parquet(pred_path(src, s, fold))
    want = ["site_id", "ts", "energy"] + [f"kwh_{sd}" for sd in SETS[s]] + ["src_missing"]
    if list(va.columns) != want:
        sys.exit(f"저장된 예측 열이 예상과 다름: {pred_path(src, s, fold)} {list(va.columns)}")
    va["ts"] = va.ts.dt.as_unit("us")
    return va


def fold_preds(s: str, fold: str) -> dict[str, pd.DataFrame]:
    """{E4, A′, B′, 결합}: 발전소별 [site_id, ts, energy, kwh]."""
    e4 = ensemble(load_saved("E4", s, fold), SETS[s])
    va, vb = load_src("A", s, fold), load_src("B", s, fold)
    for v in (va, vb):
        assert (v.site_id.values == e4.site_id.values).all() and (v.ts.values == e4.ts.values).all()
    a, b = ensemble(va, SETS[s]).kwh.to_numpy(), ensemble(vb, SETS[s]).kwh.to_numpy()
    k = e4.kwh.to_numpy()
    am, bm = va.src_missing.to_numpy(), vb.src_missing.to_numpy()
    return {"E4": e4, "A′": e4.assign(kwh=np.where(am, k, a)), "B′": e4.assign(kwh=np.where(bm, k, b)),
            "결합": e4.assign(kwh=combine(k, a, b, am, bm))}


def train(sites, smp, smp_df, mirror, resume: bool) -> None:
    exist = [p for src in SRCS for s in RUN_SETS for f in FOLD_NAMES if os.path.exists(p := pred_path(src, s, f))]
    if exist and not resume:
        sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
    t0 = time.time()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    todo = [(src, s, f) for s in RUN_SETS for f in FOLD_NAMES for src in SRCS if not os.path.exists(pred_path(src, s, f))]
    print(f"남은 학습: {len(todo)}개 (모델, 세트, fold) | {power_str()}", flush=True)
    F = gen_raw = None
    if todo:
        gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
        gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
        gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
        gen["ts"] = gen.ts.dt.as_unit("us")
        F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
        for src in SRCS:
            print(f"  {src} 전용 피처 {len(P.feats_for(cfg_of(src)))}개, 빈칸으로 학습에서 빼는 행 "
                  f"{int(src_missing(F, src).sum()):,} / {len(F[17]):,}", flush=True)
        print(f"[단계 0 완료] 학습 프레임 준비 {fmt(time.time() - t0)}", flush=True)

    for i, s in enumerate(RUN_SETS, 1):
        ts0, rows = time.time(), []
        for name, start, end in FOLDS:
            for src in SRCS:
                tf = time.time()
                p = pred_path(src, s, name)
                if os.path.exists(p):
                    how = "저장본 사용"
                else:
                    run_src_fold(src, s, F, gen_raw, start, end, smp).to_parquet(p, index=False)
                    how = f"{fmt(time.time() - tf)}, {power_str()}"
                print(f"  {s} {name} {src} 전용 완료 ({how})", flush=True)
            pr = fold_preds(s, name)
            r = {k: settle(aggregate(v, mirror), smp_df) for k, v in pr.items()}
            for k, kind in (("A′", "A전용"), ("B′", "B전용"), ("결합", "결합")):
                rows.append((f"cv3ab:{kind}:{s}:{name}",
                             f"3구간 {name} | {kind} (빈 행은 E4, 결합 0.5·E4+0.25·A′+0.25·B′) 시드세트 {s} {SETS[s]} | 구성 mirror",
                             r[k]["S"], r[k]["W"], r[k]["R"], r[k]["AE"]))
            print(f"  {s} {name}: E4 {r['E4']['W'] / M:.3f}M | A′ {r['A′']['W'] / M:.3f}M | B′ {r['B′']['W'] / M:.3f}M | "
                  f"결합 {r['결합']['W'] / M:.3f}M (ΔW {(r['결합']['W'] - r['E4']['W']) / M:+.3f}M)", flush=True)
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():
            if int(logged.sum()) != len(rows):
                sys.exit(f"[중단] {s} 로그 행이 일부만 있음 → 확인 필요")
            print(f"  {s} 로그 행은 이미 있음 → 추가 안 함", flush=True)
        else:
            log_experiment(rows)
        print(f"[단계 {i}/{len(RUN_SETS)} 완료] {s} {fmt(time.time() - ts0)} | 누적 {fmt(time.time() - t0)}", flush=True)


def bundle_err(pv: pd.DataFrame, mirror: pd.Series) -> pd.Series:
    x = pv.assign(g=pv.site_id.map(mirror), err=pv.kwh - pv.energy)
    return x.groupby(["g", "ts"]).err.sum()


def report(smp, smp_df, mirror) -> None:
    pd.set_option("display.width", 250)
    W, D, corr = {}, {}, []
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            pr = fold_preds(s, f)
            for k, v in pr.items():
                W[(k, s, f)] = settle(aggregate(v, mirror), smp_df)["W"]
            D[("E4", s, f)], D[("결합", s, f)] = daily_W(pr["E4"], mirror, smp), daily_W(pr["결합"], mirror, smp)
            day = (pr["E4"].kwh > 0).to_numpy()                          # 낮 시간 (E4 예측 > 0)
            ea, eb = bundle_err(pr["A′"][day], mirror), bundle_err(pr["B′"][day], mirror)
            hrs = ea.index.get_level_values("ts").hour
            mid = (hrs >= 11) & (hrs <= 15)
            sa = (pr["A′"].kwh - pr["A′"].energy).to_numpy()[day]
            sb = (pr["B′"].kwh - pr["B′"].energy).to_numpy()[day]
            corr.append({"세트": s, "fold": f, "묶음 상관(낮 전체)": np.corrcoef(ea, eb)[0, 1],
                         "묶음 상관(11~15시)": np.corrcoef(ea[mid], eb[mid])[0, 1],
                         "발전소 상관(낮 전체)": np.corrcoef(sa, sb)[0, 1]})

    t = pd.DataFrame([{"세트": s, "fold": f, **{k: W[(k, s, f)] / M for k in ("E4", "A′", "B′", "결합")}}
                      for s in RUN_SETS for f in FOLD_NAMES])
    print("\n=== (참고) fold별 W (백만원): A′·B′ = A·B 전용 (빈 행은 E4), 결합 = 0.5·E4 + 0.25·A′ + 0.25·B′ ===\n"
          + t.set_index(["세트", "fold"]).round(3).to_string())
    print("\n(참고) S1·S2 평균\n" + t.groupby("fold")[["E4", "A′", "B′", "결합"]].mean().round(3).to_string())

    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for s in RUN_SETS:
        dW = {f: (W[("결합", s, f)] - W[("E4", s, f)]) / M for f in FOLD_NAMES}
        reps = np.zeros(N_BOOT)
        for f in FOLD_NAMES:
            a, b = D[("결합", s, f)], D[("E4", s, f)]
            assert a.index.equals(b.index)
            dd = (a - b).to_numpy() / M
            reps += dd[rng.integers(0, len(dd), size=(N_BOOT, len(dd)))].sum(axis=1) / len(FOLD_NAMES)
        lo, hi = np.percentile(reps, [5, 95])
        n_down = sum(v < 0 for v in dW.values())
        mean_d = float(np.mean(list(dW.values())))
        rows.append({"세트": s, **{f"ΔW {f}": dW[f] for f in FOLD_NAMES}, "감소 fold": n_down, "평균 ΔW": mean_d,
                     "90% 하한": lo, "90% 상한": hi, "시드 세트 규칙": n_down >= 2 and mean_d < 0 and hi < 0})
    r = pd.DataFrame(rows).set_index("세트")
    print("\n=== 결합 − E4 (같은 시드 세트), ΔW 백만원, 평균 ΔW의 날짜 부트스트랩 90% 구간 ===\n" + r.round(3).to_string())
    both = bool(r["시드 세트 규칙"].all())
    avg = float(r["평균 ΔW"].mean())
    final = "채택" if both and avg * M <= -NO_DIFF else ("차이 없음(유지)" if abs(avg) * M < NO_DIFF else "기각")
    print(f"\n최종 판정: {final}  (시드 세트 규칙 두 세트 모두 충족 {both}, 두 세트 평균 ΔW {avg:+.3f}M; "
          f"채택 = 둘 다 충족 & ≤ −2M / |평균| < 2M → 차이 없음 / 그 외 기각)")
    c = pd.DataFrame(corr).groupby("fold")[["묶음 상관(낮 전체)", "묶음 상관(11~15시)", "발전소 상관(낮 전체)"]].mean()
    print("\n(참고) A′·B′ 오차 상관, S1·S2 평균\n" + c.round(3).to_string())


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
    report(smp, smp_df, mirror)


if __name__ == "__main__":
    main()
