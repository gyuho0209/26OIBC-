"""진단 (학습 없음, 읽기 전용): E4·cs 50:50 평균 + DG의 W. 판정 없음. 보고서: outputs/report_blend_check_20261102.md.

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_cstarget.py        # 선행: cs S1·S2 시드별 예측 (cv3_seedpred_E4cstgt_<세트>_<fold>.parquet)
    python src/diag_blend_check.py                # 표를 화면에 출력
    python src/diag_blend_check.py --out <경로>    # 같은 표를 파일로도 저장

기존 파일을 수정하지 않는다. experiment_log 기록 없음. 원본 행은 출력하지 않는다 (집계만).

후보 = (0.5 × E4 묶음 합 + 0.5 × cs 묶음 합) × (1 + s(t − t̄)), 0 미만은 0. 비율은 50:50 고정 (다른 비율은 계산하지 않는다).
  E4·cs 묶음 합 = 같은 시드 세트 안 시드 3개의 발전소별 중앙값 → mirror 묶음 합 (cv3_bc.bundles, cv3_csdg와 같은 경로).
  묶음 합은 발전소 예측의 선형 합이라 묶음에서 평균해도 발전소에서 평균한 뒤 더한 값과 같다.
  s·t̄ = cv3_dg.slope_s·t_bar (fold별 학습 구간, cv3csdg와 같은 값). 평균 뒤에 곱한다.
범위: fold2·3, 시드 세트 S1·S2 (fold1은 [DG] 기울기 대상 30곳 미만이라 DG가 없다).
ΔW = 후보 W − cs+DG W (같은 세트·fold). 음수면 후보의 W가 작다. W = 0.1 × SMP(train/smp.csv) × k × |예측 − 실적|, G1·G2 합.
검산 (다르면 중단): E4, cs, E4+DG, cs+DG W = 로그 1원 이내, 후보 W ≤ E4+DG·cs+DG W 평균 (절댓값의 볼록성).
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import pred_path
from cv3_bc import bundles
from cv3_dg import slope_s, t_bar, years, MIN_SITES
from diag_pr_trend import clear_hours

TOL = 1.0                                            # 원. 로그 W와 같은지 판단
RUN_SETS = ["S1", "S2"]
JUDGE = ["fold2", "fold3"]
KEYS = [(s, f) for s in RUN_SETS for f in JUDGE]
CS_TAG = "E4cstgt"
WEIGHT = 0.5                                         # 50:50 고정
LOG_NAME = {"e4": "cv3seed:E4:{s}:{f}", "cs": "cv3cstgt:{s}:{f}", "e4dg": "cv3dg:DG:{s}:{f}", "csdg": "cv3csdg:{s}:{f}"}


def md_table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def table(W: dict) -> str:
    rows = []

    def add(ls: str, lf: str, keys: list) -> None:
        m = {k: float(np.mean([W[(k, s, f)] for s, f in keys])) for k in ("e4dg", "csdg", "blend")}
        d = m["blend"] - m["csdg"]
        rows.append([ls, lf, f"{m['e4dg']:,.0f}", f"{m['csdg']:,.0f}", f"{m['blend']:,.0f}", f"{d:+,.0f}", f"{d / m['csdg'] * 100:+.3f}"])

    for s, f in KEYS:
        add(s, f, [(s, f)])
    for f in JUDGE:
        add("S1·S2 평균", f, [(s, f) for s in RUN_SETS])
    for s in RUN_SETS:
        add(s, "fold2·3 평균", [(s, f) for f in JUDGE])
    add("S1·S2 평균", "fold2·3 평균", KEYS)
    return md_table(["세트", "fold", "E4+DG W (원, 로그)", "cs+DG W (원, 로그)", "50:50+DG W (원)", "ΔW (원)", "ΔW ÷ cs+DG W %"], rows)


def table_split(W: dict) -> str:
    """ΔW 분해: ΔW = (E4+DG − cs+DG) ÷ 2 − 섞는 이득. 섞는 이득 = 두 W의 평균 − 후보 W (절댓값의 볼록성으로 0 이상)."""
    rows = []

    def add(ls: str, lf: str, keys: list) -> None:
        m = {k: float(np.mean([W[(k, s, f)] for s, f in keys])) for k in ("e4dg", "csdg", "blend")}
        half, gain = (m["e4dg"] - m["csdg"]) / 2, (m["e4dg"] + m["csdg"]) / 2 - m["blend"]
        rows.append([ls, lf, f"{half:+,.0f}", f"{gain:,.0f}", f"{half - gain:+,.0f}"])

    for s, f in KEYS:
        add(s, f, [(s, f)])
    for s in RUN_SETS:
        add(s, "fold2·3 평균", [(s, f) for f in JUDGE])
    add("S1·S2 평균", "fold2·3 평균", KEYS)
    return md_table(["세트", "fold", "(E4+DG − cs+DG) ÷ 2 (원)", "섞는 이득 (원)", "ΔW (원)"], rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="표를 함께 저장할 경로 (없으면 화면만)")
    a = ap.parse_args()
    t0 = time.time()
    miss = [pred_path(t, s, f) for t in ("E4", CS_TAG) for s, f in KEYS if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 예측 없음 (학습하지 않음): {miss}")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp_df = P.load_smp_train().rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    x = clear_hours(sites)

    W, diffs = {}, []
    for name, start, _ in FOLDS:
        if name not in JUDGE:
            continue
        s_, n = slope_s(x, start, cap)
        tb = t_bar(gen, start)
        if n < MIN_SITES:
            sys.exit(f"[중단] {name} 기울기 대상 {n}곳 < {MIN_SITES}")
        print(f"{name}: s = {s_ * 100:+.3f} %/년 (대상 {n}곳), t̄ = {tb:.3f}년", flush=True)
        for st in RUN_SETS:
            ge, gc = bundles(st, name, mirror, cap), bundles(st, name, mirror, cap, tag=CS_TAG)
            if not (gc[["group", "ts"]].equals(ge[["group", "ts"]]) and np.array_equal(gc.actual, ge.actual)):
                sys.exit("[중단] E4·cs 묶음 행이 다름")
            fe, fc = ge.forecast.to_numpy(dtype="float64"), gc.forecast.to_numpy(dtype="float64")
            fac = 1.0 + s_ * (years(gc.ts) - tb)
            fcs = {"e4": fe, "cs": fc, "e4dg": np.clip(fe * fac, 0, None), "csdg": np.clip(fc * fac, 0, None),
                   "blend": np.clip((WEIGHT * fe + (1 - WEIGHT) * fc) * fac, 0, None)}
            base = gc[["group", "ts", "actual"]]
            for k, f in fcs.items():
                W[(k, st, name)] = settle(base.assign(forecast=f), smp_df)["W"]
                if k in LOG_NAME:
                    exp = LOG_NAME[k].format(s=st, f=name)
                    lw = float(log.loc[log.experiment == exp, "val_W"].iloc[-1])
                    diffs.append(abs(W[(k, st, name)] - lw))
                    if diffs[-1] >= TOL:
                        sys.exit(f"[중단] W가 로그와 다름 ({exp}, 차이 {W[(k, st, name)] - lw:+.3f}원)")
            if W[("blend", st, name)] > (W[("e4dg", st, name)] + W[("csdg", st, name)]) / 2 + TOL:
                sys.exit(f"[중단] 후보 W가 두 모델 W 평균보다 큼 ({st} {name}): 계산 오류")
            print(f"  {st} {name} 완료 | {time.time() - t0:.0f}초", flush=True)
    print(f"검산: 로그 대비 W 차이 최대 {max(diffs):.3f}원 ({len(diffs)}개)", flush=True)

    out = "## T1\n" + table(W) + "\n\n## T2\n" + table_split(W)
    print("\n" + out + f"\n\n소요 {time.time() - t0:.0f}초")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(out + "\n")


if __name__ == "__main__":
    main()
