"""[AOD 조사] 총 AOD 5분위별 P3+DG 한낮 묶음 오차 진단과 오라클 배율 상한 (학습 없음, 저장 예측만 읽음). 설계는 docs/SURVEY_aod_20261106.md "진단 설계 (결과를 보기 전 고정)".

    python outputs/aod_20261106/diag_aod_quintile.py --selftest     # 합성 자료로 계산 점검 (데이터·저장 예측 안 읽음)
    python outputs/aod_20261106/diag_aod_quintile.py                # 진단 (프로젝트 .venv의 python)

고정한 정의 (AOD 값을 보기 전):
- 일별 한낮 AOD = 대상일 D(= 실행 날짜 + 1일)의 f024(09:00 KST)·f030(15:00 KST) 사각형 525점 평균 두 값의 평균. 총 AOD와 먼지 AOD 각각.
- 실행 날짜 < 2022-10-19의 값은 쓰지 않는다(SCN 22-90, AOD 계산 버그 수정). 늦은 실행·없는 날은 AOD가 없어 분석에서 뺀다(행은 ΔW 0).
- 분석 행 = P3+DG 묶음 예측 중 ts의 시 11~15인 (묶음, ts) 행. fold2·fold3, 시드 세트 S1·S2 = 4칸. 기준 P3+DG W는 로그 cv3p3:P3:<세트>:<fold>와 1원 이내여야 한다.
- 5분위 경계 = fold2·fold3 검증 대상일 중 AOD가 있는 날 전체(합쳐서 한 번)의 20·40·60·80번째 백분위. 4칸 모두 같은 경계를 쓴다. 실적은 경계에 쓰지 않는다.
- 분위별 보고: 일수, AOD 범위, 오차 중앙값 = 한낮 행의 (예측 − 실적) ÷ 그 시각 묶음 가동 설비용량 (%), W 몫 = 분위 한낮 W ÷ 한낮 전체 W (AOD 있는 행). 칸별 값과 4칸 평균.
- 오라클: 칸마다·분위마다 상수 배율 m ∈ {0.90, 0.91, …, 1.10}을 그 칸 검증 실적으로 골라 한낮 예측에 곱한다. ΔW = (보정 후 W − P3+DG W). 4칸 평균이 판정값이다.
  판정: 총 AOD 오라클 ΔW(4칸 평균) > −1.0M(덜 줄어듦) → AOD를 닫는다. ≤ −1.0M → G6 설계 초안만 쓴다(사용자 결정 2026-11-06, 결과를 보기 전).
- 참고(판정에 안 씀): 먼지 AOD 같은 표, 분위 라벨을 날짜 단위로 무작위로 섞은 잡음 기준선(200회, 시드 20261106), 4칸에 같은 배율을 쓴 오라클.
"""
from __future__ import annotations
import argparse, datetime as dt, json, os, sys, zipfile
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TXT = os.path.join(HERE, "diag_aod_quintile.txt")
OUT_CSV = os.path.join(HERE, "diag_aod_quintile_cells.csv")
STORE = os.path.join(ROOT, "data", "external", "gefs_aod", "runs")
FIRST_OK_RUN = dt.date(2022, 10, 19)
MULTS = np.round(np.arange(0.90, 1.1001, 0.01), 2)
MID = [11, 12, 13, 14, 15]
THRESH_M = -1.0
N_PERM, SEED = 200, 20261106
M_ = 1e6


def load_aod() -> pd.DataFrame:
    """대상일별 한낮 AOD (총·먼지). 반환 index = 대상일(date), 열 tot, dust. 실행 날짜 < 2022-10-19는 제외."""
    rows = []
    for fn in sorted(os.listdir(STORE)):
        if not fn.endswith(".npz"):
            continue
        run = dt.datetime.strptime(fn[:8], "%Y%m%d").date()
        if run < FIRST_OK_RUN:
            continue
        try:
            with np.load(os.path.join(STORE, fn)) as z:
                v, f = z["values"], z["f"].tolist()
        except (OSError, ValueError, zipfile.BadZipFile):
            continue
        if f != [24, 30, 36] or v.shape != (3, 2, 25, 21):
            continue
        bm = v.reshape(3, 2, -1).mean(axis=2)                # (f, 변수) 사각형 평균
        rows.append((run + dt.timedelta(days=1), float((bm[0, 0] + bm[1, 0]) / 2), float((bm[0, 1] + bm[1, 1]) / 2)))
    return pd.DataFrame(rows, columns=["d", "tot", "dust"]).set_index("d").sort_index()


def edges_of(x: np.ndarray) -> np.ndarray:
    return np.quantile(x, [0.2, 0.4, 0.6, 0.8])


def quint(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, x, side="right")           # 0~4


def oracle(a: np.ndarray, fc: np.ndarray, wt: np.ndarray, q: np.ndarray, pooled_m: dict | None = None) -> tuple[float, dict, dict]:
    """한낮 행 하나의 칸. q = 분위(0~4, 없으면 −1). 분위마다 배율을 골라 ΔW(원)를 돌려준다.
    반환 (ΔW 합, {분위: 고른 배율}, {분위: 분위 ΔW}). pooled_m가 있으면 그 배율을 그대로 쓴다."""
    tot, pick, per = 0.0, {}, {}
    for k in range(5):
        m = q == k
        if not m.any():
            continue
        base = float((wt[m] * np.abs(fc[m] - a[m])).sum())
        if pooled_m is not None:
            best = float((wt[m] * np.abs(fc[m] * pooled_m[k] - a[m])).sum())
            pick[k] = pooled_m[k]
        else:
            costs = [(float((wt[m] * np.abs(fc[m] * c - a[m])).sum()), c) for c in MULTS]
            best, pick[k] = min(costs)
        per[k] = best - base
        tot += best - base
    return tot, pick, per


def pooled_pick(cells: list[dict], key: str) -> dict:
    """4칸 합쳐서 분위마다 하나의 배율."""
    out = {}
    for k in range(5):
        c = [(sum(float((x["wt"][x[key] == k] * np.abs(x["fc"][x[key] == k] * m - x["a"][x[key] == k])).sum()) for x in cells), m) for m in MULTS]
        out[k] = min(c)[1]
    return out


def noise_baseline(cells: list[dict], key: str, days_q: dict[dt.date, int]) -> np.ndarray:
    """분위 라벨을 날짜 단위로 섞어(고정 시드) 오라클 ΔW(4칸 평균, 원)를 N_PERM번 계산."""
    rng = np.random.default_rng(SEED)
    days = np.array(sorted(days_q))
    labs = np.array([days_q[d] for d in days])
    out = np.zeros(N_PERM)
    for i in range(N_PERM):
        shuf = dict(zip(days, rng.permutation(labs)))
        out[i] = np.mean([oracle(c["a"], c["fc"], c["wt"], np.array([shuf.get(d, -1) for d in c["d"]]))[0] for c in cells])
    return out


def run_table(cells: list[dict], aod: pd.Series, name: str, lines: list[str], rows: list[dict]) -> float:
    """한 변수의 5분위 표와 오라클. 반환 오라클 ΔW 4칸 평균 (원)."""
    days = sorted({d for c in cells for d in c["d"] if d in aod.index})
    x = np.array([aod[d] for d in days])
    edges = edges_of(x)
    dq = {d: int(k) for d, k in zip(days, quint(x, edges))}
    for c in cells:
        c["q"] = np.array([dq.get(d, -1) for d in c["d"]])
    lines.append(f"\n===== {name} =====")
    lines.append(f"AOD 있는 대상일 {len(days)}일 (fold2·3 합계). 5분위 경계(20·40·60·80번째 백분위): " + ", ".join(f"{e:.4f}" for e in edges))
    cover = np.mean([float((c["q"] >= 0).mean()) for c in cells])
    lines.append(f"한낮 행 중 AOD 있는 비율(4칸 평균) {cover:.1%}")
    hdr = f"{'분위':<4}{'일수':>5}{'AOD 범위':>20}  " + "".join(f"{c['label']:>13}" for c in cells) + f"{'4칸 평균':>12}"
    lines.append("\n[분위별 오차 중앙값 (예측 − 실적, 가동 설비용량 %)]\n" + hdr)
    med = {}
    for k in range(5):
        dk = [d for d in days if dq[d] == k]
        rng_ = f"{min(aod[d] for d in dk):.3f}~{max(aod[d] for d in dk):.3f}" if dk else "-"
        vals = []
        for c in cells:
            m = c["q"] == k
            vals.append(float(np.median(c["err_pct"][m])) if m.any() else float("nan"))
        med[k] = vals
        lines.append(f"{k + 1:<4}{len(dk):>5}{rng_:>20}  " + "".join(f"{v:>+13.2f}" for v in vals) + f"{np.nanmean(vals):>+12.2f}")
    lines.append("\n[분위별 W 몫 (한낮 W 중, AOD 있는 행 기준 %)]\n" + hdr)
    share = {}
    for k in range(5):
        vals = []
        for c in cells:
            ok = c["q"] >= 0
            w = c["wt"] * np.abs(c["fc"] - c["a"])
            vals.append(float(w[c["q"] == k].sum() / w[ok].sum() * 100))
        share[k] = vals
        lines.append(f"{k + 1:<4}{'':>5}{'':>20}  " + "".join(f"{v:>13.1f}" for v in vals) + f"{np.mean(vals):>12.1f}")
    lines.append("\n[오라클: 분위마다 고른 배율 (0.90~1.10)과 분위 ΔW (백만 원)]")
    res = [oracle(c["a"], c["fc"], c["wt"], c["q"]) for c in cells]
    lines.append(f"{'분위':<4}" + "".join(f"{c['label'] + ' 배율':>16}{'ΔW':>9}" for c in cells))
    for k in range(5):
        lines.append(f"{k + 1:<4}" + "".join(f"{r[1].get(k, float('nan')):>16.2f}{r[2].get(k, 0.0) / M_:>+9.3f}" for r in res))
        for c, r, mv, sv in zip(cells, res, med[k], share[k]):
            rows.append({"변수": name, "칸": c["label"], "분위": k + 1, "오차 중앙값 %": round(mv, 4), "W 몫 %": round(sv, 3), "고른 배율": r[1].get(k), "분위 ΔW (원)": round(r[2].get(k, 0.0), 1)})
    cell_dw = [r[0] for r in res]
    dw_mean = float(np.mean(cell_dw))
    lines.append("칸별 오라클 ΔW (백만 원): " + ", ".join(f"{c['label']} {v / M_:+.3f}" for c, v in zip(cells, cell_dw)) + f" | 4칸 평균 {dw_mean / M_:+.3f}")
    # 참고: 같은 배율, 잡음 기준선
    pm = pooled_pick(cells, "q")
    pdw = float(np.mean([oracle(c["a"], c["fc"], c["wt"], c["q"], pm)[0] for c in cells]))
    lines.append(f"(참고) 4칸에 같은 배율(분위별 {', '.join(f'{pm[k]:.2f}' for k in range(5))})을 쓴 오라클 4칸 평균 {pdw / M_:+.3f} 백만 원")
    nb = noise_baseline(cells, "q", dq)
    lines.append(f"(참고) 잡음 기준선: 분위 라벨을 날짜 단위로 섞은 오라클 4칸 평균 {N_PERM}회 — 평균 {nb.mean() / M_:+.3f}, 중앙 {np.median(nb) / M_:+.3f}, "
                 f"5번째 {np.percentile(nb, 5) / M_:+.3f}, 최솟값 {nb.min() / M_:+.3f} 백만 원. 관측값보다 더 줄어든(≤ {dw_mean / M_:+.3f}) 비율 {(nb <= dw_mean).mean():.1%}")
    return dw_mean


def selftest() -> int:
    """합성 자료: 분위 3(인덱스 2)에서만 예측이 6% 높게 틀리고 나머지는 정확하다. 오라클이 배율 0.94 근처를 고르고 ΔW < 0, 다른 분위는 1.00이어야 한다."""
    rng = np.random.default_rng(1)
    n = 400
    a = rng.uniform(50, 100, n)
    q = rng.integers(0, 5, n)
    fc = a * np.where(q == 2, 1.06, 1.0)
    wt = np.ones(n)
    tot, pick, per = oracle(a, fc, wt, q)
    assert pick[2] == 0.94 and all(pick[k] == 1.0 for k in (0, 1, 3, 4)), pick
    assert tot < 0 and all(abs(per[k]) < 1e-9 for k in (0, 1, 3, 4)), (tot, per)
    # 분위 −1(AOD 없음)은 건드리지 않는다
    q2 = q.copy()
    q2[:10] = -1
    t2, _, _ = oracle(a, fc, wt, q2)
    assert t2 >= tot
    # 경계·분위 배정
    e = edges_of(np.arange(100.0))
    qq = quint(np.array([0.0, 19.7, 19.8, 20.0, 99.0]), e)          # 경계값은 위 분위로 간다 (side="right")
    assert qq.tolist() == [0, 0, 1, 1, 4], qq
    # 같은 배율
    cells = [{"a": a, "fc": fc, "wt": wt, "q": q}]
    pm = pooled_pick(cells, "q")
    assert pm[2] == 0.94
    print("selftest 통과")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a_ = ap.parse_args()
    if a_.selftest:
        return selftest()
    import pipeline as P
    from scoring import PENALTY_RATE, k_of
    from validate import OUTD
    from cv3_fx import JUDGE, RUN_SETS, dg_params
    from cv3_p3 import bundle_w_p3
    from rejudge_tiers import check_log
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    aod = load_aod()
    print(f"AOD 저장본: 대상일 {len(aod)}일 ({aod.index.min()} ~ {aod.index.max()})")
    cells, W = [], {}
    for f in JUDGE:
        for s in RUN_SETS:
            g, fc, r, _, _ = bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
            W[(s, f)] = r["W"]
            m = np.isin(g.ts.dt.hour.to_numpy(), MID)
            wt_all = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts)
            a = g.actual.to_numpy(dtype="float64")
            cells.append({"label": f"{s} {f}", "a": a[m], "fc": fc[m], "wt": wt_all[m], "d": g.d.to_numpy()[m],
                          "err_pct": ((fc - a) / g.cap.to_numpy(dtype="float64") * 100)[m]})
            cells[-1]["wfull"] = r["W"]
    check_log(W, {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P3+DG")
    lines = [f"[AOD 5분위 진단] 기준 P3+DG W는 로그 cv3p3와 1원 이내 일치. 한낮 행(ts 11~15) 4칸: " + ", ".join(f"{c['label']} {len(c['a']):,}행" for c in cells),
             "한낮 W (P3+DG, 백만 원): " + ", ".join(f"{c['label']} {float((c['wt'] * np.abs(c['fc'] - c['a'])).sum()) / M_:.2f}" for c in cells)
             + " | 칸 전체 W: " + ", ".join(f"{c['wfull'] / M_:.2f}" for c in cells)]
    rows = []
    out = {}
    for name, col in (("총 AOD", "tot"), ("먼지 AOD (참고)", "dust")):
        out[col] = run_table(cells, aod[col], name, lines, rows)
    dw = out["tot"] / M_
    lines.append("\n===== 판정 =====")
    lines.append(f"총 AOD 오라클 ΔW(4칸 평균) {dw:+.3f} 백만 원, 기준 {THRESH_M:+.1f}M (더 줄어야 통과). 먼지 AOD(참고) {out['dust'] / M_:+.3f}")
    lines.append("→ AOD를 닫는다 (> −1.0M)" if dw > THRESH_M else "→ 통과(≤ −1.0M). G6 설계 초안만 쓴다 (학습·제출 없음)")
    txt = "\n".join(lines)
    print(txt)
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
