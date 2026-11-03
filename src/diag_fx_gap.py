"""F1 제출 전 점검 (학습 없음, 읽기 전용. --log일 때만 experiment_log에 memo 한 줄 추가).
규칙: 사용자 지시 (2026-11-03 00:00 고정, 결과 보기 전).

    python src/diag_fx_gap.py         # 표 출력만
    python src/diag_fx_gap.py --log   # 표 출력 + experiment_log memo (이미 있으면 추가 안 함)

값 = 묶음·시각별 |F1+DG 예측 − cs+DG 예측|의 평균 ÷ 예측 평균.
  (1) fold3 검증 예측, 시드 세트 S1·S2 (세트 안 시드 3개의 발전소별 중앙값, mirror, fold3 학습 구간의 s·t̄)
  (2) 평가 구간 제출 파일 e4csfx5_mirror_dg vs e4cs5_mirror_dg (시드 5개, [DG-final])
판정: (2)가 (1)의 0.5~2배이면 통과. 아니면 5회차 제출을 멈추고 원인을 찾는다.

규칙 문구에 없는 세부 해석 (결과를 보기 전 이 문서에 고정):
  - 묶음·시각별 = (묶음, ts) 행마다 절대 차이를 내고 모든 행을 평균한 값 하나.
  - 분모 = cs+DG 예측 평균 (비교 기준 쪽). 분자와 같은 행으로 계산한다.
  - (1) = S1 값과 S2 값의 평균. 두 세트 예측을 먼저 평균하지 않는다 (앙상블이 커져 차이가 줄어든다).
  - 밤 행은 양쪽 모두 0이어서 값에 영향이 없다. 행을 따로 거르지 않는다.
참고 (판정에 안 씀): S1·S2 각각, 분모 F1+DG, 묶음별, 시간대별, fold3 대상일 2025-01-01~2025-05-31.

입력 생성 시각: 저장된 예측과 제출 파일의 예측값만 쓴다 (전날 17시 이전 발행 예보로 만든 값).
fold3 재현 확인에는 학습 구간 train/smp.csv만 쓴다. 평가 구간 실적·실측·SMP는 읽지 않는다.
"""
from __future__ import annotations
import argparse, hashlib, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validate import OUTD, log_experiment
from cv3_fx import TAG, CS_TAG, RUN_SETS, BANDS, REF_FROM, REF_TO, dg_params, bundle_w
from rejudge_tiers import check_log

FOLD = "fold3"
F1_SUB, CS_SUB = "e4csfx5_mirror_dg", "e4cs5_mirror_dg"
F1_SHA_PREFIX = "58A23BEA9ED8D01D"                # 커밋 52b0167 기록
LO, HI = 0.5, 2.0
MEMO = "memo:F1 제출 전 점검"
SUB = os.path.join(P.ROOT, "outputs", "submissions")


def gap(f1: np.ndarray, cs: np.ndarray, base: np.ndarray | None = None) -> float:
    """|F1 − cs| 평균 ÷ 예측 평균 (기본 분모 = cs)."""
    return float(np.abs(f1 - cs).mean() / (cs if base is None else base).mean())


def table(f1: np.ndarray, cs: np.ndarray, group: np.ndarray, hour: np.ndarray) -> dict:
    """참고 항목별 값. 합계가 0인 구간(밤)은 NaN."""
    out = {"전체": gap(f1, cs), "전체(분모 F1+DG)": gap(f1, cs, f1)}
    for g in sorted(set(group)):
        m = group == g
        out[f"묶음 {g}"] = gap(f1[m], cs[m])
    for name, hours in BANDS:
        m = np.isin(hour, hours)
        out[name] = gap(f1[m], cs[m]) if m.any() and cs[m].sum() > 0 else float("nan")
    return out


def load_sub(name: str) -> pd.DataFrame:
    f = pd.read_csv(os.path.join(SUB, name, "forecast.csv"), dtype={"ts": str})
    if list(f.columns) != ["group", "ts", "forecast_kwh"]:
        sys.exit(f"[중단] {name} 열이 다름: {list(f.columns)}")
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="store_true", help="experiment_log에 memo 한 줄 추가")
    a = ap.parse_args()

    # ---- (2) 평가 구간 제출 파일
    sha = {n: hashlib.sha256(open(os.path.join(SUB, n, "forecast.csv"), "rb").read()).hexdigest().upper() for n in (F1_SUB, CS_SUB)}
    if not sha[F1_SUB].startswith(F1_SHA_PREFIX):
        sys.exit(f"[중단] {F1_SUB} 해시가 생성 기록과 다름: {sha[F1_SUB][:16]}")
    c1, c2 = (pd.read_csv(os.path.join(SUB, n, "composition.csv")) for n in (F1_SUB, CS_SUB))
    if not c1.equals(c2):
        sys.exit("[중단] 두 제출 파일의 구성이 다름")
    a1, a2 = load_sub(F1_SUB), load_sub(CS_SUB)
    if not a1[["group", "ts"]].equals(a2[["group", "ts"]]):
        sys.exit("[중단] 두 제출 파일의 행(묶음, ts)이 다름")
    f1_e, cs_e = a1.forecast_kwh.to_numpy(float), a2.forecast_kwh.to_numpy(float)
    g_e, h_e = a1.group.astype(str).to_numpy(), a1.ts.str.slice(11, 13).astype(int).to_numpy()
    T2 = table(f1_e, cs_e, g_e, h_e)
    print(f"(2) 평가 구간: {len(a1):,}행, F1+DG {f1_e.sum() / 1000:,.1f} MWh, cs+DG {cs_e.sum() / 1000:,.1f} MWh, "
          f"F1 해시 {sha[F1_SUB][:16]}, cs 해시 {sha[CS_SUB][:16]}")

    # ---- (1) fold3 검증 예측 (F1+DG·cs+DG W가 로그와 1원 이내인지 확인)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    T1, REF, W_f, W_c = {}, {}, {}, {}
    for st in RUN_SETS:
        gf, ff, rf, _ = bundle_w(st, FOLD, TAG, par, mirror, cap, smp, smp_df)
        gc, fc, rc, _ = bundle_w(st, FOLD, CS_TAG, par, mirror, cap, smp, smp_df)
        if not gf[["group", "ts"]].equals(gc[["group", "ts"]]):
            sys.exit(f"[중단] {st} fold3 묶음 행이 다름")
        W_f[(st, FOLD)], W_c[(st, FOLD)] = rf["W"], rc["W"]
        T1[st] = table(ff, fc, gf.group.astype(str).to_numpy(), gf.hour.to_numpy())
        d = pd.to_datetime(pd.Series(gf.d.to_numpy())).dt.date.to_numpy()
        m = (d >= REF_FROM) & (d <= REF_TO)
        REF[st] = gap(ff[m], fc[m])
        print(f"(1) {st}: {len(gf):,}행, F1+DG {ff.sum() / 1000:,.1f} MWh, cs+DG {fc.sum() / 1000:,.1f} MWh, ts 시간대 {gf.ts.dt.tz}")
    check_log(W_f, {k: f"cv3fx:F1:{k[0]}:{FOLD}" for k in W_f}, log, "F1+DG")
    check_log(W_c, {k: f"cv3csdg:{k[0]}:{FOLD}" for k in W_c}, log, "cs+DG")
    print("저장 예측의 fold3 W = 로그 cv3fx·cv3csdg (1원 이내) 확인")

    # ---- 판정
    v1 = float(np.mean([T1[s]["전체"] for s in RUN_SETS]))
    v2 = T2["전체"]
    ratio = v2 / v1
    ok = LO <= ratio <= HI
    verdict = "통과" if ok else "실패 → 5회차 제출 중단, 원인 조사"

    rows = []
    for k in T2:
        o1 = float(np.mean([T1[s][k] for s in RUN_SETS])) if all(k in T1[s] for s in RUN_SETS) else float("nan")
        rows.append({"항목": k, "S1 %": T1["S1"].get(k, float("nan")) * 100, "S2 %": T1["S2"].get(k, float("nan")) * 100,
                     "(1) %": o1 * 100, "(2) %": T2[k] * 100, "(2)÷(1)": T2[k] / o1 if o1 else float("nan")})
    print("\n" + pd.DataFrame(rows).set_index("항목").round(3).to_string())
    ref_avg = float(np.mean(list(REF.values())))
    print(f"\n참고: fold3 대상일 {REF_FROM}~{REF_TO} S1 {REF['S1'] * 100:.3f}%, S2 {REF['S2'] * 100:.3f}%, "
          f"평균 {ref_avg * 100:.3f}% → (2)÷이 값 = {v2 / ref_avg:.3f}배")
    print(f"참고: (2)÷S1 = {v2 / T1['S1']['전체']:.3f}배, (2)÷S2 = {v2 / T1['S2']['전체']:.3f}배")
    print(f"\n판정: (1) {v1 * 100:.3f}%, (2) {v2 * 100:.3f}%, (2)÷(1) = {ratio:.3f}배, 기준 {LO}~{HI}배 → {verdict}")

    if not a.log:
        return
    if (log.experiment == MEMO).any():
        print(f"experiment_log에 '{MEMO}' 행이 이미 있음 → 추가 안 함")
        return
    next_step = "5회차 제출 조건 중 이 점검은 충족." if ok else "5회차 제출을 멈추고 원인을 찾는다."
    text = (f"F1 제출 전 점검 (규칙: 사용자 지시, 2026-11-03 00:00 고정, 결과 확인 전. src/diag_fx_gap.py, 세부 해석은 결과 확인 전 코드 문서에 고정): "
            f"값 = (묶음, ts) 행 |F1+DG − cs+DG| 평균 ÷ cs+DG 평균. (1) fold3 S1 {T1['S1']['전체'] * 100:.3f}%, S2 {T1['S2']['전체'] * 100:.3f}%, "
            f"평균 {v1 * 100:.3f}%. (2) 평가 구간 {F1_SUB} vs {CS_SUB} {v2 * 100:.3f}%. (2)÷(1) = {ratio:.3f}배, 기준 {LO}~{HI}배 → {'통과' if ok else '실패'}. "
            f"{next_step} 참고(판정에 안 씀): fold3 대상일 {REF_FROM}~{REF_TO} 평균 {ref_avg * 100:.3f}%, 한낮(11~15) (1) "
            f"{np.mean([T1[s]['한낮(11~15)'] for s in RUN_SETS]) * 100:.3f}%, (2) {T2['한낮(11~15)'] * 100:.3f}%. "
            f"F1 해시 {sha[F1_SUB][:16]}, cs 해시 {sha[CS_SUB][:16]}. 평가 구간 실적·SMP 미사용.")
    log_experiment([(MEMO, text, "NA", "NA", "NA", "NA")])
    print(f"experiment_log에 '{MEMO}' 행 추가")


if __name__ == "__main__":
    main()
