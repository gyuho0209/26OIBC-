"""[P1] G2·G3·G4·H 저장 예측의 같은 가중치 평균 실험. 규칙: CLAUDE.md [P1] (2026-11-05 09:10 실행 전 고정, 커밋 2473415).
설계·계산 순서: 그 커밋의 docs/PLAN_p1_20261105.md. 후보는 P1 하나, 판정 fold는 fold2·3, 시드 세트 S1·S2. 기준은 G2+DG(cv3g2 저장 예측). 네 모델 모두 결과를 본 뒤의 실험이다.

    python src/cv3_p1.py                    # 사전 확인 → 보고 (experiment_log 기록 없음)
    python src/cv3_p1.py --report-only      # 규칙 확인 → 보고만
    python src/cv3_p1.py --report-only --log  # 보고 + experiment_log 기록 (cv3p1:P1:<세트>:<fold>, memo:저장 예측 앙상블 P1 판정)
    python src/cv3_p1.py --check-only       # 규칙·저장본·s·t̄ 기록만 확인 (W 계산 없음)

피처 생성 시각·원천 종류: 새 피처가 없다. 네 모델의 입력은 각 모델 규칙 그대로다(G1·G2·G3 외부 열 −665분, G4 −481분, 예보 열은 D-1 10·17시 발행, 태양 계산은 수식, 달력은 고정값).
계산: 예측 = max(0, (X_G2 + X_G3 + X_G4 + X_H) ÷ 4 × (1 + s(t − t̄))). X_m = 모델 m의 세트 안 시드 3개 발전소별 중앙값의 mirror 묶음 합. 가중치와 모델 구성은 고정이고 인자로 바꿀 수 없다.

사전 확인 (하나라도 실패하면 판정하지 않는다, 기준 완화·우회 없음):
  규칙 고정 확인, selftest 전체 일치, 저장 예측 16개 존재, 네 모델 16칸 W = 로그 1원 이내, 네 모델의 묶음 행과 실적이 같음, s·t̄가 네 모델에 같음.
계산 뒤 점검: 모든 칸에서 P1 W ≤ 네 모델 W 평균 (절대오차의 볼록성). 어긋나면 코드 오류로 보고 기록하지 않는다.
학습이 없으므로 전원·다른 세션·E4 재현·manifest·권역 표·누출·동적 검사는 판정 단계에서 하지 않는다 ([P1]).
저장: outputs/p1_status.txt, outputs/p1_run.log, --log일 때 experiment_log. 새 예측 파일과 제출 파일은 만들지 않는다. 평가 구간 SMP는 읽지 않는다 (학습 구간 train SMP만).
"""
from __future__ import annotations
import argparse, datetime, itertools, os, re, subprocess, sys, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, log_experiment
from cv3_seedsets import SETS, pred_path
from cv3_bc import day_w
from cv3_dg import years
from cv3_fx import RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, Tee, bundle_w, dg_params
from cv3_p2 import dg_apply
from rejudge_tiers import v2_stats, tier_v2, check_log

M_ = 1e6
MODELS = ("G2", "G3", "G4", "H")                # 고정. 결과를 본 뒤 빼거나 더하지 않는다 ([P1])
TAGS = {"G2": "E4csF1G2", "G3": "E4csF1G3", "G4": "E4csF1G4", "H": "E4csF1G2H"}
LOGS = {"G2": "cv3g2:G2", "G3": "cv3g3:G3", "G4": "cv3g4:G4", "H": "cv3h:H"}
WEIGHT = 0.25                                   # 고정. 결과를 본 뒤 바꾸지 않는다 ([P1])
BASE = "G2"
SUB_A_MAX = -1.2                                # [P1-SUB] 제출 파일 생성 기준 (백만 원). 결과를 보기 전에 사용자가 정했다
RULE_KEY = "[P1] 저장 예측 앙상블 판정 (2026-11-05 09:10 실행 전 고정"
SUB_KEY = "판정이 리더보드 후보여도 A ≤ −1.2M일 때만 제출 파일을 만든다"
RULE_COMMIT = "2473415"
MEMO = "memo:저장 예측 앙상블 P1 판정"
BOUND_TOL = 0.01                                # 원. 부동소수점 여유
STATUS = f"{OUTD}/p1_status.txt"
RUNLOG = f"{OUTD}/p1_run.log"
LAST = ["시작 전"]
DG_TEXT = re.compile(r"s ([+\-]\d+\.\d+)%/년, t̄ (\d+\.\d+)년")


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def ensemble(xs) -> np.ndarray:
    """B = (X_G2 + X_G3 + X_G4 + X_H) ÷ 4. 모델 수가 4가 아니거나 길이가 다르거나 NaN이 있으면 ValueError."""
    xs = [np.asarray(x, dtype="float64") for x in xs]
    if len(xs) != len(MODELS) or len({x.shape for x in xs}) != 1:
        raise ValueError(f"입력 {len(xs)}개, 모양 {[x.shape for x in xs]}")
    if any(np.isnan(x).any() for x in xs):
        raise ValueError("입력에 NaN이 있음")
    return WEIGHT * np.sum(xs, axis=0)


def same_rows(frames: dict) -> None:
    """네 모델의 묶음 행(group, ts)과 실적이 같아야 한다. 어긋나면 AssertionError."""
    assert tuple(frames) == MODELS, f"모델 구성이 다름 {tuple(frames)}"
    b = frames[BASE]
    for m in MODELS:
        g = frames[m]
        assert b[["group", "ts"]].equals(g[["group", "ts"]]), f"{m}: 묶음 행이 {BASE}와 다름"
        assert np.array_equal(b.actual.to_numpy(dtype="float64"), g.actual.to_numpy(dtype="float64")), f"{m}: 실적이 {BASE}와 다름"


def check_bound(w_p1: float, w_models) -> float:
    """P1 W ≤ 네 모델 W 평균 (절대오차의 볼록성). 어긋나면 AssertionError. 분산 효과(평균 − P1)를 돌려준다."""
    avg = float(np.mean(list(w_models)))
    assert w_p1 <= avg + BOUND_TOL, f"P1 W {w_p1:,.3f} > 네 모델 W 평균 {avg:,.3f} → 코드 오류"
    return avg - w_p1


def p1_from(frames: dict, f: str, par: dict, smp, smp_df) -> tuple:
    """frames[m] = bundle_w 결과. 평균 → DG. 반환 형식은 cv3_fx.bundle_w와 같다 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W)."""
    same_rows({m: frames[m][0] for m in MODELS})
    g = frames[BASE][0]
    xs = [frames[m][0].forecast.to_numpy(dtype="float64") for m in MODELS]
    if any((x < 0).any() for x in xs):
        raise AssertionError("묶음 예측에 음수가 있음")
    s_, tb, _ = par[f]
    t = years(g.ts)
    fc = dg_apply(ensemble(xs), s_, t, tb)
    after = float(np.abs(fc - ensemble([frames[m][1] for m in MODELS])).max())      # DG 뒤 평균과 값이 같아야 한다 ([P1] 계산 순서)
    if after >= 1e-6:
        raise AssertionError(f"평균 뒤 DG와 DG 뒤 평균의 최대 차이 {after:.3e} kWh")
    r = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
    return g, fc, r, day_w(g, fc, smp)


def model_frames(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> dict:
    return {m: bundle_w(st, f, TAGS[m], par, mirror, cap, smp, smp_df) for m in MODELS}


def bundle_w_p1(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """저장 예측 4개 → 평균 → DG. 형식은 cv3_fx.bundle_w와 같다 (diag_fx_gap이 쓴다)."""
    return p1_from(model_frames(st, f, par, mirror, cap, smp, smp_df), f, par, smp, smp_df)


def pair_stats(err: dict, fc: dict, mask: np.ndarray, base_mean: float) -> tuple[dict, dict]:
    """모델 쌍별 (오차 상관, |예측 차이| 평균 ÷ 기준 평균). mask = 한낮 행."""
    corr, size = {}, {}
    for a, b in itertools.combinations(MODELS, 2):
        corr[(a, b)] = float(np.corrcoef(err[a][mask], err[b][mask])[0, 1])
        size[(a, b)] = float(np.abs(fc[a][mask] - fc[b][mask]).mean() / base_mean)
    return corr, size


def sub_gate(final: str, a_m: float) -> bool:
    """[P1-SUB] 제출 파일 생성 기준: 최종 판정이 리더보드 후보이고 A ≤ −1.2M (사용자 승인은 별도)."""
    return final == CAP_TIER and a_m <= SUB_A_MAX


def gate_from_log(log: pd.DataFrame) -> tuple[bool, str]:
    """experiment_log의 P1 판정 기록으로 [P1-SUB] 생성 기준을 확인한다. 반환 (통과 여부, 설명). 기록이 없으면 통과 아님."""
    memo = log.loc[log.experiment == MEMO, "change"]
    if memo.empty:
        return False, f"{MEMO} 행 없음"
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    names = [(f"cv3p1:P1:{s}:{f}", f"{LOGS[BASE]}:{s}:{f}") for s in RUN_SETS for f in JUDGE]
    miss = [n for pair in names for n in pair if n not in W.index]
    if miss:
        return False, f"로그 행 없음 {miss}"
    a_m = float(np.mean([W[c] - W[b] for c, b in names])) / M_
    m = re.search(r"최종 ([^.]+?)\.", str(memo.iloc[-1]))
    final = m.group(1) if m else "(판정 문구 없음)"
    return sub_gate(final, a_m), f"최종 {final}, A {a_m:+.3f}M, 기준: {CAP_TIER} + A ≤ {SUB_A_MAX}M"


def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    if RULE_KEY not in text or SUB_KEY not in text:
        sys.exit("[사전 확인 실패] CLAUDE.md에 [P1] 규칙이나 [P1-SUB] 생성 기준이 없음")
    if MODELS != ("G2", "G3", "G4", "H") or WEIGHT != 0.25 or tuple(TAGS) != MODELS or tuple(LOGS) != MODELS or BASE != "G2" or SUB_A_MAX != -1.2:
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: {MODELS}, {WEIGHT}, {BASE}, {SUB_A_MAX}")
    done(f"규칙 고정 확인: 모델 {'·'.join(MODELS)}, 가중치 {WEIGHT}, 제출 파일 생성 기준 A ≤ {SUB_A_MAX}M")


def check_store() -> None:
    miss = [pred_path(TAGS[m], s, f) for m in MODELS for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(TAGS[m], s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장 예측 없음: {miss}")
    n = len(MODELS) * len(RUN_SETS) * len(JUDGE)
    if n != 16:
        sys.exit(f"[사전 확인 실패] 칸 수 {n}")
    done(f"저장 예측 {n}개 존재")


def check_dg_same(log: pd.DataFrame, par: dict) -> None:
    """네 모델의 로그 16행에 적힌 s·t̄가 같고, 이번 계산값과 같아야 한다."""
    for f in JUDGE:
        want = (f"{par[f][0] * 100:+.3f}", f"{par[f][1]:.3f}")
        for m in MODELS:
            for s in RUN_SETS:
                rows = log.loc[log.experiment == f"{LOGS[m]}:{s}:{f}", "change"]
                got = DG_TEXT.search(str(rows.iloc[-1])) if not rows.empty else None
                if got is None or got.groups() != want:
                    sys.exit(f"[사전 확인 실패] {LOGS[m]}:{s}:{f} s·t̄ 기록 {got.groups() if got else '없음'} ≠ 계산값 {want}")
    done("s·t̄가 네 모델 로그 16행과 계산값에서 같음: " + ", ".join(f"{f} {par[f][0] * 100:+.3f}%/년, {par[f][1]:.3f}년" for f in JUDGE))


def run_selftest() -> None:
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")


def report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    W, D, RES, BD, MW, MID, CORR, SIZE, EFFECT = {}, {}, {}, {}, {}, {}, {}, {}, {}
    rows = []
    # ---- 네 모델 W 대조와 점검을 모두 끝낸 뒤에만 판정을 출력한다
    log_keys = {}
    for f in JUDGE:
        for s in RUN_SETS:
            fr = model_frames(s, f, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc = p1_from(fr, f, par, smp, smp_df)
            gb, fb, rb, db = fr[BASE]
            W[("base", s, f)], W[("cand", s, f)] = rb["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = db, dc
            RES[(s, f)] = rc
            a = gb.actual.to_numpy(dtype="float64")
            wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
            h = gb.ts.dt.hour.to_numpy()
            mid = np.isin(h, list(range(11, 16)))
            dw = wt * (np.abs(fc - a) - np.abs(fb - a))
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rb["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            fcs = {m: fr[m][1] for m in MODELS}
            for m in MODELS:
                MW[(m, s, f)] = fr[m][2]["W"]
                log_keys[(m, s, f)] = f"{LOGS[m]}:{s}:{f}"
                MID[(m, s, f)] = float((wt * np.abs(fcs[m] - a))[mid].sum())
            MID[("P1", s, f)] = float((wt * np.abs(fc - a))[mid].sum())
            CORR[(s, f)], SIZE[(s, f)] = pair_stats({m: fcs[m] - a for m in MODELS}, fcs, mid, float(fb[mid].mean()))
            EFFECT[(s, f)] = check_bound(rc["W"], [MW[(m, s, f)] for m in MODELS])
            rows.append({"세트": s, "fold": f, "기준 G2+DG W (원)": f"{rb['W']:,.0f}", "P1+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log(MW, log_keys, log, "네 모델")
    done(f"네 모델 {len(MW)}칸 W = 로그 (1원 이내), 묶음 행·실적 같음, 평균 뒤 DG = DG 뒤 평균, 모든 칸 P1 W ≤ 네 모델 W 평균")
    print("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()))
    print("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))

    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        print(f"  {s}: " + " / ".join(f"{dws[s][f] / M_:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M_:+.3f} 백만 원")
    print("  두 세트 평균: " + " / ".join(f"{dmean[f] / M_:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M_:+.3f} 백만 원")

    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    gate = sub_gate(final, st["A"])
    print("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 G2+DG) ===")
    print(f"A = {st['A']:+.3f} 백만 원")
    print(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P1-LB]를 따름). 차이 없음(유지)이나 기각이면 제출하지 않음")
    print(f"[P1-SUB] 제출 파일 생성 기준 (리더보드 후보 + A ≤ {SUB_A_MAX}M): {'충족 → 생성 여부는 사용자 승인' if gate else '불충족 → 제출 파일을 만들지 않음'}")

    # 참고 출력 (판정에 안 씀)
    cells = [(s, f) for f in JUDGE for s in RUN_SETS]
    head = [f"{f} {s}" for s, f in cells]
    ref = {}
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    print(f"\n=== (참고 1) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    print(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for (s, f), h_ in zip(cells, head):
            row[h_] = f"{BD[(s, f)][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[c][lab] for c in cells]) / M_:+.3f}"
        brows.append(row)
    print("\n=== (참고 2) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))

    pairs = list(itertools.combinations(MODELS, 2))
    corr_avg = {p: float(np.mean([CORR[c][p] for c in cells])) for p in pairs}
    size_avg = {p: float(np.mean([SIZE[c][p] for c in cells])) for p in pairs}

    def pair_table(src: dict, avg: dict, fmt_: str, scale: float = 1.0) -> str:
        out = []
        for p in pairs:
            row = {"쌍": f"{p[0]}·{p[1]}"}
            for c, h_ in zip(cells, head):
                row[h_] = fmt_.format(src[c][p] * scale)
            row["4칸 평균"] = fmt_.format(avg[p] * scale)
            out.append(row)
        return pd.DataFrame(out).to_string(index=False)

    print("\n=== (참고 3) 모델 쌍별 한낮 오차 상관 (ts 11~15, DG 뒤 예측 − 실적) ===\n" + pair_table(CORR, corr_avg, "{:.3f}"))
    print(f"6쌍 평균 {np.mean(list(corr_avg.values())):.3f}")

    mrows = []
    for m in MODELS + ("P1",):
        wf = (lambda c: W[("cand", c[0], c[1])]) if m == "P1" else (lambda c, m=m: MW[(m, c[0], c[1])])
        row = {"모델": m, "전체 W 평균 (M)": f"{np.mean([wf(c) for c in cells]) / M_:.3f}"}
        for c, h_ in zip(cells, head):
            row[f"ΔW {h_}"] = f"{(wf(c) - W[('base', c[0], c[1])]) / M_:+.3f}"
        row["전체 ΔW 평균"] = f"{np.mean([wf(c) - W[('base', c[0], c[1])] for c in cells]) / M_:+.3f}"
        row["한낮 W 평균 (M)"] = f"{np.mean([MID[(m, c[0], c[1])] for c in cells]) / M_:.3f}"
        row["한낮 ΔW 평균"] = f"{np.mean([MID[(m, c[0], c[1])] - MID[(BASE, c[0], c[1])] for c in cells]) / M_:+.3f}"
        mrows.append(row)
    print("\n=== (참고 4) 모델별 전체·한낮 W와 G2+DG 대비 ΔW (백만 원) ===\n" + pd.DataFrame(mrows).to_string(index=False))

    eff_avg = float(np.mean(list(EFFECT.values())))
    print("\n=== (참고 5) 분산 효과 = 네 모델 W 평균 − P1 W (백만 원) ===")
    print(", ".join(f"{h_} {EFFECT[c] / M_:+.3f}" for c, h_ in zip(cells, head)) + f" | 평균 {eff_avg / M_:+.3f}")
    print("\n=== (참고 6) 모델 쌍별 한낮 예측 차이 크기 (|차이| 평균 ÷ G2+DG 평균, %) ===\n" + pair_table(SIZE, size_avg, "{:.3f}", 100.0))
    print(f"6쌍 평균 {np.mean(list(size_avg.values())) * 100:.3f}%")

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    names = [f"cv3p1:P1:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p1 또는 memo:저장 예측 앙상블 P1 판정 행이 이미 있음 → 추가 안 함")
    text0 = "[P1] G2·G3·G4·H 저장 예측의 같은 가중치(1/4) 평균, 평균 뒤 DG"
    log_experiment([(f"cv3p1:P1:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    corr_txt = ", ".join(f"{a}·{b} {corr_avg[(a, b)]:.3f}" for a, b in pairs)
    memo = (f"{text0}, src/cv3_p1.py: 기준 G2+DG(cv3g2), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". [P1-SUB] 생성 기준(리더보드 후보 + A ≤ {SUB_A_MAX}M) {'충족' if gate else '불충족'}. "
            f"참고(판정에 안 씀) fold3 2025-01~05 S1 {ref['S1'] / M_:+.3f}M, S2 {ref['S2'] / M_:+.3f}M, 두 세트 평균 {ref_mean / M_:+.3f}M, "
            f"분산 효과 평균 {eff_avg / M_:+.3f}M, 한낮 오차 상관 {corr_txt}, 한낮 예측 차이 크기 6쌍 평균 {np.mean(list(size_avg.values())) * 100:.3f}%. "
            f"네 모델 모두 결과를 본 뒤의 실험이고 가중치와 모델 구성은 고정이다. 실행 전 예상은 차이 없음(유지). 사전 확인 모두 통과. "
            f"규칙은 CLAUDE.md [P1] 2026-11-05 09:10 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p1 행 {len(names)}개와 {MEMO} 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    check_rule()
    if not a.report_only:
        run_selftest()
    check_store()
    check_dg_same(log, par)
    if a.check_only:
        print("검사 통과")
        return
    report(par, mirror, cap, smp, smp_df, log, a.log)
    done("보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true", help="selftest 없이 보고만")
    ap.add_argument("--log", action="store_true", help="보고 뒤 experiment_log에 기록 (--report-only와 함께)")
    ap.add_argument("--check-only", action="store_true", help="규칙·저장본·s·t̄ 기록만 확인 (W 계산 없음)")
    a = ap.parse_args()
    if a.log and not a.report_only:
        sys.exit("--log는 --report-only와 함께 쓴다")
    if a.check_only:
        a.report_only = True
        run(a)
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    status("시작 (" + ("보고만" if a.report_only else "사전 확인 + 보고") + ")")
    try:
        run(a)
    except SystemExit as e:
        if e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        status(f"오류로 중단: {type(e).__name__}: {e}")
        with open(STATUS, "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc() + "\n")
        raise
    status("완료")


if __name__ == "__main__":
    main()
