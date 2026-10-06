"""블렌드 50:50 재검증: 시드 세트별 (3구간, mirror).

    python src/cv3_seedsets.py                      # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_blend_seedsets.py                # 묶음 모델 학습 → 보고
    python src/cv3_blend_seedsets.py --resume       # 중단된 실행 이어서: 저장된 fold는 읽어서 쓰고 남은 fold만 학습
    python src/cv3_blend_seedsets.py --report-only  # 저장된 예측으로 보고만

발전소 합산 예측(E4)은 저장본을 그대로 사용: S0 = cv3_pred_E4ens3, S1·S2 = cv3_seedpred_E4 (세트 안 시드 3개 중앙값).
묶음 모델(cv3_site_group.group_model)만 같은 시드 세트로 학습 → 시드 3개 중앙값.
  피처 생성 시각: E4 발전소 피처(D-1 10·17시 발행 예보, 결정적 값)의 설비용량 가중 평균 → 예측 시점에 사용 가능.
블렌드 = 0.5 × E4 + 0.5 × 묶음 모델 (묶음 모델이 없는 야간 등은 E4 값). cv3_site_group 2)와 같은 방식.
  S0 = 7·42·123 : 블렌드 W를 cv3sg 로그와 비교해 다르면 중단 (재현 확인). 판정에는 쓰지 않음(참고).
  S1 = 2024·31337·1234,  S2 = 11·99·777
저장: data/processed/cv3_grouppred_<세트>_<fold>.parquet  [group, ts, fc_group, fc_<시드>...]
      이미 있는 파일은 덮어쓰지 않음. experiment_log.csv에는 행 추가만.
전원이 배터리면 시작하지 않음 (--allow-battery로 무시).

판정 (실행 전에 고정, 결과를 보고 바꾸지 않음). S1, S2 각각에서
  (1) 3개 fold 중 2개 이상 W 감소, (2) 3 fold 평균 ΔW < 0, (3) 날짜 단위 부트스트랩 90% 구간 상한 < 0
  을 모두 만족하면 "채택 후보", 아니면 "차이 없음". 최종: S1·S2 모두 채택 후보일 때만 "채택 후보".
  ΔW = 같은 시드 세트의 블렌드 − E4. 일 단위 W는 대상일(ts − 1h) 기준 합계.
  부트스트랩: fold마다 그 fold의 날짜를 복원추출(층화) → fold별 ΔW 합계 → 3 fold 평균.
              1000회, rng 시드 42, 5~95 백분위.
"""
from __future__ import annotations
import argparse, ctypes, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, log_experiment
from cv3 import FOLDS, E4
from cv3_seedsets import SETS, N_BOOT, BOOT_SEED, FOLD_NAMES, fmt, load_ens
from cv3_site_group import group_model, group_eval

CHECK_LOG = "cv3sg:2) 블렌드 50:50"          # S0 재현 확인 대상 로그 행
CHECK_LOG_G = "cv3sg:2) 묶음 단독"            # 참고 출력용
TOL = 500.0                                 # 원. 로그 값(백만원 소수 셋째 자리)과 같은지 판단


def grp_path(s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_grouppred_{s}_{fold}.parquet"


def on_ac_power() -> bool | None:
    """Windows 전원 상태. True=전원 연결, False=배터리, None=알 수 없음."""
    class SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    try:
        s = SPS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return None
        return {1: True, 0: False}.get(s.ACLineStatus)
    except (AttributeError, OSError):
        return None


def power_str() -> str:
    return {True: "전원 연결", False: "배터리", None: "전원 상태 알 수 없음"}[on_ac_power()]


def load_group(s: str, fold: str) -> pd.DataFrame:
    """저장된 묶음 모델 예측 (읽기만). 열 구성이 다르면 중단."""
    g = pd.read_parquet(grp_path(s, fold))
    want = ["group", "ts", "fc_group"] + [f"fc_{sd}" for sd in SETS[s]]
    if list(g.columns) != want:
        sys.exit(f"저장된 묶음 예측 열이 예상과 다름: {grp_path(s, fold)} {list(g.columns)}")
    g["ts"] = g.ts.dt.as_unit("us")
    return g


def blend_table(s: str, fold: str, gp: pd.DataFrame, mirror, cap) -> pd.DataFrame:
    """[group, ts, actual, e4, grp, blend]. 묶음 모델이 없는 시각은 E4 값 (cv3_site_group 2)와 같음)."""
    g = group_eval(load_ens("E4", s, fold), mirror, cap).rename(columns={"forecast": "e4"})
    g = g.merge(gp[["group", "ts", "fc_group"]], on=["group", "ts"], how="left")
    g["grp"] = g.fc_group.fillna(g.e4)
    g["blend"] = 0.5 * g.e4 + 0.5 * g.grp
    return g[["group", "ts", "actual", "e4", "grp", "blend"]]


def settle_col(g: pd.DataFrame, col: str, smp_df) -> dict:
    return settle(g[["group", "ts", "actual"]].assign(forecast=g[col].to_numpy()), smp_df)


def daily_W(g: pd.DataFrame, col: str, smp: pd.Series) -> pd.Series:
    w = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * (g[col] - g.actual).abs().to_numpy()
    return pd.Series(w).groupby(P.target_date(g.ts).to_numpy()).sum()


def train(sites, smp, smp_df, mirror, cap, resume: bool) -> None:
    plan = list(SETS)                                # S0 (재현 확인) → S1 → S2
    exist = [p for s in plan for f in FOLD_NAMES if os.path.exists(p := grp_path(s, f))]
    if exist and not resume:
        sys.exit(f"이미 있는 묶음 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
    t0 = time.time()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    todo = [(s, f) for s in plan for f in FOLD_NAMES if not os.path.exists(grp_path(s, f))]
    print(f"남은 학습: {len(todo)}개 fold {todo} | {power_str()}", flush=True)
    F = None
    if todo:                                         # 학습할 fold가 있을 때만 학습 프레임 준비
        gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
        gen["ts"] = gen.ts.dt.as_unit("us")
        F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
        print(f"[단계 0 완료] 학습 프레임 준비 {fmt(time.time() - t0)}", flush=True)

    for i, s in enumerate(plan, 1):
        ts0, rows, Wb, Wg = time.time(), [], {}, {}
        for name, start, end in FOLDS:
            tf = time.time()
            p = grp_path(s, name)
            if os.path.exists(p):                    # --resume: 이전 실행 결과 재사용 (덮어쓰지 않음)
                gp, how = load_group(s, name), "저장본 사용"
            else:
                gp, _ = group_model(E4, F, start, end, smp, mirror, seeds=SETS[s], keep_seeds=True)
                gp.to_parquet(p, index=False)
                how = f"{fmt(time.time() - tf)}, {power_str()}"
            g = blend_table(s, name, gp, mirror, cap)
            rb, rg = settle_col(g, "blend", smp_df), settle_col(g, "grp", smp_df)
            Wb[name], Wg[name] = rb["W"], rg["W"]
            for kind, r in (("묶음단독", rg), ("블렌드", rb)):
                rows.append((f"cv3blend:{kind}:{s}:{name}",
                             f"3구간 {name} | {kind} (E4 {s} + 묶음 모델 {s} {SETS[s]} 중앙값) | 구성 mirror",
                             r["S"], r["W"], r["R"], r["AE"]))
            print(f"  {s} {name}: 블렌드 W={rb['W'] / 1e6:.3f}M | 묶음 단독 W={rg['W'] / 1e6:.3f}M ({how})",
                  flush=True)
        if s == "S0":
            ok = True
            for name in FOLD_NAMES:
                ref = log.loc[log.experiment == f"{CHECK_LOG}:{name}", "val_W"].iloc[-1]
                ref_g = log.loc[log.experiment == f"{CHECK_LOG_G}:{name}", "val_W"].iloc[-1]
                d = Wb[name] - ref
                ok &= abs(d) < TOL
                print(f"  재현 확인 {name}: 블렌드 재실행 {Wb[name] / 1e6:.6f}M | 로그 {ref / 1e6:.6f}M | "
                      f"차이 {d:+,.1f}원  (묶음 단독 차이 {Wg[name] - ref_g:+,.1f}원)", flush=True)
            if not ok:
                print("[중단] S0 블렌드 재실행 값이 로그와 다름 → 이후 단계 실행 안 함 (묶음 예측 파일은 저장, 로그 행 미기록)",
                      flush=True)
                sys.exit(2)
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():                             # 이전 실행에서 이미 기록한 단계는 다시 쓰지 않음
            n = int(logged.sum())
            if n != len(rows):
                sys.exit(f"[중단] {s} 로그 행이 일부만 있음 ({n}/{len(rows)}) → 확인 필요")
            print(f"  {s} 로그 행은 이미 있음 → 추가 안 함", flush=True)
        else:
            log_experiment(rows)
        print(f"[단계 {i}/{len(plan)} 완료] 묶음 모델 {s} {fmt(time.time() - ts0)} | 누적 {fmt(time.time() - t0)}",
              flush=True)


def report(smp, smp_df, mirror, cap) -> None:
    pd.set_option("display.width", 250)
    M = 1e6
    G, W = {}, {}                                    # (세트, fold) → 묶음 표 / {열: W}
    for s in SETS:
        for f in FOLD_NAMES:
            g = blend_table(s, f, load_group(s, f), mirror, cap)
            G[(s, f)] = g
            W[(s, f)] = {c: settle_col(g, c, smp_df)["W"] for c in ("e4", "grp", "blend")}
    for col, title in (("e4", "E4 (발전소 합산)"), ("grp", "묶음 모델 단독"), ("blend", "블렌드 50:50")):
        t = pd.DataFrame({s: [W[(s, f)][col] / M for f in FOLD_NAMES] for s in SETS}, index=FOLD_NAMES).T
        t["3fold 평균"] = t.mean(axis=1)
        print(f"\n=== {title} W (백만원), 시드 세트별 ===\n" + t.round(3).to_string())

    rng = np.random.default_rng(BOOT_SEED)
    rows, boot_fold = [], []
    for s in SETS:
        dW = {f: (W[(s, f)]["blend"] - W[(s, f)]["e4"]) / M for f in FOLD_NAMES}
        reps = np.zeros(N_BOOT)
        for f in FOLD_NAMES:
            a, b = daily_W(G[(s, f)], "blend", smp), daily_W(G[(s, f)], "e4", smp)
            assert a.index.equals(b.index)
            assert abs(a.sum() - W[(s, f)]["blend"]) < 1.0 and abs(b.sum() - W[(s, f)]["e4"]) < 1.0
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
    print("\n=== 블렌드 − E4 (같은 시드 세트), ΔW 백만원, 평균 ΔW의 날짜 부트스트랩 90% 구간 ===\n"
          + t.round(3).to_string())
    print("\n(fold별 ΔW 부트스트랩 90% 구간, 참고)\n"
          + pd.DataFrame(boot_fold).set_index(["세트", "fold"]).round(3).to_string())
    final = "채택 후보" if all(t.loc[s, "판정"] == "채택 후보" for s in ("S1", "S2")) else "차이 없음"
    print(f"\n블렌드 50:50 최종 판정 (S1·S2 모두 채택 후보일 때만 채택 후보): {final}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    ap.add_argument("--allow-battery", action="store_true", help="배터리 상태여도 학습 시작")
    a = ap.parse_args()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        if on_ac_power() is False and not a.allow_battery:
            sys.exit("[시작 안 함] 배터리로 동작 중 → 전원을 연결하고 다시 실행 (무시하려면 --allow-battery)")
        train(sites, smp, smp_df, mirror, cap, a.resume)
    report(smp, smp_df, mirror, cap)


if __name__ == "__main__":
    main()
