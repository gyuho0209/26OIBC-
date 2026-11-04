"""[P2] G2 발전소 합산과 G2 피처 묶음 모델의 50:50 고정 결합 실험. 규칙: CLAUDE.md [P2] (2026-11-05 04:06 실행 전 고정, 커밋 2f24860).
설계·계산 순서: 그 커밋의 docs/PLAN_p2_20261105.md. 후보는 P2 하나, 판정 fold는 fold2·3, 시드 세트 S1·S2. 기준은 G2+DG(cv3g2 저장 예측). E4 때 cv3blend 결과를 본 뒤의 재시험이다.

    python src/cv3_p2.py --no-other-training           # 사전 확인 → 묶음 모델 학습 → 보고 (experiment_log 기록 없음)
    python src/cv3_p2.py --no-other-training --resume  # 저장된 fold는 읽어서 쓰고 남은 fold만 학습 (사전 확인은 다시 함)
    python src/cv3_p2.py --report-only                 # 저장된 예측으로 보고만
    python src/cv3_p2.py --report-only --log           # 보고 + experiment_log 기록 (cv3p2:P2:<세트>:<fold>, memo:묶음 결합 P2 판정)
    python src/cv3_p2.py --check-only                  # 규칙·권역 표·저장본만 확인 (학습 없음)

피처 생성 시각·원천 종류: 묶음 모델 입력은 G2 피처의 설비용량 가중 평균이다. 생성 시각은 src/gfs_features.py(−665분)와 src/cv3_fx.py 머리말, 예보 열은 D-1 10·17시 발행, 태양 계산은 수식. hour·doy_sin·doy_cos는 ts로, cap_active는 sites.csv 설비용량으로 계산한다. 새 외부 자료와 다운로드는 없다.
계산: 예측 = max(0, (0.5 × S + 0.5 × M) × (1 + s(t − t̄))). S = G2 저장 예측의 mirror 묶음 합, M = 묶음 모델(없는 시각은 S). 비율은 고정이고 인자로 바꿀 수 없다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 사용자 확인으로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·권역 표 고정 확인, 다른 학습 없음, 전원 연결, selftest 전체 일치, 기준 G2+DG W = 로그 1원 이내, GFS manifest.csv SHA256 일치, E4 시드 42 fold1 재현, E4 묶음 모델 재현,
  결측 위치가 설계와 같음, 누출 검사, 평가 구간 동적 검사(G2 설정, F1~F4), 평가 구간 묶음 프레임 점검. 경고(W1~W4)가 하나라도 있으면 보고하고 멈춘다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 fold 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_grouppred_G2_<세트>_<fold>.parquet, outputs/p2_fold_times.csv, outputs/p2_gain.csv, outputs/p2_status.txt, outputs/p2_availability_report.csv, outputs/p2_run.log. 제출 파일은 만들지 않는다.
"""
from __future__ import annotations
import argparse, datetime, gc, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from scoring import settle
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, bundle_w, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_site_group import G_PARAMS, G_ROUNDS, group_frame, group_model
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_FEATS, G2_KINDS, G2_REGIONS, GFS_FEATS, GFS_KINDS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
BASE_TAG = "E4csF1G2"
RULE_KEY = "[P2] 묶음 모델 50:50 결합 판정 (2026-11-05 04:06 실행 전 고정"
RULE_COMMIT = "2f24860"
MEMO = "memo:묶음 결합 P2 판정"
BLEND_WEIGHT = 0.5                   # 고정. 결과를 본 뒤 바꾸지 않는다 ([P2])
DROP = ("cap", "lat", "lon", "hour", "doy_sin", "doy_cos")      # group_model이 입력에서 빼는 열
GROUP_EXTRA = ["hour", "doy_sin", "doy_cos", "cap_active"]      # group_model이 더하는 열
N_G2, N_INPUT, N_GROUP = 163, 157, 161
TIMES = f"{OUTD}/p2_fold_times.csv"
GAIN = f"{OUTD}/p2_gain.csv"
STATUS = f"{OUTD}/p2_status.txt"
AV_REPORT = f"{OUTD}/p2_availability_report.csv"
RUNLOG = f"{OUTD}/p2_run.log"
LAST = ["시작 전"]


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def power_ok() -> bool:
    ok = on_ac_power() is True
    if not ok:
        status(f"중단: 학습 중 전원 끊김 ({power_str()})")
        print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 fold 저장본은 남음, --resume으로 이어서 가능", flush=True)
    return ok


def grp_path(s: str, fold: str) -> str:
    return f"{P.PROC}/cv3_grouppred_G2_{s}_{fold}.parquet"


def blend(S: np.ndarray, M: np.ndarray) -> np.ndarray:
    """B = 0.5 × S + 0.5 × M. M이 없는 시각(NaN)은 M = S."""
    S = np.asarray(S, dtype="float64")
    M = np.asarray(M, dtype="float64")
    return BLEND_WEIGHT * S + (1.0 - BLEND_WEIGHT) * np.where(np.isnan(M), S, M)


def dg_apply(x: np.ndarray, s_: float, t: np.ndarray, tb: float) -> np.ndarray:
    """기준 G2+DG와 같은 식. 묶음 예측 × (1 + s(t − t̄)), 0 미만은 0."""
    return np.clip(np.asarray(x, dtype="float64") * (1.0 + s_ * (t - tb)), 0, None)


def attach_group(g: pd.DataFrame, gp: pd.DataFrame) -> np.ndarray:
    """g의 (group, ts) 순서대로 묶음 모델 예측을 돌려준다. 없는 시각은 NaN. 키가 겹치면 AssertionError."""
    m = g[["group", "ts"]].merge(gp[["group", "ts", "fc_group"]], on=["group", "ts"], how="left", validate="one_to_one")
    assert m[["group", "ts"]].equals(g[["group", "ts"]].reset_index(drop=True)), "묶음 행 순서가 바뀜"
    return m.fc_group.to_numpy(dtype="float64")


def load_group(s: str, fold: str) -> pd.DataFrame:
    g = pd.read_parquet(grp_path(s, fold))
    want = ["group", "ts", "fc_group"] + [f"fc_{sd}" for sd in SETS[s]]
    if list(g.columns) != want:
        sys.exit(f"저장된 묶음 예측 열이 예상과 다름: {grp_path(s, fold)} {list(g.columns)}")
    g["ts"] = g.ts.dt.as_unit("us")
    return g


def bundle_w_p2(st: str, f: str, tag: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """저장 예측 → 결합 → DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W). 형식은 cv3_fx.bundle_w와 같다."""
    g = bundles(st, f, mirror, cap, tag=tag)
    s_, tb, _ = par[f]
    fc = dg_apply(blend(g.forecast.to_numpy(dtype="float64"), attach_group(g, load_group(st, f))), s_, years(g.ts), tb)
    r = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
    return g, fc, r, day_w(g, fc, smp)


def group_inputs(cfg: dict) -> list[str]:
    """group_model과 같은 입력 원본 목록."""
    return [f for f in P.feats_for(cfg) if f not in DROP]


def group_feats(site_feats: list[str]) -> list[str]:
    return [f + "_g" for f in site_feats] + GROUP_EXTRA


def eval_group_frame(PR: dict, comp: pd.Series, site_feats: list[str], both=None) -> pd.DataFrame:
    """평가 구간 묶음 프레임. 검증과 같은 뜻이 되도록 태양고도 > 0 행만 묶는다. 실적은 쓰지 않는다 (group_frame이 요구하는 energy 열은 0으로 채우고 act는 쓰지 않는다)."""
    both = P.both_frame if both is None else both
    sel = PR[17].elev.to_numpy() > 0
    return group_frame(both(PR[17][sel], PR[10][sel]).assign(energy=0.0), comp, site_feats)


def check_eval_frame(g: pd.DataFrame, site_feats: list[str], group_cap: pd.Series) -> str:
    """평가 구간 묶음 프레임 점검. 열이 있고, cap_active 최댓값이 구성 설비용량 합과 같아야 한다. 어긋나면 AssertionError."""
    miss = [c for c in group_feats(site_feats) if c not in g.columns]
    assert not miss, f"없는 열 {miss[:5]}"
    got = g.groupby("group").cap_active.max()
    assert set(got.index) == set(group_cap.index) and np.allclose(got.reindex(group_cap.index), group_cap, atol=1e-6), f"cap_active 최댓값 {got.to_dict()} ≠ 구성 합 {group_cap.to_dict()}"
    return f"열 {len(group_feats(site_feats))}개, 행 {len(g):,}개, cap_active 최댓값 = 구성 설비용량 합 {group_cap.round(1).to_dict()}"


def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if RULE_KEY not in fh.read():
            sys.exit("[사전 확인 실패] CLAUDE.md에 [P2] 규칙이 없음")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    base = fx_make_cfg({f: -420 for f in FX_FEATS})
    g2 = {**base, "extra": list(base["extra"]) + GFS_FEATS + G2_FEATS, "extra_src": {**base["extra_src"], **{k: GFS_SRC_MIN for k in GFS_FEATS + G2_FEATS}},
          "extra_kind": {**base["extra_kind"], **GFS_KINDS, **G2_KINDS}}
    f, si = P.feats_for(g2), group_inputs(g2)
    if len(f) != N_G2 or len(si) != N_INPUT or len(group_feats(si)) != N_GROUP or BLEND_WEIGHT != 0.5 or G_PARAMS != dict(num_leaves=31, min_data_in_leaf=50, learning_rate=0.05) or G_ROUNDS != 500:
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: G2 {len(f)}개, 입력 {len(si)}개, 묶음 {len(group_feats(si))}개, 비율 {BLEND_WEIGHT}, {G_PARAMS}, {G_ROUNDS}")
    done(f"규칙·권역 표 확인: G2 {len(f)}개 → 입력 {len(si)}개 → 묶음 피처 {len(group_feats(si))}개, 비율 {BLEND_WEIGHT}, 묶음 모델 설정 고정값과 같음")


def check_store() -> None:
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(BASE_TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(BASE_TAG, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 G2 예측 없음: {miss}")
    W, names = {}, {}
    for s in RUN_SETS:
        for f in JUDGE:
            W[(s, f)] = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)[2]["W"]
            names[(s, f)] = f"cv3g2:G2:{s}:{f}"
    check_log(W, names, log, "기준 G2+DG")
    done("기준 G2+DG W = 로그 cv3g2 4개 (1원 이내)")


def check_e4_group(F, smp, mirror) -> None:
    """E4 묶음 모델 재현: 같은 함수로 E4 S1 fold1을 다시 학습해 저장본과 비교한다."""
    name, start, end = FOLDS[0]
    t0 = time.time()
    p = f"{P.PROC}/cv3_grouppred_S1_{name}.parquet"
    if not os.path.exists(p):
        sys.exit(f"[사전 확인 실패] 저장된 E4 묶음 예측 없음: {p}")
    saved = pd.read_parquet(p)
    saved["ts"] = saved.ts.dt.as_unit("us")
    gp, _ = group_model(E4, F, start, end, smp, mirror, seeds=SETS["S1"], keep_seeds=True)
    gp["ts"] = gp.ts.dt.as_unit("us")
    cols = ["fc_group"] + [f"fc_{sd}" for sd in SETS["S1"]]
    keys = ["group", "ts"]
    a, b = saved.sort_values(keys).reset_index(drop=True), gp.sort_values(keys).reset_index(drop=True)
    if not a[keys].equals(b[keys]):
        sys.exit("[사전 확인 실패] E4 묶음 모델 재현: 행이 저장본과 다름")
    d = float(np.abs(a[cols].to_numpy(dtype="float64") - b[cols].to_numpy(dtype="float64")).max())
    if d > 1e-6:
        sys.exit(f"[사전 확인 실패] E4 묶음 모델 재현: 저장본과 최대 차이 {d:.3e} kWh")
    done(f"E4 묶음 모델 재현: S1 {name}, 행 {len(a):,}개, 저장본과 최대 차이 {d:.2e} kWh ({fmt(time.time() - t0)})")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임, cfg)를 돌려준다."""
    check_rule()
    if on_ac_power() is not True:
        sys.exit(f"[사전 확인 실패] 전원 상태: {power_str()}")
    done(f"전원: {power_str()}")
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    check_base(par, mirror, cap, smp, smp_df, log)
    check_store()

    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)                     # LGB_PARAMS 기본 시드 42
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    d = W - ref
    if abs(d) >= 0.5 or round(ref / M_, 6) != REPRO_REF_M:
        sys.exit(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {d:+,.3f}원)")
    done(f"E4 시드 42 fold1 재현: {W / M_:.6f}M, 로그와 차이 {d:+.3f}원 ({fmt(time.time() - tf)})")
    del va, gen_raw
    check_e4_group(F, smp, mirror)

    import train_final as TF                         # train_final이 check_availability를 불러오므로 함수 안에서
    from check_availability import availability
    import leakcheck as LC
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)                     # G1 열. 안에서 결측 위치가 설계와 같은지 확인
    cfg = add_g2_to_cfg(cfg, F, PR)                  # 권역 열. 안에서 결측 위치가 gfs_kt와 같은지 확인
    if len(P.feats_for(cfg)) != N_G2 or len(group_inputs(cfg)) != N_INPUT:
        sys.exit("[사전 확인 실패] G2 피처 수가 다름")
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="P2 사전 확인")
    P.check_no_leak(group_inputs(cfg), {**cfg, "mode": "both"}, F, PR, where="P2 묶음 입력")
    done(f"누출 검사 통과: G2 {len(P.feats_for(cfg))}개, 묶음 입력 {len(group_inputs(cfg))}개, 외부 열 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")

    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (G2 설정)")
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음. 처리 방법은 사용자에게 묻는다")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음 (벌금 W 계산 전 보고, 처리 방법은 사용자에게 묻는다):", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과: 실패 없음, 경고 없음")
    t2 = time.time()
    si = group_inputs(cfg)
    group_cap = sites.assign(group=sites.site_id.map(mirror)).groupby("group").capacity_kw.sum()
    try:
        ev = eval_group_frame(PR, mirror, si)
        msg = check_eval_frame(ev, si, group_cap)
        tr_cols = group_frame(P.both_frame(F[17].iloc[:2000], F[10].iloc[:2000]), mirror, si).columns
        assert list(ev.columns) == list(tr_cols), "평가와 학습의 묶음 열 순서가 다름"
    except AssertionError as e:
        sys.exit(f"[사전 확인 실패] 평가 구간 묶음 프레임 점검: {e}")
    done(f"평가 구간 묶음 프레임 점검 통과: {msg} ({fmt(time.time() - t2)})")
    del PR, ev
    gc.collect()
    return F, cfg


def train(cfg, F, smp, mirror) -> None:
    folds = [x for x in FOLDS if x[0] in JUDGE]
    todo = [(s, f[0]) for s in RUN_SETS for f in folds if not os.path.exists(grp_path(s, f[0]))]
    print(f"남은 학습: {len(todo)}개 {todo} | {power_str()}", flush=True)
    stop = start_watchdog(check=power_ok, note=False)
    t0 = time.time()
    for s in RUN_SETS:
        for name, start, end in folds:
            p = grp_path(s, name)
            if os.path.exists(p):
                print(f"  {s} {name}: 저장본 사용", flush=True)
                continue
            if on_ac_power() is not True:
                sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
            tf, p0 = time.time(), power_str()
            gp, n = group_model(cfg, F, start, end, smp, mirror, seeds=SETS[s], keep_seeds=True)
            gp.to_parquet(p, index=False)
            sec, p1 = time.time() - tf, power_str()
            append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": name, "train_rows": n,
                               "seconds": round(sec, 1), "duration": fmt(sec), "power_start": p0, "power_end": p1})
            done(f"{s} {name} 묶음 모델 학습·저장 {fmt(sec)}, 학습 {n:,}행, 전원 {p0}→{p1} (누적 {fmt(time.time() - t0)})")
    if not os.path.exists(GAIN):
        gain_share(cfg, F, smp, mirror)
    stop.set()


def gain_share(cfg, F, smp, mirror) -> None:
    """참고 출력 (판정에 안 씀): fold3, S1 첫 시드 묶음 모델의 gain 비중. 저장된 그 시드 예측과 같은 모델인지 함께 본다."""
    t0 = time.time()
    set_, fold, seed = "S1", "fold3", SETS["S1"][0]
    _, start, end = next(x for x in FOLDS if x[0] == fold)
    si = group_inputs(cfg)
    ts = F[17].ts
    tr, va = ((ts < start) & ~F[17].exclude).to_numpy(), ((ts >= start) & (ts <= end)).to_numpy()
    gtr = group_frame(P.both_frame(F[17][tr], F[10][tr]), mirror, si)
    gva = group_frame(P.both_frame(F[17][va], F[10][va]), mirror, si)
    feats = group_feats(si)
    from scoring import k_of as _k
    y = (gtr.act / gtr.cap_active).clip(0, 1.2)
    w = pd.DatetimeIndex(gtr.ts).map(smp).to_numpy() * _k(gtr.ts) * gtr.cap_active.to_numpy()
    m = P.fit(gtr[feats].astype("float32"), y, w, params={**G_PARAMS, "seed": seed}, n_rounds=G_ROUNDS)
    pred = gva[["group", "ts"]].assign(kwh=np.clip(m.predict(gva[feats].astype("float32")), 0, None) * gva.cap_active.to_numpy())
    pred["ts"] = pred.ts.dt.as_unit("us")
    saved = load_group(set_, fold)[["group", "ts", f"fc_{seed}"]]
    j = saved.merge(pred, on=["group", "ts"], how="left")
    diff = float(np.abs(j[f"fc_{seed}"].to_numpy(dtype="float64") - j.kwh.to_numpy(dtype="float64")).max())
    g = m.feature_importance(importance_type="gain").astype("float64")
    t = pd.DataFrame({"feature": feats, "gain": g, "share": g / g.sum() * 100})
    t["rank"] = t.gain.rank(ascending=False, method="min").astype(int)
    t["same_as_saved_max_diff_kwh"] = diff
    t.to_csv(GAIN, index=False, encoding="utf-8-sig")
    done(f"gain 비중 계산 {fmt(time.time() - t0)}, 저장 예측과 최대 차이 {diff:.2e} kWh")


def e4_compare(log: pd.DataFrame) -> dict:
    """참고: E4 때 cv3blend ΔW (S1·S2 평균, 백만 원). 로그에서 계산한다."""
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    out = {}
    for f in ("fold1", "fold2", "fold3"):
        d = [W[f"cv3blend:블렌드:{s}:{f}"] - W[f"cv3seed:E4:{s}:{f}"] for s in RUN_SETS]
        out[f] = float(np.mean(d)) / M_
    return out


def report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 220)
    W, D, RES, BD, GROUP_ONLY, CORR = {}, {}, {}, {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            gb, fb, rb, db = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc = bundle_w_p2(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)
            if not (gb[["group", "ts"]].equals(gc_[["group", "ts"]]) and np.array_equal(gb.actual, gc_.actual)):
                sys.exit("[중단] 후보·기준 묶음 행이 다름")
            W[("base", s, f)], W[("cand", s, f)] = rb["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = db, dc
            RES[(s, f)] = rc
            wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
            a = gb.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a) - np.abs(fb - a))
            h = gb.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rb["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            s_, tb, _ = par[f]
            M = attach_group(gb, load_group(s, f))
            fm = dg_apply(np.where(np.isnan(M), gb.forecast.to_numpy(dtype="float64"), M), s_, years(gb.ts), tb)
            GROUP_ONLY[(s, f)] = settle(gb[["group", "ts", "actual"]].assign(forecast=fm), smp_df)["W"]
            mid = np.isin(h, list(range(11, 16)))
            CORR[(s, f)] = float(np.corrcoef((fb - a)[mid], (fm - a)[mid])[0, 1])
            rows.append({"세트": s, "fold": f, "기준 G2+DG W (원)": f"{rb['W']:,.0f}", "P2+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 G2+DG")
    print("\n기준 G2+DG W = 로그 cv3g2 (1원 이내)")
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
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P2-LB]를 따름). 차이 없음(유지)이나 기각이면 제출하지 않음")

    # 참고 출력 (판정에 안 씀)
    ref = {}
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    print(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    print(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M_:+.3f}"
        brows.append(row)
    print("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    if os.path.exists(TIMES):
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("\n=== (참고) 학습 시간 ===\n" + t.to_string(index=False))
        print(f"학습 합 {fmt(t.seconds.sum())}")
    print("\n=== (참고) 묶음 모델 단독 + DG ===")
    gd = {f: float(np.mean([GROUP_ONLY[(s, f)] - W[("base", s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    print("G2+DG 대비 ΔW (두 세트 평균, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in gd.items()) + f" | 평균 {np.mean(list(gd.values())):+.3f}")
    corr_v = float(np.mean(list(CORR.values())))
    print("ts 11~15 S 오차와 M 오차의 상관: " + ", ".join(f"{s} {f} {CORR[(s, f)]:.3f}" for f in JUDGE for s in RUN_SETS) + f" | 평균 {corr_v:.3f}")
    e4 = e4_compare(log)
    print("\n=== (참고) E4 때 cv3blend와 비교 (백만 원) ===")
    print(f"E4 때 ΔW: fold1 {e4['fold1']:+.3f}, fold2 {e4['fold2']:+.3f}, fold3 {e4['fold3']:+.3f} | 이번 ΔW: fold2 {dmean['fold2'] / M_:+.3f}, fold3 {dmean['fold3'] / M_:+.3f}")
    gain_txt = ""
    if os.path.exists(GAIN):
        g = pd.read_csv(GAIN, encoding="utf-8-sig").sort_values("rank")
        gain_txt = "묶음 모델 gain 상위: " + ", ".join(f"{a.feature} {a.share:.2f}%" for a in g.head(10).itertuples())
        print(f"\n=== (참고) gain 비중 (fold3, S1 첫 시드, 피처 {len(g)}개, 저장 예측과 최대 차이 {g.same_as_saved_max_diff_kwh.iloc[0]:.2e} kWh) ===\n{gain_txt}")

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    names = [f"cv3p2:P2:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p2 또는 memo:묶음 결합 P2 판정 행이 이미 있음 → 추가 안 함")
    text0 = "[P2] 0.5 × G2 발전소 합산 + 0.5 × G2 피처 묶음 모델(161개), 결합 뒤 DG"
    log_experiment([(f"cv3p2:P2:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p2.py: 기준 G2+DG(cv3g2), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 S1 {ref['S1'] / M_:+.3f}M, S2 {ref['S2'] / M_:+.3f}M, 두 세트 평균 {ref_mean / M_:+.3f}M, "
            f"묶음 모델 단독+DG ΔW " + "/".join(f"{gd[f]:+.3f}" for f in JUDGE) + f", S·M 오차 상관 평균 {corr_v:.3f}, "
            f"E4 때 cv3blend ΔW fold2 {e4['fold2']:+.3f}, fold3 {e4['fold3']:+.3f}" + (f", {gain_txt}" if gain_txt else "") + ". "
            f"E4 때 cv3blend 결과를 본 뒤의 재시험이고 비율 50:50은 고정이다. 실행 전 예상은 차이 없음(유지). 사전 확인 모두 통과, 동적 검사 실패·경고 없음. "
            f"규칙은 CLAUDE.md [P2] 2026-11-05 04:06 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p2 행 {len(names)}개와 {MEMO} 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    if not a.report_only:
        if not a.no_other_training:
            sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        exist = [p for s in RUN_SETS for f in JUDGE if os.path.exists(p := grp_path(s, f))]
        if exist and not a.resume:
            sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
        F, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train(cfg, F, smp, mirror)
        del F
        gc.collect()
    report(par, mirror, cap, smp, smp_df, log, a.log)
    done("보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--report-only", action="store_true", help="저장된 예측으로 보고만")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    ap.add_argument("--log", action="store_true", help="보고 뒤 experiment_log에 기록 (--report-only와 함께)")
    ap.add_argument("--check-only", action="store_true", help="규칙·권역 표·저장본만 확인 (학습 없음)")
    a = ap.parse_args()
    if a.check_only:
        check_rule()
        check_store()
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    status("시작 (" + ("보고만" if a.report_only else ("이어서" if a.resume else "새로")) + ")")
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
