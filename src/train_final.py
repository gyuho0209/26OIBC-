"""최종 제출용: 검증 구간까지 포함한 전체 학습 데이터(~2025-06-01 00:00)로 재학습 → 평가 구간 예측.

    python src/preprocess.py
    python src/train_final.py --name <이름> [--cfg data/processed/best_stage1_cfg.json]
                              [--composition <site_id,group csv>] [--local-s <검증 S>]
                              [--seeds 7,42,123,2024,31337]

- 1단계 설정(cfg)은 exp_features.py 가 고른 최선 설정을 기본으로 쓴다.
- --seeds 에 시드를 여러 개 주면 시드별로 학습해 발전소별 예측의 중앙값을 쓴다 (기본 42 하나).
- 구성(composition)을 주지 않으면 sites.csv 의 current_group(A→G1, B→G2)을 쓴다.
- 평가 구간 smp.csv 의 SMP 값은 읽지 않는다. 채점 시각은 날짜 범위로 생성한다 (제출 검사에서 smp.csv 의 ts 열만 교차 확인).
- 덮어쓰기 방지: outputs/submissions/<이름>/ 또는 data/processed/test_pred_sites_<이름>.parquet 가 이미 있으면
  데이터를 읽기 전에 멈춘다 (종료 코드 2). 다시 만들 때는 새 이름을 쓴다.
- 검사: 학습 전 묶음 구성(validate_groups) → 실패 시 학습하지 않고 종료.
        학습 전 평가 구간 가용성 검사(check_availability.availability, R5) → 실패 시 학습하지 않고 종료.
          보고서 outputs/availability_report.csv. 검사는 데이터를 바꾸지 않는다.
        학습·예측 데이터 누출 검사(train_predict 안의 assert_no_leak·assert_kinds, 예측 데이터는 평가 구간 예보의 원천 시각).
        저장 전 제출 검사(validators.save_submission) → 실패 시 제출용 파일 대신 submission_FAILED.csv만 저장.
- cfg에 "fx": "F1"이 있을 때만 (config/csfx_cfg.json): [FX] F1 피처 67개를 붙이고, 위 누출·가용성 검사가 새 열에도 적용된다.
  이 경로는 학습 중 전원 끊김으로 중단하고, 가용성 경고가 있어도 멈추며, 보고서는 outputs/availability_report_<이름>.csv에 쓴다.
  키가 없으면 기존 경로와 같다 (src/diag_frame_hash.py로 확인).
- cfg에 "gfs": "G1"도 있을 때만 (config/csfxg_cfg.json): [GFS] GFS 피처 6개를 더 붙인다. 생성 시각은 src/gfs_features.py 머리말. 받아 둔 저장본만 읽는다.
- cfg "gfs": "G2"이면 (config/csfxg2_cfg.json): G1 6개 뒤에 [G2] 권역 청천 비율 6개를 더 붙인다. 생성 시각은 같은 머리말.
- cfg "gfs": "G3"이면 (config/csfxg3_cfg.json): G1·G2 12개 뒤에 [G3] 전운량 7개를 더 붙인다. 생성 시각은 같은 머리말. 받아 둔 저장본(data/external/gfs_vars/)만 읽는다.
- cfg "gfs": "G4"이면 (config/csfxg4_cfg.json): G1·G2 12개 뒤에 [G4] GEFS 전운량 퍼짐 1개를 더 붙인다. 생성 시각은 src/gefs_features.py 머리말. 받아 둔 저장본(data/external/gefs_spr/)만 읽는다.
- cfg "gfs": "G5"이면 (config/csfxg5_cfg.json): G1·G2 12개 뒤에 [G5] GEFS 평균 일사 비율 gefs_kt 1개를 더 붙인다. 생성 시각은 src/gefs_features.py 머리말(원천 시각 −478분). 받아 둔 저장본(data/external/gefs_avg/)만 읽는다.
- cfg에 "lowdemand": "H"도 있으면 (config/csfxg2h_cfg.json): G2 뒤에 [H] 저수요일 열 2개를 더 붙인다. 생성 시각은 src/lowdemand_features.py 머리말. "gfs": "G2"와 함께일 때만 받는다.
- 전원 (cfg "fx"가 있는 경로, 2026-11-03 사용자 지시): 배터리로 확인되면 학습 전·학습 중 모두 멈춘다. 전원 상태를 알 수 없으면(Windows 밖 등) 경고만 출력하고 계속한다.
출력: outputs/submissions/<이름>/{composition.csv, forecast.csv} (검사 통과 시만),
      data/processed/test_pred_sites_<이름>.parquet (발전소별 예측, 구성 최적화용),
      outputs/submission_log.csv 에 한 줄 기록 (생성 기록. 실제 리더보드 제출 여부와 별개)
"""
from __future__ import annotations
import argparse, csv, datetime, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validators import expected_ts, validate_groups, save_submission, print_result
from check_submission import check
from check_availability import availability

TRAIN_END = pd.Timestamp("2025-06-01 00:00", tz="Asia/Seoul")


def test_frames(sites: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """제출용 추론 데이터: (발전소 × 채점 시각) 기준표 + 평가 구간 예보 프레임 (원천 시각 "src" 포함 → 누출 검사 대상)."""
    idx = expected_ts().as_unit("us")
    base = pd.MultiIndex.from_product([sites.site_id, idx], names=["site_id", "ts"]).to_frame(index=False)
    return base, P.predict_frames(base, sites, P.load_forecasts("test"))


def fx_cfg(cfg: dict, TR: dict, PR: dict, sites: pd.DataFrame) -> dict:
    """cfg "fx": "F1"일 때만 호출. [FX] 검증과 같은 함수로 새 열을 TR[17]·PR[17]에 붙이고 원천 시각·종류를 등록한 cfg를 돌려준다.
    새 열 생성 시각: 전일 17시 이전 발행 예보만 (src/cv3_fx.py 문서). 원천 시각은 학습·평가 구간 칸에서 계산한 최댓값.
    cfg에 "gfs": "G1"도 있으면 [GFS] 검증과 같은 함수로 GFS 열을 더 붙인다 (원천 시각 −665분, src/gfs_features.py 문서).
    "gfs": "G2"이면 그 뒤에 [G2] 검증과 같은 함수로 권역 열을 더 붙인다 (같은 원천 시각).
    "gfs": "G3"이면 G2 열 뒤에 [G3] 검증과 같은 함수로 전운량 열을 더 붙인다 (같은 원천 시각).
    "gfs": "G4"이면 G2 열 뒤에 [G4] 검증과 같은 함수로 GEFS 퍼짐 열을 더 붙인다 (원천 시각 −481분, src/gefs_features.py 문서).
    "gfs": "G5"이면 G2 열 뒤에 [G5] 검증과 같은 함수로 gefs_kt 열을 더 붙인다 (원천 시각 −478분, src/gefs_features.py 문서).
    "lowdemand": "H"이면 그 뒤에 [H] 검증과 같은 함수로 저수요일 열을 더 붙인다 (src/lowdemand_features.py 문서)."""
    import leakcheck as LC
    from cv3_fx import attach_fx, make_cfg, FX_FEATS
    base = {k: v for k, v in make_cfg({}).items() if k not in ("extra", "extra_src", "extra_kind")}
    gfs, low = cfg.get("gfs"), cfg.get("lowdemand")
    if (gfs not in (None, "G1", "G2", "G3", "G4", "G5") or low not in (None, "H") or (low and gfs != "G2")
            or cfg != {**base, "fx": "F1", **({"gfs": gfs} if gfs else {}), **({"lowdemand": low} if low else {})}):
        sys.exit(f"[중단] F1 cfg가 [FX]·[GFS]·[G2]·[G3]·[G4]·[G5]·[H]와 다름: {cfg}")
    tr, te = attach_fx(TR, "train", sites), attach_fx(PR, "test", sites)
    out = make_cfg({k: LC.mx(tr[k], te[k]) for k in FX_FEATS})
    if gfs:
        from gfs_features import add_to_cfg, add_g2_to_cfg, add_g3_to_cfg
        out = add_to_cfg(out, TR, PR)
        if gfs in ("G2", "G3", "G4", "G5"):
            out = add_g2_to_cfg(out, TR, PR)
        if gfs == "G3":
            out = add_g3_to_cfg(out, TR, PR)
        if gfs == "G4":
            from gefs_features import add_g4_to_cfg
            out = add_g4_to_cfg(out, TR, PR)
        if gfs == "G5":
            from gefs_features import add_g5_to_cfg
            out = add_g5_to_cfg(out, TR, PR)
    if low:
        from lowdemand_features import add_h_to_cfg
        out = add_h_to_cfg(out, TR, PR)
    return out


def power_gate(state: bool | None) -> str:
    """전원 판단 (on_ac_power 값 → 동작). 배터리로 확인되면 멈춤, 알 수 없으면 경고만, 연결이면 진행."""
    return {True: "진행", False: "멈춤", None: "경고"}[state]


def power_watch(state_fn):
    """학습 중 감시(cv3_fx.start_watchdog의 check)용. True가 아니면 프로세스를 끝내므로, 배터리로 확인될 때만 False를 돌려준다."""
    return lambda: power_gate(state_fn()) != "멈춤"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default=f"{P.PROC}/best_stage1_cfg.json")
    ap.add_argument("--composition", default=None)
    ap.add_argument("--local-s", default="NA", help="해당 설정의 검증 S (로그용)")
    ap.add_argument("--seeds", default="42", help="쉼표로 구분한 시드. 2개 이상이면 중앙값 앙상블")
    a = ap.parse_args()

    out_dir = os.path.join(P.ROOT, "outputs", "submissions", a.name)
    pred_path = f"{P.PROC}/test_pred_sites_{a.name}.parquet"
    exist = [p for p in (out_dir, pred_path) if os.path.exists(p)]
    if exist:                                        # 같은 이름이면 학습 전에 멈춤 (덮어쓰지 않음)
        print(f"[중단] 같은 이름의 출력이 이미 있음 → 학습하지 않음 (덮어쓰지 않음, 새 이름으로 다시 실행): {exist}")
        sys.exit(2)

    with open(a.cfg, encoding="utf-8") as f:
        spec = json.load(f)
    cfg = spec["cfg"]
    cfg_log = cfg                                    # 생성 기록에 적는 cfg (F1도 짧은 원래 cfg를 적는다)
    seeds = [int(x) for x in a.seeds.split(",")]
    print(f"설정: {spec.get('name')} {cfg} | 시드 {seeds}", flush=True)

    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    if a.composition:
        comp = pd.read_csv(a.composition)
    else:
        comp = sites[["site_id"]].assign(group=sites.current_group.map({"A": "G1", "B": "G2"}))
    gres = validate_groups(comp[["site_id", "group"]].reset_index(drop=True), sites)
    if not gres.ok:                                  # 잘못된 구성이면 학습 전에 멈춤
        print_result(gres, "묶음 구성 검사 실패 → 학습하지 않음")
        sys.exit(1)
    smp = P.load_smp_train()

    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    mask = ~TR[17].exclude.to_numpy()
    print(f"학습 {mask.sum():,}행 ({gen.ts.min()} ~ {gen.ts.max()})", flush=True)

    base, PR = test_frames(sites)
    for r in P.ROUNDS:
        miss = PR[r][P.WA_BASE + P.WB_BASE].isna().any(axis=1).sum()
        print(f"  평가 예보 round {r}: 대체 후에도 결측 있는 (발전소, 시각) {miss}개", flush=True)
    av_kw = {}
    if cfg.get("fx"):                                 # F1 피처 ([FX]). 키가 없으면 이 블록은 실행되지 않아 기존 경로 그대로
        from cv3_blend_seedsets import on_ac_power, power_str
        from cv3_fx import start_watchdog
        gate = power_gate(on_ac_power())
        if gate == "멈춤":
            sys.exit(f"[중단] 전원 상태: {power_str()} → 학습하지 않음")
        if gate == "경고":
            print("[경고] 전원 상태를 알 수 없음 (Windows 밖 등) → 확인 없이 계속한다", flush=True)
        start_watchdog(check=power_watch(on_ac_power))  # 학습 중 배터리로 확인되면 종료 코드 3으로 중단
        cfg = fx_cfg(cfg, TR, PR, sites)
        print(f"F1 피처 부착: 피처 {len(P.feats_for(cfg))}개, 새 열 원천 시각 최댓값 {max(v for v in cfg['extra_src'].values() if v is not None)}분", flush=True)
        av_kw = {"out": os.path.join(P.ROOT, "outputs", f"availability_report_{a.name}.csv")}
    ares = availability(cfg, TR, PR, mask, **av_kw)   # 평가 구간에 없는 데이터로 만든 피처가 있으면 학습 전에 멈춤
    if not ares.ok:
        print_result(ares, "평가 구간 가용성 검사 실패 → 학습하지 않음")
        sys.exit(1)
    if av_kw and ares.warnings:                       # F1 경로는 경고가 있어도 멈춘다
        print_result(ares, "평가 구간 가용성 경고 있음 → 학습하지 않음")
        sys.exit(1)
    print_result(ares, "평가 구간 가용성 검사 통과")
    preds = []
    for sd in seeds:
        c = {**cfg, "params": {**cfg.get("params", {}), "seed": sd}}
        preds.append(P.train_predict(c, TR, PR, mask, smp))
        print(f"  시드 {sd} 완료", flush=True)
    kwh = np.median(np.vstack(preds), axis=0) if len(preds) > 1 else preds[0]
    per_site = base.assign(kwh=kwh)

    os.makedirs(out_dir, exist_ok=True)
    per_site.to_parquet(pred_path, index=False)
    grp = comp.set_index("site_id").group
    f = (per_site.assign(group=per_site.site_id.map(grp))
                 .groupby(["group", "ts"], as_index=False).kwh.sum()
                 .rename(columns={"kwh": "forecast_kwh"}).sort_values(["group", "ts"]))
    f["ts"] = f.ts.dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(r"(\d{2})(\d{2})$", r"\1:\2", regex=True)
    res = save_submission(out_dir, f, comp, sites)    # 저장 전 검사. 실패하면 submission_FAILED.csv만
    rc = 0 if res.ok and not check(out_dir) else 1     # 저장된 파일 다시 검사 (행 수 등 파일 단위)

    log = os.path.join(P.ROOT, "outputs", "submission_log.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["date", "file", "method", "local_S", "check"])
        w.writerow([datetime.date.today().isoformat(), f"outputs/submissions/{a.name}/",
                    f"{spec.get('name')} | cfg={json.dumps(cfg_log, ensure_ascii=False)} | "
                    f"구성={'current_group' if not a.composition else a.composition} | 전체기간 재학습 | 시드 {seeds} {'중앙값' if len(seeds) > 1 else ''} | 생성만(미제출)",
                    a.local_s, "통과" if rc == 0 else "실패"])
    sys.exit(rc)


if __name__ == "__main__":
    main()
