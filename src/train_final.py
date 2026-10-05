"""최종 제출용: 검증 구간까지 포함한 전체 학습 데이터(~2025-06-01 00:00)로 재학습 → 평가 구간 예측.

    python src/preprocess.py
    python src/train_final.py --name <이름> [--cfg data/processed/best_stage1_cfg.json]
                              [--composition <site_id,group csv>] [--local-s <검증 S>]
                              [--seeds 7,42,123,2024,31337]

- 1단계 설정(cfg)은 exp_features.py 가 고른 최선 설정을 기본으로 쓴다.
- --seeds 에 시드를 여러 개 주면 시드별로 학습해 발전소별 예측의 중앙값을 쓴다 (기본 42 하나).
- 구성(composition)을 주지 않으면 sites.csv 의 current_group(A→G1, B→G2)을 쓴다.
- 평가 구간 smp.csv 는 읽지 않는다. 채점 시각은 날짜 범위로 생성한다.
출력: outputs/submissions/<이름>/{composition.csv, forecast.csv},
      data/processed/test_pred_sites_<이름>.parquet (발전소별 예측, 구성 최적화용),
      outputs/submission_log.csv 에 한 줄 기록 (생성 기록. 실제 리더보드 제출 여부와 별개)
"""
from __future__ import annotations
import argparse, csv, datetime, json, os, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from check_submission import expected_ts

TRAIN_END = pd.Timestamp("2025-06-01 00:00", tz="Asia/Seoul")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default=f"{P.PROC}/best_stage1_cfg.json")
    ap.add_argument("--composition", default=None)
    ap.add_argument("--local-s", default="NA", help="해당 설정의 검증 S (로그용)")
    ap.add_argument("--seeds", default="42", help="쉼표로 구분한 시드. 2개 이상이면 중앙값 앙상블")
    a = ap.parse_args()

    with open(a.cfg, encoding="utf-8") as f:
        spec = json.load(f)
    cfg = spec["cfg"]
    seeds = [int(x) for x in a.seeds.split(",")]
    print(f"설정: {spec.get('name')} {cfg} | 시드 {seeds}", flush=True)

    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    if a.composition:
        comp = pd.read_csv(a.composition)
    else:
        comp = sites[["site_id"]].assign(group=sites.current_group.map({"A": "G1", "B": "G2"}))
    smp = P.load_smp_train()

    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    mask = ~TR[17].exclude.to_numpy()
    print(f"학습 {mask.sum():,}행 ({gen.ts.min()} ~ {gen.ts.max()})", flush=True)

    idx = expected_ts().as_unit("us")
    base = pd.MultiIndex.from_product([sites.site_id, idx], names=["site_id", "ts"]).to_frame(index=False)
    fc_te = P.load_forecasts("test")
    PR = {r: P.site_frame(base, sites, fc_te, r) for r in P.ROUNDS}
    for r in P.ROUNDS:
        miss = PR[r][P.WA_BASE + P.WB_BASE].isna().any(axis=1).sum()
        print(f"  평가 예보 round {r}: 대체 후에도 결측 있는 (발전소, 시각) {miss}개", flush=True)
    preds = []
    for sd in seeds:
        c = {**cfg, "params": {**cfg.get("params", {}), "seed": sd}}
        preds.append(P.train_predict(c, TR, PR, mask, smp))
        print(f"  시드 {sd} 완료", flush=True)
    kwh = np.median(np.vstack(preds), axis=0) if len(preds) > 1 else preds[0]
    per_site = base.assign(kwh=kwh)

    out_dir = os.path.join(P.ROOT, "outputs", "submissions", a.name)
    os.makedirs(out_dir, exist_ok=True)
    per_site.to_parquet(f"{P.PROC}/test_pred_sites_{a.name}.parquet", index=False)
    grp = comp.set_index("site_id").group
    f = (per_site.assign(group=per_site.site_id.map(grp))
                 .groupby(["group", "ts"], as_index=False).kwh.sum()
                 .rename(columns={"kwh": "forecast_kwh"}).sort_values(["group", "ts"]))
    f["ts"] = f.ts.dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(r"(\d{2})(\d{2})$", r"\1:\2", regex=True)
    f.to_csv(f"{out_dir}/forecast.csv", index=False)
    comp[["site_id", "group"]].to_csv(f"{out_dir}/composition.csv", index=False)
    print(f"저장: {out_dir}", flush=True)

    rc = subprocess.call([sys.executable, "-X", "utf8", os.path.join(os.path.dirname(__file__), "check_submission.py"), out_dir])

    log = os.path.join(P.ROOT, "outputs", "submission_log.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["date", "file", "method", "local_S", "check"])
        w.writerow([datetime.date.today().isoformat(), f"outputs/submissions/{a.name}/",
                    f"{spec.get('name')} | cfg={json.dumps(cfg, ensure_ascii=False)} | "
                    f"구성={'current_group' if not a.composition else a.composition} | 전체기간 재학습 | 시드 {seeds} {'중앙값' if len(seeds) > 1 else ''} | 생성만(미제출)",
                    a.local_s, "통과" if rc == 0 else "실패"])
    sys.exit(rc)


if __name__ == "__main__":
    main()
