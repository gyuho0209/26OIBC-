"""진단 (학습 없음, 읽기 전용): cv3 검증 W에서 빠지는 발전소-시각(실적 행 없음)의 크기.

    python src/preprocess.py              # 선행: data/processed/generation.parquet
    python src/diag_missing_rows.py

cv3 검증(cv3_seedsets.run_fold 64~67행)은 train/generation.parquet에 행이 있는 (발전소, 시각)만 채점한다.
예측도 같은 행(태양고도 > 0)에만 만들므로, 실적 행이 없는 발전소-시각은 묶음 예측 합·실적 합 양쪽에서 빠진다.
장애 표시(exclude·exclude_run) 행은 실적 행이 있어 채점에 포함된다.
fold별로 센다 (fold = cv3.FOLDS 검증 구간):
  운영 중 결측 = 발전소의 첫 행 ~ 마지막 행 사이(학습 구간 전체 기준)인데 행이 없는 시각
  편입 전      = 첫 행 이전 시각 (참고: 평가 구간은 253곳 모두 운영 중이라 가정하면 그때는 없음)
  설비용량 비중 = 빠진 (발전소×시각) 설비용량 합 ÷ (운영 중 발전소×시각) 설비용량 합. 낮(태양고도 > 0)·11~15시 따로.
  장애 표시 행 = 채점에 들어가는 행 중 exclude_run 행 (참고).
결과: outputs/diag_missing_rows.csv. 판정 없음, experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import features as FT
from validate import OUTD
from cv3 import FOLDS

OUT = f"{OUTD}/diag_missing_rows.csv"
MID = list(range(11, 16))


def main() -> None:
    pd.set_option("display.width", 200)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    g = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude", "exclude_run"])
    g["ts"] = g.ts.dt.as_unit("us")
    first, last = g.groupby("site_id").ts.min(), g.groupby("site_id").ts.max()
    rows = []
    for name, start, end in FOLDS:
        hrs = pd.date_range(start, end, freq="h").as_unit("us")
        grid = pd.MultiIndex.from_product([sites.index, hrs], names=["site_id", "ts"]).to_frame(index=False)
        grid["cap"] = grid.site_id.map(sites.capacity_kw)
        elev, _, _ = FT.solar(pd.DatetimeIndex(grid.ts), grid.site_id.map(sites.lat).to_numpy(),
                              grid.site_id.map(sites.lon).to_numpy())
        grid["day"] = elev > 0
        grid["mid"] = grid.ts.dt.hour.isin(MID)
        have = g[(g.ts >= start) & (g.ts <= end)]
        grid = grid.merge(have, on=["site_id", "ts"], how="left", indicator=True)
        grid["row"] = grid._merge == "both"
        f, l = grid.site_id.map(first), grid.site_id.map(last)
        grid["pre"] = grid.ts < f
        grid["op"] = (grid.ts >= f) & (grid.ts <= l)
        grid["miss"] = grid.op & ~grid.row
        for lab, m in (("전체 시각", np.ones(len(grid), bool)), ("낮(고도>0)", grid.day.to_numpy()),
                       ("11~15시", grid.mid.to_numpy())):
            x = grid[m]
            op_cap = (x.cap * x.op).sum()
            rows.append({"fold": name, "구분": lab,
                         "채점 행": int(x.row.sum()),
                         "운영 중 결측 행": int(x.miss.sum()),
                         "운영 중 결측 설비용량 비중%": (x.cap * x.miss).sum() / op_cap * 100,
                         "결측 있는 발전소 수": int(x[x.miss].site_id.nunique()),
                         "편입 전 행": int(x.pre.sum()),
                         "편입 전 설비용량 비중%(253곳 대비)": (x.cap * x.pre).sum() / x.cap.sum() * 100,
                         "장애 표시 행(채점 포함)": int((x.row & x.exclude_run.fillna(False).astype(bool)).sum())})
        mm = grid[grid.miss & grid.mid]
        if len(mm):
            per_h = mm.groupby("ts").cap.sum() / grid[grid.op & grid.mid].groupby("ts").cap.sum()
            rows.append({"fold": name, "구분": "11~15시 시각별 결측 용량 비중",
                         "결측 있는 시각 수": int(per_h.size), "그 시각들 중앙값%": per_h.median() * 100,
                         "그 시각들 최대%": per_h.max() * 100,
                         "결측 10% 이상 시각 수": int((per_h >= 0.10).sum())})
        print(f"  {name} 계산 완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT, index=False, encoding="utf-8-sig")
    main_cols = ["채점 행", "운영 중 결측 행", "운영 중 결측 설비용량 비중%", "결측 있는 발전소 수",
                 "장애 표시 행(채점 포함)", "편입 전 행", "편입 전 설비용량 비중%(253곳 대비)"]
    t = D[D.구분 != "11~15시 시각별 결측 용량 비중"].set_index(["fold", "구분"])[main_cols]
    print("\n=== cv3 검증에서 빠지는 발전소-시각 (실적 행 없음) ===\n" + t.round(3).to_string())
    h = D[D.구분 == "11~15시 시각별 결측 용량 비중"]
    if len(h):
        h = h.set_index("fold")[["결측 있는 시각 수", "그 시각들 중앙값%", "그 시각들 최대%", "결측 10% 이상 시각 수"]]
        print("\n=== 11~15시 중 결측이 있는 시각: 그 시각 운영 설비용량 중 빠진 비중 ===\n" + h.round(2).to_string())
    else:
        print("\n11~15시에 운영 중 결측이 있는 시각 없음 (모든 fold)")
    gr = pd.read_parquet(f"{P.RAW}/train/generation.parquet", columns=["site_id", "ts"])
    a = gr.groupby("site_id").ts.agg(["min", "max", "size"])
    gap = ((a["max"] - a["min"]) / pd.Timedelta(hours=1)).astype(int) + 1 - a["size"]
    print(f"(참고) 원본 학습 구간 전체: 첫 행~마지막 행 사이 빠진 시각이 있는 발전소 {int((gap > 0).sum())}곳, "
          f"빠진 시각 합 {int(gap.clip(lower=0).sum())}개 {gap[gap > 0].to_dict()}")
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
