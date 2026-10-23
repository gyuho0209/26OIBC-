"""두 제출 폴더의 forecast.csv 비교 (요약만 출력, 행 내용은 출력하지 않음). 재현 시험용.

    python tools/compare_forecast.py <기준 폴더> <비교 폴더>

출력: SHA256 일치 여부, (group, ts) 키 일치, forecast_kwh 최대 절대 차이(kWh), 다른 행 수(정확히 같지 않은 행),
      묶음별 예측 합계와 차이(MWh). 종료 코드 0 = 바이트 동일, 3 = 다름, 1 = 키가 달라 비교 불가.
"""
from __future__ import annotations
import hashlib, sys
import numpy as np
import pandas as pd


def main() -> int:
    a, b = sys.argv[1], sys.argv[2]
    pa, pb = f"{a}/forecast.csv", f"{b}/forecast.csv"
    ha, hb = (hashlib.sha256(open(p, "rb").read()).hexdigest().upper() for p in (pa, pb))
    x, y = pd.read_csv(pa), pd.read_csv(pb)
    print(f"기준 {pa} ({len(x)}행) SHA256 {ha[:16]} | 비교 {pb} ({len(y)}행) SHA256 {hb[:16]} → {'같음' if ha == hb else '다름'}")
    if not (x[["group", "ts"]].equals(y[["group", "ts"]])):
        print("[비교 불가] (group, ts) 키가 다름")
        return 1
    d = y.forecast_kwh.to_numpy() - x.forecast_kwh.to_numpy()
    diff = d != 0
    print(f"forecast_kwh 최대 절대 차이 {np.abs(d).max():.6g} kWh, 다른 행 {int(diff.sum())}/{len(d)}행, "
          f"차이 합계 {d.sum() / 1000:+.6f} MWh")
    for g, i in x.groupby("group").groups.items():
        sa, sb = x.forecast_kwh[i].sum() / 1000, y.forecast_kwh[i].sum() / 1000
        print(f"  묶음 {g}: 기준 {sa:,.6f} MWh, 비교 {sb:,.6f} MWh, 차이 {sb - sa:+.6f} MWh, "
              f"다른 행 {int(diff[np.asarray(i)].sum())}행")
    return 0 if ha == hb else 3


if __name__ == "__main__":
    sys.exit(main())
