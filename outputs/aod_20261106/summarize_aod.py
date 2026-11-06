"""[AOD 조사] 받은 AOD 저장본의 집계 요약 (접속 없음, 원본 행 없음): 연도별 분포, 2022-10-19 전후 월별 평균, 큰 값(격자점 > 3) 개수. 결과 outputs/aod_20261106/summarize_aod.txt"""
import datetime as dt, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STORE = os.path.join(ROOT, "data", "external", "gefs_aod", "runs")
rows = []
for fn in sorted(os.listdir(STORE)):
    if not fn.endswith(".npz"):
        continue
    run = dt.datetime.strptime(fn[:8], "%Y%m%d").date()
    with np.load(os.path.join(STORE, fn)) as z:
        v = z["values"]
    bm = v.reshape(3, 2, -1).mean(axis=2)
    gmax = v.reshape(3, 2, -1).max(axis=2)
    rows.append(dict(run=run, tot_mid=(bm[0, 0] + bm[1, 0]) / 2, dust_mid=(bm[0, 1] + bm[1, 1]) / 2, tot24=bm[0, 0], tot30=bm[1, 0], tot36=bm[2, 0],
                     tot_gmax=gmax[:, 0].max(), dust_gmax=gmax[:, 1].max()))
d = pd.DataFrame(rows)
d["run"] = pd.to_datetime(d.run)
d["y"] = d.run.dt.year
out = []
out.append(f"저장 실행 {len(d)}회 ({d.run.min().date()} ~ {d.run.max().date()})")
q = lambda s: f"평균 {s.mean():.3f} 중앙 {s.median():.3f} 95% {s.quantile(.95):.3f} 최대 {s.max():.3f}"
out.append("\n[연도별 한낮 AOD (f024·f030 사각형 평균의 평균)]")
for y, g in d.groupby("y"):
    out.append(f"{y} ({len(g)}회) 총 AOD {q(g.tot_mid)} | 먼지 AOD {q(g.dust_mid)}")
cut = pd.Timestamp("2022-10-19")
before, after = d[(d.run < cut) & (d.run >= cut - pd.Timedelta(days=365))], d[(d.run >= cut) & (d.run < cut + pd.Timedelta(days=365))]
out.append("\n[SCN 22-90(2022-10-19) 전후 1년씩 (계절이 같은 1년이라 계절 효과는 상쇄)]")
for name, g in (("전 1년 2021-10-19~2022-10-18", before), ("후 1년 2022-10-19~2023-10-18", after)):
    out.append(f"{name} ({len(g)}회) 총 AOD {q(g.tot_mid)} | 먼지 AOD {q(g.dust_mid)}")
dm = d.set_index("run").tot_mid
out.append("전후 1년 총 AOD 평균 비 (후/전): %.3f, 먼지 비: %.3f" % (after.tot_mid.mean() / before.tot_mid.mean(), after.dust_mid.mean() / before.dust_mid.mean()))
# 같은 달력 월끼리 (2021-10-19~2021-12-31 vs 2022-10-19~2022-12-31 등) 비교
out.append("\n[월별 평균 총 AOD (같은 달 연도 비교)]")
d["m"] = d.run.dt.month
piv = d.pivot_table(index="m", columns="y", values="tot_mid", aggfunc="mean").round(3)
out.append(piv.to_string())
out.append("\n[격자점 큰 값] 실행별 f024·f030·f036 사각형 안 격자점 최대 총 AOD")
for th in (3, 5, 8):
    g = d[d.tot_gmax > th]
    out.append(f"  > {th}: {len(g)}회 (연도별 " + ", ".join(f"{y} {n}" for y, n in g.groupby('y').size().items()) + ")")
g = d[d.dust_gmax > 1]
out.append(f"  먼지 AOD 격자점 > 1: {len(g)}회")
out.append("사각형 평균 총 AOD(f 3개) 최대 5개: " + ", ".join(f"{r.run.date()} {max(r.tot24, r.tot30, r.tot36):.2f}" for r in d.assign(m3=d[['tot24', 'tot30', 'tot36']].max(axis=1)).nlargest(5, 'm3').itertuples()))
txt = "\n".join(out)
print(txt)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize_aod.txt"), "w", encoding="utf-8") as fh:
    fh.write(txt + "\n")
