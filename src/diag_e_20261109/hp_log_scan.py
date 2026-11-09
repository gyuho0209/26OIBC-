"""읽기 전용: experiment_log에서 LightGBM 설정 관련 행 이름·설명 찾기 (집계·이름만)."""
import sys, re
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
log = pd.read_csv(r"C:\Users\Administrator\Desktop\OBIC 경진대회\outputs\experiment_log.csv")
print("열:", list(log.columns), "행", len(log))
pat = re.compile(r"tune|leaves|lr0|min100|min400|min_data|num_leaves|학습률|learning_rate|feature_fraction|bagging|lambda|depth|하이퍼|라운드|round", re.I)
ec, dc = log.columns[1], log.columns[2]
hit = log[log[ec].astype(str).str.contains(pat) | log[dc].astype(str).str.contains(pat)]
pre = hit[ec].astype(str).str.replace(r":(S1|S2)?:?fold[123]$", "", regex=True)
g = hit.assign(pre=pre).groupby("pre").agg(날짜=(log.columns[0], "min"), 행=(ec, "size"))
print(g.to_string())
print("\n--- memo 행 중 키워드 (이름·날짜만) ---")
m = hit[hit[ec].astype(str).str.startswith("memo")]
for _, r in m.iterrows():
    print(r[log.columns[0]], r[ec], "|", str(r[dc])[:400])

# cv3tune 판정표
t = log[log[ec].astype(str).str.startswith("cv3tune:")].copy()
t["exp"] = t[ec].str.split(":").str[1]
t["fold"] = t[ec].str.split(":").str[2]
W = pd.to_numeric(t.groupby(["exp", "fold"]).val_W.last(), errors="coerce").unstack() / 1e6
d = W.sub(W.loc["E4"], axis=1)
out = W.round(3).copy()
out["평균W"] = W.mean(axis=1).round(3)
for f in ["fold1", "fold2", "fold3"]:
    out["Δ" + f] = d[f].round(3)
out["평균ΔW"] = d.mean(axis=1).round(3)
out["감소fold"] = (d < 0).sum(axis=1)
print("\n--- cv3tune (E4 시드 42 기준, 단일 시드, 백만 원) ---")
print(out.to_string())
print("날짜:", sorted(t[log.columns[0]].unique()))
