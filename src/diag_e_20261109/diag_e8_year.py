"""읽기 전용 진단 E8: experiment_log의 fold2·3 × S1·S2 4칸 비교로 해마다(fold) 다른 정도. E7 결과(e7_result.json)를 읽기만 함."""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
log = pd.read_csv(r"C:\Users\Administrator\Desktop\OBIC 경진대회\outputs\experiment_log.csv")
LW = pd.to_numeric(log.groupby("experiment").val_W.last(), errors="coerce")
M = 1e6
E4 = "cv3seed:E4"
# (후보 접두어, 기준 접두어). 기준은 각 스크립트의 check_log·문서 기준. cv3e3은 '후보 E4, 기준 E3'(cv3_e3check.py 문서)
PAIRS = [(p, E4) for p in ["cv3ab:A전용", "cv3ab:B전용", "cv3ab:결합", "cv3acen", "cv3bc:BC2", "cv3blend:묶음단독", "cv3blend:블렌드",
                          "cv3cstgt", "cv3dg:DG", "cv3nbr", "cv3nobr10", "cv3rec", "cv3seed:uncC", "cv3wkend"]]
PAIRS += [(E4, "cv3e3"), ("cv3csdg", "cv3cstgt"), ("cv3dgh", "cv3csdg"), ("cv3fx:F1", "cv3csdg"), ("cv3gfs:G1", "cv3fx:F1"),
          ("cv3g2:G2", "cv3gfs:G1")]
PAIRS += [(p, "cv3g2:G2") for p in ["cv3g3:G3", "cv3g4:G4", "cv3g5:G5", "cv3h:H", "cv3p1:P1", "cv3p2:P2", "cv3p3:P3"]]
PAIRS += [("cv3p6:P6", "cv3p3:P3"), ("cv3p8:P8", "cv3p3:P3"), ("cv3p11:P11", "cv3p8:P8"), ("cv3p13:P13", "cv3p8:P8")]
PAIRS += [(f"cv3p{n}:P{n}", "cv3p13:P13") for n in (14, 15, 16, 17)]
DG_ERA = {c for c, b in PAIRS if b not in (E4, "cv3e3", "cv3cstgt") and c != E4} | {"cv3dg:DG", "cv3csdg"}

rows = []
for c, b in PAIRS:
    dw = {}
    for s in ("S1", "S2"):
        for f in ("fold2", "fold3"):
            wc, wb = LW.get(f"{c}:{s}:{f}", np.nan), LW.get(f"{b}:{s}:{f}", np.nan)
            if not (np.isfinite(wc) and np.isfinite(wb)):
                sys.exit(f"[중단] 로그 행 없음 {c} / {b} {s} {f}")
            dw[(s, f)] = (wc - wb) / M
    f2, f3 = (dw[("S1", "fold2")] + dw[("S2", "fold2")]) / 2, (dw[("S1", "fold3")] + dw[("S2", "fold3")]) / 2
    s1, s2 = (dw[("S1", "fold2")] + dw[("S1", "fold3")]) / 2, (dw[("S2", "fold2")] + dw[("S2", "fold3")]) / 2
    rows.append({"후보": c, "기준": b, "A": (f2 + f3) / 2, "fold2": f2, "fold3": f3, "d": f3 - f2, "s": s1 - s2, "dg": c in DG_ERA})
T = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(f"[읽기 전용 E8] 4칸(fold2·3 × S1·S2) ΔW가 모두 있는 비교 {len(T)}개 (로그 마지막 행 val_W, 후보 − 기준, 백만 원)")
print(T.assign(**{k: T[k].map(lambda v: f"{v:+.3f}") for k in ("A", "fold2", "fold3", "d", "s")}).drop(columns="dg").to_string(index=False))

e7 = json.load(open(os.path.join(HERE, "e7_result.json"), encoding="utf-8"))
noise_var = {k: v["sd_two"]["c"]["fold2"] ** 2 + v["sd_two"]["c"]["fold3"] ** 2 for k, v in e7.items()}
nv = float(np.mean(list(noise_var.values())))
print("\nE7 월 블록으로 본 d의 잡음 분산 = SD(fold2 두 세트 평균)² + SD(fold3 두 세트 평균)² (fold 독립):")
print("  " + ", ".join(f"{k} SD {np.sqrt(v):.3f}" for k, v in noise_var.items()) + f" | 5개 평균 분산의 제곱근 {np.sqrt(nv):.3f}M")
E7MAP = {"P13−P8": "cv3p13:P13", "P15−P13": "cv3p15:P15", "P14−P13": "cv3p14:P14", "P16−P13": "cv3p16:P16", "P17−P13": "cv3p17:P17"}
for lab, sub in (("전체", T), ("DG 이후(F1~P17·DG·csdg·dgh)", T[T.dg]), ("E4 시대(기준 E4·E3·cs)", T[~T.dg]),
                 ("E7의 5개 비교", T[T.후보.isin(E7MAP.values())])):
    sd_d, sd_s = sub.d.std(ddof=1), sub.s.std(ddof=1)
    print(f"\n[{lab}] 비교 {len(sub)}개 | SD(d) {sd_d:.3f}M · 평균 d {sub.d.mean():+.3f} · RMS d {np.sqrt((sub.d**2).mean()):.3f} | SD(s) {sd_s:.3f}M · 평균 s {sub.s.mean():+.3f}")
    print(f"   월 블록 잡음이 설명하는 몫: 분산 {nv / sd_d**2 * 100:.1f}% (SD로는 {np.sqrt(nv) / sd_d * 100:.1f}%), RMS(d) 기준 분산 {nv / (sub.d**2).mean() * 100:.1f}%")

# 리더보드 표: 차이는 CLAUDE.md [X-LB] 결과 기록 그대로
LB = [("F1", "cv3fx:F1", "cv3csdg", "5회차 − 3회차", 3_990_969, 0.56),
      ("G1", "cv3gfs:G1", "cv3fx:F1", "6회차 − 5회차", 6_246_304, 0.87),
      ("G2", "cv3g2:G2", "cv3gfs:G1", "7회차 − 6회차", 2_373_627, 0.43),
      ("P3", "cv3p3:P3", "cv3g2:G2", "8회차 − 7회차", 2_932_646, 1.48),
      ("P8", "cv3p8:P8", "cv3p3:P3", "9회차 − 8회차", 177_041, 0.389),
      ("P13", "cv3p13:P13", "cv3p8:P8", "10회차 − 9회차", 878_937, 1.41),
      ("P15", "cv3p15:P15", "cv3p13:P13", "11회차 − 10회차", -1_877_378, -3.73)]
out = []
for nm, c, b, rnd, ds, claude in LB:
    r = T[(T.후보 == c) & (T.기준 == b)].iloc[0]
    A = r.A
    out.append({"후보": nm, "로컬 기준": b, "로컬 A(M)": f"{A:+.3f}", "fold2/fold3(M)": f"{r.fold2:+.3f}/{r.fold3:+.3f}",
                "리더보드": rnd, "S 차이(원)": f"{ds:+,}", "실전/로컬 = S차이÷(−A)": f"{ds / M / -A:+.3f}", "CLAUDE.md 기록": claude,
                "S차이 − (−A) (M)": f"{ds / M + A:+.3f}"})
print("\n=== 리더보드 제출 후보: 로컬 A vs 리더보드 S 차이 ===")
print(pd.DataFrame(out).to_string(index=False))
for k, nm in (("P13−P8", "P13"), ("P15−P13", "P15")):
    r = [o for o in out if o["후보"] == nm][0]
    gap = float(r["S차이 − (−A) (M)"])
    print(f"  {nm}: 로컬 기대(−A)와 리더보드의 차이 {gap:+.3f}M, E7 SD_A(c) {e7[k]['sdA']['c']:.3f}M")
