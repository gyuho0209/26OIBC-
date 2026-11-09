"""experiment_log 행 이름 구조 파악 (이름 패턴·개수만)."""
import sys, re
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
log = pd.read_csv(r"C:\Users\Administrator\Desktop\OBIC 경진대회\outputs\experiment_log.csv")
names = log.experiment.astype(str)
pat = re.compile(r"^(.*):(S1|S2):(fold[123])$")
groups = {}
for n in names:
    m = pat.match(n)
    if m:
        groups.setdefault(m.group(1), set()).add((m.group(2), m.group(3)))
full = {k: v for k, v in groups.items() if {("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")} <= v}
print(f"세트·fold 꼴 접두어 {len(groups)}개, 그중 fold2·3 × S1·S2 4칸 모두 있는 접두어 {len(full)}개:")
for k in sorted(full):
    print("  ", k, sorted(full[k]))
other = sorted({n.split(":")[0] for n in names if not pat.match(n)})
print("\n세트·fold 꼴이 아닌 행 접두어(첫 ':' 앞):", other)
