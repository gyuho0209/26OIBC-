"""읽기 전용: 설치된 lightgbm이 LGB_PARAMS로 실제 쓰는 값(기본값 포함). 합성 자료만, 프로젝트 데이터 안 읽음."""
import sys, re
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\Users\Administrator\Desktop\OBIC 경진대회\src")
import numpy as np, lightgbm as lgb
import pipeline as P
print("lightgbm", lgb.__version__, "| LGB_PARAMS", P.LGB_PARAMS, "| N_ROUNDS", P.N_ROUNDS)
rng = np.random.default_rng(0)
X = rng.normal(size=(500, 3)); y = rng.normal(size=500)
b = lgb.train({**P.LGB_PARAMS, "objective": "l1"}, lgb.Dataset(X, y), 2)
s = b.model_to_string()
par = s[s.index("parameters:"):s.index("end of parameters")]
want = ["num_leaves", "min_data_in_leaf", "max_depth", "learning_rate", "feature_fraction", "bagging_fraction", "bagging_freq",
        "lambda_l1", "lambda_l2", "min_sum_hessian_in_leaf", "min_gain_to_split", "max_bin", "extra_trees", "boosting"]
for k in want:
    m = re.search(rf"\[{k}: ([^\]]*)\]", par)
    print(f"  {k}: {m.group(1) if m else '(없음)'}")
# 명시 안 했을 때 기본값 (LGB_PARAMS 없이)
b0 = lgb.train({"objective": "l1", "verbose": -1}, lgb.Dataset(X, y), 2)
s0 = b0.model_to_string(); p0 = s0[s0.index("parameters:"):s0.index("end of parameters")]
print("기본값(설정 없이): " + ", ".join(f"{k} {re.search(rf'\[{k}: ([^\]]*)\]', p0).group(1)}" for k in ("num_leaves", "min_data_in_leaf", "max_depth", "lambda_l1", "lambda_l2", "feature_fraction", "bagging_fraction", "learning_rate")))
