"""Search spaces and fitness function for the hyperparameter optimization.

Every candidate solution is a vector x in [0, 1]^D. `decode` turns it into real hyperparameters,
`Problem.evaluate` trains the model on the training subset and returns the fitness (to minimize)
= 1 - macro-F1 on the validation set.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.svm import SVC
from xgboost import XGBClassifier

# (name, low, high, kind) with kind in {"log", "lin", "int"}
SPACES = {
    "SVM": [("C", 1e-2, 1e3, "log"),
            ("gamma_mult", 1e-2, 1e2, "log")],
    "XGB": [("n_estimators", 50, 400, "int"),
            ("max_depth", 2, 10, "int"),
            ("learning_rate", 0.01, 0.3, "log"),
            ("subsample", 0.5, 1.0, "lin"),
            ("colsample_bytree", 0.3, 1.0, "lin"),
            ("min_child_weight", 1, 10, "lin")],
}


def dim(model_name):
    return len(SPACES[model_name])


def decode(model_name, x):
    """Vector in [0, 1]^D -> dict of hyperparameters."""
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    params = {}
    for v, (name, lo, hi, kind) in zip(x, SPACES[model_name]):
        if kind == "log":
            params[name] = float(np.exp(np.log(lo) + v * (np.log(hi) - np.log(lo))))
        elif kind == "int":
            params[name] = int(round(lo + v * (hi - lo)))
        else:
            params[name] = float(lo + v * (hi - lo))
    return params


class Problem:
    def __init__(self, model_name, Xtr, ytr, Xva, yva, seed=42):
        self.model_name = model_name
        self.Xtr, self.ytr, self.Xva, self.yva = Xtr, ytr, Xva, yva
        self.seed = seed
        self.dim = dim(model_name)
        # reference value so that gamma_mult = 1 means "the usual 1 / (n_features * variance)"
        self.gamma_ref = 1.0 / (Xtr.shape[1] * Xtr.var())

    def build(self, params, n_jobs=1):
        if self.model_name == "SVM":
            return SVC(kernel="rbf", C=params["C"], gamma=params["gamma_mult"] * self.gamma_ref)
        return XGBClassifier(tree_method="hist", n_jobs=n_jobs, random_state=self.seed,
                             eval_metric="logloss", **params)

    def evaluate(self, x, n_jobs=1):
        """Fitness to minimize: 1 - macro-F1 on the validation set."""
        model = self.build(decode(self.model_name, x), n_jobs=n_jobs)
        model.fit(self.Xtr, self.ytr)
        pred = model.predict(self.Xva)
        return 1.0 - f1_score(self.yva, pred, average="macro")

    def evaluate_many(self, X, n_jobs=4):
        """Evaluate several candidates in parallel (one candidate per worker)."""
        return np.array(Parallel(n_jobs=n_jobs)(delayed(_eval_one)(self, x) for x in X))


def _eval_one(problem, x):
    return problem.evaluate(x, n_jobs=1)
