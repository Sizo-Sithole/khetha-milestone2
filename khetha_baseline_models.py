import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    plot_tree,
)

from khetha_data_pipeline import (
    KhethaDataPipeline,
    build_master_dataframe,
    load_config,
    _synthetic_frame,
)


def build_preprocessor(X):
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ], remainder="drop")


class KhethaBaselineEngine:
    """Builds and validates baseline models using decision trees and logistic regression."""

    OVERFIT_GAP = 0.15
    UNDERFIT_FLOOR = 0.70

    def __init__(self, X_train, y_train, X_test, y_test, task_type):
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.task_type = task_type
        self.best_model = None
        self.best_ccp_alpha = 0.0
        self.results = {}

        self.preprocessor = build_preprocessor(X_train).fit(X_train)
        self.Xtr = self.preprocessor.transform(X_train)
        self.Xte = self.preprocessor.transform(X_test)
        self.feature_names = list(self.preprocessor.get_feature_names_out())

    @property
    def scoring(self):
        return "accuracy" if self.task_type == "classification" else "r2"

    def build_tree_baseline(self, task_type=None, max_depth=None, ccp_alpha=0.0):
        task_type = task_type or self.task_type

        if task_type == "classification":
            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=20,
                min_samples_leaf=10,
                ccp_alpha=ccp_alpha,
                class_weight="balanced",
                random_state=42,
            )
        else:
            model = DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_split=20,
                min_samples_leaf=10,
                ccp_alpha=ccp_alpha,
                random_state=42,
            )

        model.fit(self.Xtr, self.y_train)
        print(f"[tree] {type(model).__name__} fitted | max_depth={max_depth} "
              f"ccp_alpha={ccp_alpha:.6f} | depth={model.get_depth()} "
              f"leaves={model.get_n_leaves()}")
        return model

    def build_logistic_baseline(self, multi_class=False):
        if self.task_type != "classification":
            model = LinearRegression()
            model.fit(self.Xtr, self.y_train)
            print("[logistic] Regression task -> LinearRegression fitted instead.")
            return model

        n_classes = int(pd.Series(self.y_train).nunique())
        multinomial = multi_class or n_classes > 2

        params = dict(
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = LogisticRegression(
                    multi_class="multinomial" if multinomial else "auto", **params
                )
                model.fit(self.Xtr, self.y_train)
            except TypeError:
                model = LogisticRegression(**params)
                model.fit(self.Xtr, self.y_train)

        print(f"[logistic] LogisticRegression fitted | classes={n_classes} "
              f"multinomial={multinomial} solver=lbfgs max_iter=1000 "
              f"class_weight=balanced")
        return model

    def run_cross_validation(self, model, cv_folds=5, X=None, y=None, label=""):
        X = self.Xtr if X is None else X
        y = self.y_train if y is None else y

        if self.task_type == "classification":
            splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        else:
            splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                model, X, y, cv=splitter, scoring=self.scoring, n_jobs=1
            )

        result = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "scores": scores,
        }

        name = label or type(model).__name__
        print(f"[cv] {name} | {type(splitter).__name__}({cv_folds}) "
              f"{self.scoring} = {result['mean']:.4f} +/- {result['std']:.4f}")
        return result

    def diagnose(self, model, cv_result, label=""):
        name = label or type(model).__name__

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(self.Xtr, self.y_train)
            train_score = float(model.score(self.Xtr, self.y_train))
            test_score = float(model.score(self.Xte, self.y_test))

        val_score = cv_result["mean"]
        gap = train_score - val_score

        overfit = gap > self.OVERFIT_GAP
        underfit = train_score < self.UNDERFIT_FLOOR and val_score < self.UNDERFIT_FLOOR

        print(f"[diagnostic] {name} | train={train_score:.4f} val={val_score:.4f} "
              f"test={test_score:.4f} gap={gap:.4f}")
        if overfit:
            warnings.warn(f"OVERFITTING: {name} train exceeds val by {gap:.2%} (>15%).")
            print(f"[diagnostic] {name} -> OVERFITTING FLAGGED")
        if underfit:
            warnings.warn(f"UNDERFITTING: {name} train and val both below 0.70.")
            print(f"[diagnostic] {name} -> UNDERFITTING FLAGGED")
        if not overfit and not underfit:
            print(f"[diagnostic] {name} -> healthy fit")

        diag = {
            "train_score": train_score,
            "val_score": val_score,
            "test_score": test_score,
            "gap": gap,
            "overfitting": bool(overfit),
            "underfitting": bool(underfit),
        }
        self.results[name] = {**cv_result, **diag}
        return diag

    def control_tree_complexity(self, max_candidates=10):
        if self.task_type == "classification":
            probe = DecisionTreeClassifier(random_state=42, class_weight="balanced")
        else:
            probe = DecisionTreeRegressor(random_state=42)

        path = probe.cost_complexity_pruning_path(self.Xtr, self.y_train)
        alphas = np.unique(path.ccp_alphas)
        alphas = alphas[alphas >= 0]
        if len(alphas) > 1:
            alphas = alphas[:-1]
        if len(alphas) == 0:
            alphas = np.array([0.0])
        if len(alphas) > max_candidates:
            idx = np.linspace(0, len(alphas) - 1, max_candidates).astype(int)
            alphas = alphas[idx]

        depths = [3, 5, 8, None]
        min_splits = [2, 10, 20]

        best = {"score": -np.inf, "ccp_alpha": 0.0, "max_depth": None,
                "min_samples_split": 2, "model": None}
        trace = []

        for alpha in alphas:
            for depth in depths:
                for msplit in min_splits:
                    if self.task_type == "classification":
                        cand = DecisionTreeClassifier(
                            max_depth=depth, min_samples_split=msplit,
                            ccp_alpha=float(alpha), class_weight="balanced",
                            random_state=42,
                        )
                    else:
                        cand = DecisionTreeRegressor(
                            max_depth=depth, min_samples_split=msplit,
                            ccp_alpha=float(alpha), random_state=42,
                        )

                    cv = self.run_cross_validation(cand, cv_folds=5,
                                                   label=f"tree(a={alpha:.5f},d={depth},s={msplit})")
                    cand.fit(self.Xtr, self.y_train)
                    train_score = float(cand.score(self.Xtr, self.y_train))

                    trace.append({
                        "ccp_alpha": float(alpha),
                        "max_depth": depth,
                        "min_samples_split": msplit,
                        "train_score": train_score,
                        "val_mean": cv["mean"],
                        "val_std": cv["std"],
                        "gap": train_score - cv["mean"],
                    })

                    if cv["mean"] > best["score"]:
                        best.update({
                            "score": cv["mean"],
                            "ccp_alpha": float(alpha),
                            "max_depth": depth,
                            "min_samples_split": msplit,
                            "model": cand,
                        })

        self.best_ccp_alpha = best["ccp_alpha"]
        self.best_model = best["model"]
        self.results["complexity_trace"] = pd.DataFrame(trace)

        print(f"[pruning] Evaluated {len(trace)} candidates across "
              f"{len(alphas)} ccp_alpha values")
        print(f"[pruning] Optimal ccp_alpha={best['ccp_alpha']:.6f} "
              f"max_depth={best['max_depth']} "
              f"min_samples_split={best['min_samples_split']} "
              f"val_score={best['score']:.4f}")

        return best["ccp_alpha"], best["model"]

    def visualize_top_splits(self, model, max_depth=3, filename="khetha_tree_top_splits.png"):
        fig, ax = plt.subplots(figsize=(22, 10))

        class_names = None
        if self.task_type == "classification":
            class_names = [str(c) for c in np.unique(self.y_train)]

        plot_tree(
            model,
            max_depth=max_depth,
            feature_names=self.feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            proportion=True,
            fontsize=8,
            ax=ax,
        )
        ax.set_title(f"Khetha Mutual - Top {max_depth} Decision Splits ({self.task_type})",
                     fontsize=14)
        fig.tight_layout()
        fig.savefig(filename, dpi=120, bbox_inches="tight")
        plt.close(fig)

        print(f"[viz] Tree visualisation (top {max_depth} levels) saved -> {filename}")
        return fig

    def compare_linear_vs_tree(self, cost_col=None, cv_folds=5):
        print("\n--- Linear vs Tree on non-linear claim cost subset ---")

        numeric_cols = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
        if cost_col is None:
            candidates = [c for c in numeric_cols
                          if any(k in c.lower() for k in ["cost", "claim", "value", "sever"])]
            cost_col = candidates[0] if candidates else (numeric_cols[0] if numeric_cols else None)

        if cost_col is None:
            print("[compare] No numeric cost proxy available; skipping.")
            return None

        y_cost = self.X_train[cost_col].astype(float)
        X_cost = self.X_train.drop(columns=[cost_col])

        pre = build_preprocessor(X_cost).fit(X_cost)
        Xc = pre.transform(X_cost)

        threshold = y_cost.quantile(0.75)
        mask = (y_cost > threshold).to_numpy()
        if mask.sum() < 50:
            mask = np.ones(len(y_cost), dtype=bool)
            subset_label = "full"
        else:
            subset_label = f"top-quartile (>{threshold:,.0f})"

        Xs, ys = Xc[mask], y_cost.to_numpy()[mask]
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

        linear = LinearRegression()
        tree = DecisionTreeRegressor(
            max_depth=6, min_samples_split=20, min_samples_leaf=10,
            ccp_alpha=self.best_ccp_alpha if self.task_type == "regression" else 0.0,
            random_state=42,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lin_scores = cross_val_score(linear, Xs, ys, cv=splitter, scoring="r2")
            tree_scores = cross_val_score(tree, Xs, ys, cv=splitter, scoring="r2")

        comparison = {
            "target": cost_col,
            "subset": subset_label,
            "n_samples": int(mask.sum()),
            "linear_regression": {"mean": float(lin_scores.mean()),
                                  "std": float(lin_scores.std()),
                                  "scores": lin_scores},
            "decision_tree": {"mean": float(tree_scores.mean()),
                              "std": float(tree_scores.std()),
                              "scores": tree_scores},
        }
        winner = ("DecisionTreeRegressor"
                  if tree_scores.mean() > lin_scores.mean()
                  else "LinearRegression")
        comparison["winner"] = winner

        print(f"[compare] Target='{cost_col}' subset={subset_label} n={mask.sum()}")
        print(f"[compare] LinearRegression   r2 = {lin_scores.mean():.4f} "
              f"+/- {lin_scores.std():.4f}")
        print(f"[compare] DecisionTreeRegressor r2 = {tree_scores.mean():.4f} "
              f"+/- {tree_scores.std():.4f}")
        print(f"[compare] Winner on non-linear subset: {winner}")

        self.results["linear_vs_tree"] = comparison
        return comparison

    def run(self):
        print("\n=== Baseline: default decision tree ===")
        default_tree = self.build_tree_baseline()
        cv_default = self.run_cross_validation(default_tree, label="DefaultTree")
        self.diagnose(default_tree, cv_default, label="DefaultTree")
        self.visualize_top_splits(default_tree, max_depth=3,
                                  filename="khetha_tree_default_top3.png")

        print("\n=== Baseline: logistic / linear regression ===")
        linear_baseline = self.build_logistic_baseline()
        cv_linear = self.run_cross_validation(linear_baseline, label="LinearBaseline")
        self.diagnose(linear_baseline, cv_linear, label="LinearBaseline")

        print("\n=== Complexity control: cost-complexity pruning ===")
        best_alpha, pruned_tree = self.control_tree_complexity(max_candidates=10)
        cv_pruned = self.run_cross_validation(pruned_tree, label="PrunedTree")
        self.diagnose(pruned_tree, cv_pruned, label="PrunedTree")
        self.visualize_top_splits(pruned_tree, max_depth=3,
                                  filename="khetha_tree_pruned_top3.png")

        self.compare_linear_vs_tree()

        print("\n=== Summary ===")
        for name in ["DefaultTree", "LinearBaseline", "PrunedTree"]:
            r = self.results.get(name)
            if r:
                print(f"{name:16s} cv={r['mean']:.4f}+/-{r['std']:.4f} "
                      f"train={r['train_score']:.4f} test={r['test_score']:.4f} "
                      f"overfit={r['overfitting']} underfit={r['underfitting']}")
        print(f"Optimal ccp_alpha: {best_alpha:.6f}")

        return self.results


if __name__ == "__main__":
    cfg = load_config()

    try:
        raw_df = build_master_dataframe()
    except FileNotFoundError as e:
        warnings.warn(f"{e} Falling back to synthetic data for demonstration.")
        raw_df = _synthetic_frame()

    target_col = cfg["target_col"]
    if target_col not in raw_df.columns:
        candidates = [c for c in raw_df.columns
                      if any(k in c.lower() for k in ["fraud", "target", "label", "cost"])]
        target_col = candidates[0] if candidates else raw_df.columns[-1]

    key_features = [f for f in cfg["key_features"] if f in raw_df.columns]
    if not key_features:
        key_features = [c for c in ["province", "geo_risk_score", "claim_amount",
                                    "vehicle_age", "policyholder_age"]
                        if c in raw_df.columns and c != target_col]

    pipeline = KhethaDataPipeline(raw_df=raw_df, leakage_cols=cfg["leakage_cols"])
    X_train, X_test, y_train, y_test = pipeline.run(
        target_col=target_col,
        key_features=key_features,
    )

    engine = KhethaBaselineEngine(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        task_type=pipeline.task_type,
    )
    engine.run()

    print("\nBaseline Engine Complete | Task:", pipeline.task_type)
