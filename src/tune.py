import argparse
import json

import joblib
import mlflow
import numpy as np
import optuna
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor, clean, load_config, load_data, split_xy


def lift_at_10(y, p):
    n = len(y) // 10
    return y[np.argsort(-p)[:n]].mean() / y.mean()


def main(n_trials, device):
    cfg = load_config()
    seed = cfg["train"]["random_state"]
    df = clean(load_data(cfg), cfg)
    X, y = split_xy(df, cfg)

    # Same split as before. The test set stays untouched in this script.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["train"]["test_size"], stratify=y, random_state=seed)

    # Fit preprocessing once per fold (on that fold's training part only) and cache it
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    folds = []
    for tr, va in skf.split(X_train, y_train):
        prep = build_preprocessor(X_train.iloc[tr], cfg)
        Xtr = prep.fit_transform(X_train.iloc[tr], y_train.iloc[tr])
        Xva = prep.transform(X_train.iloc[va])
        folds.append((Xtr, y_train.iloc[tr], Xva, y_train.iloc[va].values))
    print("Preprocessing cached for", len(folds), "folds")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("churn-xgboost")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "gamma": trial.suggest_float("gamma", 0, 5),
        }
        aucs, aps, lifts = [], [], []
        for Xtr, ytr, Xva, yva in folds:
            m = XGBClassifier(**params, tree_method="hist", device=device,
                              n_jobs=-1, random_state=seed)
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xva)[:, 1]
            aucs.append(roc_auc_score(yva, p))
            aps.append(average_precision_score(yva, p))
            lifts.append(lift_at_10(yva, p))

        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metrics({"cv_roc_auc": np.mean(aucs), "cv_roc_auc_std": np.std(aucs),
                                "cv_pr_auc": np.mean(aps), "cv_lift10": np.mean(lifts)})
        print(f"trial {trial.number:3d}  ROC-AUC {np.mean(aucs):.4f}  lift {np.mean(lifts):.2f}", flush=True)
        return np.mean(aucs)

    with mlflow.start_run(run_name="optuna_study"):
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials)

        best = study.best_params
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_cv_roc_auc", study.best_value)

        # Refit on the full training set. CPU on purpose, so the saved model runs anywhere.
        final = Pipeline([
            ("prep", build_preprocessor(X_train, cfg)),
            ("clf", XGBClassifier(**best, tree_method="hist", device="cpu",
                                  n_jobs=-1, random_state=seed)),
        ])
        final.fit(X_train, y_train)

        joblib.dump(final, "models/xgb_tuned.joblib")
        with open("models/best_params.json", "w") as f:
            json.dump(best, f, indent=2)

    print("\nBest CV ROC-AUC:", round(study.best_value, 4), "(untuned XGB was 0.683)")
    print("Best params:", json.dumps(best, indent=2))
    print("Saved: models/xgb_tuned.joblib and models/best_params.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--device", default="cpu", help="cpu or cuda (tuning only)")
    args = ap.parse_args()
    main(args.trials, args.device)