import joblib
from xgboost import XGBClassifier


def save_pipeline(pipe, folder="models"):
    """Preprocessor via joblib, booster via XGBoost's own JSON format."""
    joblib.dump(pipe.named_steps["prep"], f"{folder}/prep.joblib")
    pipe.named_steps["clf"].save_model(f"{folder}/xgb_model.json")


class ChurnModel:
    def __init__(self, prep, clf):
        self.prep, self.clf = prep, clf
        self.named_steps = {"prep": prep, "clf": clf}

    def predict_proba(self, X):
        return self.clf.predict_proba(self.prep.transform(X))


def load_pipeline(folder="models"):
    prep = joblib.load(f"{folder}/prep.joblib")
    clf = XGBClassifier()
    clf.load_model(f"{folder}/xgb_model.json")
    return ChurnModel(prep, clf)