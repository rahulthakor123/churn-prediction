import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml
from fastapi.testclient import TestClient

from api.main import app
from src.features import clean, load_config
from src.model_io import load_pipeline

ROOT = Path(__file__).resolve().parents[1]


class DuplicateKeySafeLoader(yaml.SafeLoader):
    pass


def _no_duplicate_mapping_constructor(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


DuplicateKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _no_duplicate_mapping_constructor,
)


class ChurnProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(str(ROOT / "config.yaml"))
        cls.client = TestClient(app)
        with open(ROOT / "reports" / "sample_high.json", encoding="utf-8") as f:
            cls.sample_high = json.load(f)
        with open(ROOT / "reports" / "sample_low.json", encoding="utf-8") as f:
            cls.sample_low = json.load(f)

    def test_config_has_no_duplicate_keys(self):
        with open(ROOT / "config.yaml", encoding="utf-8") as f:
            parsed = yaml.load(f, Loader=DuplicateKeySafeLoader)
        self.assertIn("features", parsed)
        self.assertIn("engineered", parsed["features"])

    def test_clean_handles_empty_unknown_list_and_feature_engineering(self):
        cfg = json.loads(json.dumps(self.cfg))
        cfg["cleaning"]["unknown_to_nan"] = []
        cfg["features"]["engineered"] = ["usage_ratios", "call_quality", "lifecycle"]
        df = pd.DataFrame([self.sample_high["features"]])
        cleaned = clean(df, cfg)
        for col in ("MinutesPerDollar", "OverageShare", "RevenuePerMinute",
                    "DroppedRate", "BlockedRate", "EquipToTenure",
                    "EquipOver300", "Tenure_10_13"):
            self.assertIn(col, cleaned.columns)

    def test_model_loads_and_separates_samples(self):
        model = load_pipeline(str(ROOT / "models"))
        df = pd.DataFrame([self.sample_high["features"], self.sample_low["features"]])
        probs = model.predict_proba(clean(df, self.cfg))[:, 1]
        self.assertTrue(0.0 <= probs[0] <= 1.0)
        self.assertTrue(0.0 <= probs[1] <= 1.0)
        self.assertGreater(probs[0], probs[1])

    def test_api_root_and_health(self):
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertEqual(root_resp.json()["health"], "/health")

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json()["status"], "ok")
        self.assertIsInstance(health_resp.json()["threshold"], float)

    def test_api_predict_samples_and_edge_cases(self):
        r_high = self.client.post("/predict", json=self.sample_high)
        self.assertEqual(r_high.status_code, 200)
        high_body = r_high.json()
        self.assertEqual(high_body["risk_tier"], "high")
        self.assertTrue(high_body["contact_recommended"])
        self.assertEqual(len(high_body["top_reasons"]), 5)

        r_low = self.client.post("/predict", json=self.sample_low)
        self.assertEqual(r_low.status_code, 200)
        low_body = r_low.json()
        self.assertEqual(low_body["risk_tier"], "low")
        self.assertFalse(low_body["contact_recommended"])
        self.assertEqual(len(low_body["top_reasons"]), 5)

        r_unknown = self.client.post("/predict", json={"features": {"NonExistentCol": 123}})
        self.assertEqual(r_unknown.status_code, 422)

        r_partial = self.client.post("/predict", json={
            "features": {"MonthlyMinutes": "450", "ServiceArea": None, "HandsetPrice": "Unknown"}
        })
        self.assertEqual(r_partial.status_code, 200)
        self.assertTrue(0.0 <= r_partial.json()["churn_probability"] <= 1.0)

        r_empty = self.client.post("/predict", json={"features": {}})
        self.assertEqual(r_empty.status_code, 200)

    def test_predict_cli_json_and_csv(self):
        proc_json = subprocess.run(
            [sys.executable, "-m", "src.predict", "--input", "reports/sample_high.json"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        out_json = json.loads(proc_json.stdout)
        self.assertEqual(out_json["risk_tier"], "high")
        self.assertEqual(len(out_json["top_reasons"]), 5)

        with tempfile.TemporaryDirectory() as tmp:
            in_csv = Path(tmp) / "input.csv"
            out_csv = Path(tmp) / "output.csv"
            pd.DataFrame([
                {"CustomerID": 101, **self.sample_high["features"]},
                {"CustomerID": 102, **self.sample_low["features"]},
            ]).to_csv(in_csv, index=False)
            subprocess.run(
                [sys.executable, "-m", "src.predict", "--input", str(in_csv), "--output", str(out_csv)],
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
            scored = pd.read_csv(out_csv)
            self.assertEqual(list(scored["CustomerID"]), [101, 102])
            self.assertEqual(list(scored["risk_tier"]), ["high", "low"])

    def test_python_files_compile(self):
        for folder in ("src", "api", "app"):
            for path in (ROOT / folder).glob("*.py"):
                py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()
