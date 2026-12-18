"""Test suite for the SMS Spam Detection project."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import SpamHTTPServer, SpamRequestHandler
from src.data import DEFAULT_DATASET_PATH, load_sms_dataset
from src.features import extract_surface_signals, normalize_sms
from src.predict import SpamClassifier
from src.train import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH


class TestDatasetAndFeatures(unittest.TestCase):
    def test_load_dataset_raw_and_deduplicated(self) -> None:
        raw_df, raw_stats = load_sms_dataset(DEFAULT_DATASET_PATH, deduplicate=False)
        self.assertEqual(raw_stats["raw_rows"], 5574)
        self.assertEqual(raw_stats["final_rows"], 5574)
        self.assertEqual(raw_stats["final_ham"], 4827)
        self.assertEqual(raw_stats["final_spam"], 747)
        self.assertEqual(len(raw_df), 5574)

        dedup_df, dedup_stats = load_sms_dataset(DEFAULT_DATASET_PATH, deduplicate=True)
        self.assertGreater(dedup_stats["duplicates_removed"], 0)
        self.assertEqual(len(dedup_df), dedup_stats["final_rows"])
        self.assertFalse(dedup_df["message"].duplicated().any())

    def test_normalize_sms_replaces_volatile_tokens(self) -> None:
        sample = "URGENT! Win £500 now! Visit https://spam.example or call 08001234567"
        normalized = normalize_sms(sample)
        self.assertIn("__currency__", normalized)
        self.assertIn("__url__", normalized)
        self.assertIn("__phone__", normalized)
        self.assertIn("__num__", normalized)
        self.assertEqual(normalized, normalized.lower())

    def test_extract_surface_signals(self) -> None:
        sample = "FREE CASH!! Call 09061701461 or visit www.example.com for £1000"
        types = {s["type"] for s in extract_surface_signals(sample)}
        self.assertIn("url", types)
        self.assertIn("currency", types)
        self.assertIn("phone", types)
        self.assertIn("exclam", types)


class TestModelAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_MODEL_PATH.exists():
            raise unittest.SkipTest("Trained model not found. Run `python -m src.train` first.")
        cls.classifier = SpamClassifier(DEFAULT_MODEL_PATH, DEFAULT_METRICS_PATH)
        cls.server = SpamHTTPServer(("127.0.0.1", 0), SpamRequestHandler, cls.classifier)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_predictions_on_clear_examples(self) -> None:
        spam_msg = (
            "URGENT! You have won a £1000 cash prize! Call 09061701461 now to claim your reward."
        )
        ham_msg = "Hey, are we still grabbing lunch at 1pm tomorrow? Let me know."

        spam_res = self.classifier.predict(spam_msg)
        ham_res = self.classifier.predict(ham_msg)

        self.assertTrue(spam_res["is_spam"])
        self.assertGreater(spam_res["spam_probability"], 0.7)
        self.assertFalse(ham_res["is_spam"])
        self.assertLess(ham_res["spam_probability"], 0.3)

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.classifier.predict("   ")

    def test_api_health_and_metrics(self) -> None:
        with urlopen(f"http://127.0.0.1:{self.port}/api/health") as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(payload["status"], "ok")

        with urlopen(f"http://127.0.0.1:{self.port}/api/metrics") as resp:
            self.assertEqual(resp.status, 200)
            metrics = json.loads(resp.read().decode("utf-8"))
            self.assertIn("best_model", metrics)
            self.assertGreater(metrics["best_test_metrics"]["f1"], 0.9)

    def test_api_predict_and_batch(self) -> None:
        req = Request(
            f"http://127.0.0.1:{self.port}/api/predict",
            data=json.dumps({"message": "WIN FREE £500 CASH! Call 08001234567 now!"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["is_spam"])

        batch_req = Request(
            f"http://127.0.0.1:{self.port}/api/batch",
            data=json.dumps(
                {
                    "messages": [
                        "See you at home around 6.",
                        "FREE entry to win £1000! Text WIN to 87121.",
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(batch_req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["total"], 2)
            self.assertEqual(data["spam_count"], 1)
            self.assertEqual(data["ham_count"], 1)

    def test_api_rejects_blank_message(self) -> None:
        req = Request(
            f"http://127.0.0.1:{self.port}/api/predict",
            data=json.dumps({"message": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_index_html_served(self) -> None:
        with urlopen(f"http://127.0.0.1:{self.port}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("SMS Spam Detector", html)


if __name__ == "__main__":
    unittest.main()
