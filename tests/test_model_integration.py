import asyncio
import json
import os
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(os.environ.get("RUN_MODEL_TESTS") == "1", "requires the local model")
class ModelIntegrationTests(unittest.TestCase):
    def test_prediction_correction_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.db"
            with patch.dict(os.environ, {"LEADS_DB_PATH": str(db_path)}):
                import app as service

                async def request(method, path, payload=None):
                    body = json.dumps(payload).encode() if payload is not None else b""
                    messages = []
                    received = False

                    async def receive():
                        nonlocal received
                        if received:
                            return {"type": "http.disconnect"}
                        received = True
                        return {"type": "http.request", "body": body, "more_body": False}

                    async def send(message):
                        messages.append(message)

                    scope = {
                        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                        "method": method, "path": path, "raw_path": path.encode(),
                        "query_string": b"", "scheme": "http", "root_path": "",
                        "headers": [(b"content-type", b"application/json")],
                        "client": ("127.0.0.1", 12345), "server": ("test", 80),
                    }
                    await service.app(scope, receive, send)
                    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
                    content = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
                    return status, json.loads(content)

                async def wait_for_revision(revision):
                    deadline = time.monotonic() + 60
                    while time.monotonic() < deadline:
                        state = service.training_status()
                        if state["active_revision"] == revision and not state["pending"]:
                            return state
                        await asyncio.sleep(0.1)
                    self.fail(f"Training did not finish: {service.training_status()}")

                async def exercise():
                    paths = service.app.openapi()["paths"]
                    self.assertIn("/training/status", paths)
                    self.assertIn("/correct", paths)
                    sample = "payment kaise karun? main abhi order confirm karta hun"
                    features, logits = service.extract_features(sample)
                    inputs = service.tokenizer(sample.lower(), return_tensors="pt", truncation=True)
                    with service.torch.inference_mode():
                        expected = service.model(**inputs).logits[0].float().cpu().numpy()
                    np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-5)

                    async with service.lifespan(service.app):
                        status, greeting = await request("POST", "/predict", {
                            "customer_id": "context-test", "conversation_id": "chat-1",
                            "message_id": "m1", "message": "Hi"
                        })
                        self.assertEqual(status, 200)
                        self.assertEqual(greeting["lead_status"], "cold")
                        status, purchase = await request("POST", "/predict", {
                            "customer_id": "context-test", "conversation_id": "chat-1",
                            "message_id": "m2", "message": "I want to buy today"
                        })
                        self.assertEqual(status, 200)
                        self.assertEqual(purchase["lead_status"], "hot")
                        status, acknowledgment = await request("POST", "/predict", {
                            "customer_id": "context-test", "conversation_id": "chat-1",
                            "message_id": "m3", "message": "OK", "reply_to_message_id": "a1",
                            "history": [
                                {"role": "agent", "text": "Shall I confirm your order?", "message_id": "a1"},
                                {"role": "agent", "text": "Would you like more details?", "message_id": "a2"},
                            ]
                        })
                        self.assertEqual(status, 200)
                        self.assertEqual(acknowledgment["lead_status"], "hot")
                        self.assertEqual(acknowledgment["reply_context"], "matched")
                        status, duplicate = await request("POST", "/predict", {
                            "customer_id": "context-test", "conversation_id": "chat-1",
                            "message_id": "m3", "message": "OK"
                        })
                        self.assertEqual(status, 200)
                        self.assertEqual(duplicate["id"], acknowledgment["id"])
                        self.assertTrue(duplicate["duplicate"])
                        status, empty_id = await request("POST", "/predict", {
                            "customer_id": "empty-id", "message_id": "", "message": "Hi"
                        })
                        self.assertEqual(status, 200)
                        status, another_empty = await request("POST", "/predict", {
                            "customer_id": "empty-id", "message_id": "  ", "message": "Hi"
                        })
                        self.assertEqual(status, 200)
                        self.assertNotEqual(empty_id["id"], another_empty["id"])
                        status, browsing = await request("POST", "/predict", {
                            "customer_id": "context-test", "conversation_id": "chat-1",
                            "message_id": "m4", "message": "I'm just passing time"
                        })
                        self.assertEqual(status, 200)
                        self.assertEqual(browsing["lead_status"], "cold")
                        self.assertFalse(browsing["training_queued"])
                        status, prediction = await request("POST", "/predict", {
                            "customer_id": "test", "message": sample
                        })
                        self.assertEqual(status, 200)
                        self.assertFalse(prediction["training_queued"])
                        original = prediction["label"]
                        status, result = await request("POST", "/correct", {
                            "id": prediction["id"], "corrected_label": original
                        })
                        self.assertEqual(status, 200)
                        self.assertFalse(result["training_queued"])
                        self.assertEqual(result["label"], original)
                        status, same = await request("POST", "/predict", {
                            "customer_id": "same", "message": sample, "confirmed_label": original
                        })
                        self.assertEqual(status, 200)
                        self.assertFalse(same["training_queued"])
                        self.assertEqual(service.training_status()["feedback_revision"], 0)
                        first = next(label for label in ("cold", "warm", "hot") if label != original)
                        second = next(label for label in ("cold", "warm", "hot")
                                      if label not in (original, first))
                        status, result = await request("POST", "/correct", {
                            "id": prediction["id"], "corrected_label": first
                        })
                        self.assertEqual(status, 200)
                        self.assertTrue(result["training_queued"])
                        self.assertEqual(result["label"], first)
                        state = await wait_for_revision(1)
                        self.assertEqual(state["trained_examples"], 1)
                        status, result = await request("POST", "/correct", {
                            "id": prediction["id"], "corrected_label": second
                        })
                        self.assertEqual(status, 200)
                        self.assertTrue(result["training_queued"])
                        await wait_for_revision(2)
                        status, later = await request("POST", "/predict", {
                            "customer_id": "other", "message": sample
                        })
                        self.assertEqual(status, 200)
                        self.assertIn("online-r2", later["model_version"])
                        self.assertFalse(later["training_queued"])
                        status, _ = await request("POST", "/correct", {
                            "id": prediction["id"], "corrected_label": "invalid"
                        })
                        self.assertEqual(status, 422)
                        status, _ = await request("POST", "/correct", {
                            "id": 999999, "corrected_label": "cold"
                        })
                        self.assertEqual(status, 404)
                        status, _ = await request("POST", "/outcome", {
                            "id": prediction["id"], "outcome": "bought"
                        })
                        self.assertEqual(status, 200)
                        status, state = await request("GET", "/training/status")
                        self.assertEqual(status, 200)
                        self.assertEqual(state["active_revision"], 2)

                    async with service.lifespan(service.app):
                        self.assertEqual(service.training_status()["active_revision"], 2)
                    with closing(service.connect_database(db_path)) as connection:
                        row = connection.execute(
                            "SELECT corrected_label, outcome FROM messages WHERE id = ?",
                            (prediction["id"],)
                        ).fetchone()
                        self.assertEqual(row["corrected_label"], second)
                        self.assertEqual(row["outcome"], "bought")

                asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
