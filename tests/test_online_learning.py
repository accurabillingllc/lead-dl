import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from online_learning import (
    OnlineLearner,
    connect_database,
    initialize_database,
    record_correction,
    save_features,
    softmax,
)


class OnlineLearningTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db_path = Path(self.directory.name) / "leads.db"
        self.fingerprint = "base-one"
        self.weights = np.zeros((3, 3), dtype=np.float32)
        self.bias = np.zeros(3, dtype=np.float32)
        self.extracted = []
        self.learner = None

    def tearDown(self):
        if self.learner is not None:
            self.learner.stop()
        self.directory.cleanup()

    def extract(self, message):
        self.extracted.append(message)
        vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return vector, self.bias.copy()

    def make_learner(self, fingerprint=None):
        self.learner = OnlineLearner(
            self.db_path, fingerprint or self.fingerprint, ("cold", "warm", "hot"),
            self.weights, self.bias, self.extract
        )
        return self.learner

    def add_message(self, message="example", save=True):
        with closing(connect_database(self.db_path)) as connection:
            with connection:
                cursor = connection.execute(
                    "INSERT INTO messages (message, label) VALUES (?, ?)", (message, "warm")
                )
                message_id = cursor.lastrowid
                if save:
                    save_features(
                        connection, message_id, self.fingerprint,
                        np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    )
        return message_id

    def correct(self, message_id, label):
        with closing(connect_database(self.db_path)) as connection:
            with connection:
                changed = record_correction(connection, message_id, label)
        if changed:
            self.learner.notify()
        return changed

    def wait_for_revision(self, revision):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = self.learner.status()
            if status["active_revision"] == revision and not status["pending"]:
                return status
            time.sleep(0.05)
        self.fail(f"Training did not reach revision {revision}: {self.learner.status()}")

    def test_only_changed_labels_train_and_edits_replace_them(self):
        learner = self.make_learner()
        learner.start()
        message_id = self.add_message()
        self.assertEqual(learner.status()["feedback_revision"], 0)
        self.assertFalse(self.correct(message_id, "warm"))
        self.assertEqual(learner.status()["feedback_revision"], 0)
        self.assertTrue(self.correct(message_id, "hot"))
        status = self.wait_for_revision(1)
        self.assertEqual(status["trained_examples"], 1)
        features = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        logits, revision = learner.score(features, self.bias)
        self.assertEqual(revision, 1)
        self.assertGreater(softmax(logits)[2], softmax(logits)[0])

        self.assertFalse(self.correct(message_id, "hot"))
        self.assertTrue(self.correct(message_id, "cold"))
        status = self.wait_for_revision(2)
        self.assertEqual(status["trained_examples"], 1)
        logits, _ = learner.score(features, self.bias)
        self.assertGreater(softmax(logits)[0], softmax(logits)[2])
        self.assertTrue(self.correct(message_id, "warm"))
        status = self.wait_for_revision(3)
        self.assertEqual(status["trained_examples"], 0)
        logits, _ = learner.score(features, self.bias)
        np.testing.assert_allclose(logits, self.bias)
        self.assertFalse(self.correct(message_id, "warm"))
        self.assertIsNone(self.correct(9999, "hot"))
        self.assertEqual(self.extracted, [])

    def test_head_is_restored_after_restart(self):
        learner = self.make_learner()
        learner.start()
        message_id = self.add_message()
        self.correct(message_id, "hot")
        self.wait_for_revision(1)
        features = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        before, _ = learner.score(features, self.bias)
        learner.stop()
        restored = self.make_learner()
        restored.start()
        after, revision = restored.score(features, self.bias)
        self.assertEqual(revision, 1)
        np.testing.assert_allclose(before, after)

    def test_legacy_feedback_and_new_base_model_are_rebuilt(self):
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute("""
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT,
                    customer_id TEXT, message TEXT, reply_delay_minutes REAL,
                    message_count INTEGER, text_score REAL, behavior_points REAL,
                    final_score REAL, label TEXT, confidence REAL, model_version TEXT,
                    corrected_label TEXT, outcome TEXT
                )
            """)
            connection.execute(
                "INSERT INTO messages (message, label, corrected_label) VALUES (?, ?, ?)",
                ("legacy message", "cold", "hot")
            )
            connection.commit()
        learner = self.make_learner()
        learner.start()
        self.wait_for_revision(1)
        self.assertEqual(self.extracted, ["legacy message"])
        learner.stop()
        self.extracted.clear()
        new_learner = self.make_learner("base-two")
        new_learner.start()
        self.wait_for_revision(1)
        self.assertEqual(self.extracted, ["legacy message"])

    def test_changed_feedback_prevents_stale_publication(self):
        initialize_database(self.db_path, self.fingerprint)
        learner = self.make_learner()
        message_id = self.add_message(save=False)
        self.correct(message_id, "hot")

        def extract_and_change(message):
            self.correct(message_id, "cold")
            return self.extract(message)

        learner.extract_features = extract_and_change
        learner._train_latest()
        self.assertEqual(learner.status()["trained_revision"], 0)
        self.assertEqual(learner.status()["feedback_revision"], 2)
        learner._train_latest()
        self.assertEqual(learner.status()["trained_revision"], 2)

    def test_invalid_labels_are_rejected(self):
        initialize_database(self.db_path, self.fingerprint)
        with closing(connect_database(self.db_path)) as connection:
            with self.assertRaises(ValueError):
                record_correction(connection, 1, "unknown")

    def test_previous_confirmations_are_excluded_on_upgrade(self):
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.executescript("""
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY, message TEXT, label TEXT, corrected_label TEXT,
                    customer_id TEXT
                );
                CREATE TABLE online_training (
                    id INTEGER PRIMARY KEY, feedback_revision INTEGER NOT NULL DEFAULT 0,
                    trained_revision INTEGER NOT NULL DEFAULT 0, model_fingerprint TEXT,
                    weights BLOB, bias BLOB, example_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT, last_error TEXT
                );
                INSERT INTO messages (id, message, label, corrected_label)
                    VALUES (1, 'confirmed', 'cold', 'cold');
                INSERT INTO messages (id, message, label, corrected_label)
                    VALUES (2, 'changed', 'cold', 'hot');
                INSERT INTO online_training (id, feedback_revision, trained_revision,
                    model_fingerprint, weights, bias, example_count)
                VALUES (1, 2, 2, 'base-one', X'01', X'01', 2);
            """)
        learner = self.make_learner()
        learner.start()
        state = self.wait_for_revision(3)
        self.assertEqual(state["trained_examples"], 1)
        self.assertEqual(self.extracted, ["changed"])


if __name__ == "__main__":
    unittest.main()
