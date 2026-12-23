"""Background adaptation of the classification head using corrected labels."""

import logging
import sqlite3
import threading
from contextlib import closing
from datetime import datetime

import numpy as np


LABELS = ("cold", "warm", "hot")
LOGGER = logging.getLogger(__name__)
BATCH_SIZE = 32
EPOCHS = 4
LEARNING_RATE = 0.01
BASE_REGULARIZATION = 0.1
CORRECTION_POLICY = 2
CHANGED_LABEL = """
    lower(trim(m.corrected_label)) IN ('cold', 'warm', 'hot')
    AND lower(trim(m.corrected_label)) != coalesce(lower(trim(m.label)), '')
"""


def connect_database(path):
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(path, fingerprint):
    with closing(connect_database(path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT, customer_id TEXT, message TEXT,
                reply_delay_minutes REAL, message_count INTEGER,
                text_score REAL, behavior_points REAL, final_score REAL,
                label TEXT, confidence REAL, model_version TEXT,
                corrected_label TEXT, outcome TEXT
            );
            CREATE TABLE IF NOT EXISTS message_features (
                message_id INTEGER NOT NULL,
                model_fingerprint TEXT NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (message_id, model_fingerprint)
            );
            CREATE TABLE IF NOT EXISTS online_training (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                correction_policy INTEGER NOT NULL DEFAULT 2,
                feedback_revision INTEGER NOT NULL DEFAULT 0,
                trained_revision INTEGER NOT NULL DEFAULT 0,
                model_fingerprint TEXT,
                weights BLOB,
                bias BLOB,
                example_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT,
                last_error TEXT
            );
        """)
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(messages)")
        }
        for name in (
            "conversation_id", "external_message_id", "reply_to_message_id",
            "occurred_at", "context_json", "response_json"
        ):
            if name not in columns:
                connection.execute(f"ALTER TABLE messages ADD COLUMN {name} TEXT")
        connection.executescript("""
            CREATE INDEX IF NOT EXISTS messages_conversation
                ON messages (customer_id, conversation_id, id);
            CREATE UNIQUE INDEX IF NOT EXISTS messages_external_id
                ON messages (customer_id, conversation_id, external_message_id)
                WHERE external_message_id IS NOT NULL;
        """)
        training_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(online_training)")
        }
        if "correction_policy" not in training_columns:
            connection.execute("""
                ALTER TABLE online_training
                ADD COLUMN correction_policy INTEGER NOT NULL DEFAULT 1
            """)
        with connection:
            connection.execute(f"""
                INSERT OR IGNORE INTO online_training
                    (id, correction_policy, feedback_revision, model_fingerprint)
                SELECT 1, ?, CASE WHEN EXISTS (
                    SELECT 1 FROM messages AS m WHERE {CHANGED_LABEL}
                ) THEN 1 ELSE 0 END, ?
            """, (CORRECTION_POLICY, fingerprint))
            policy = connection.execute(
                "SELECT correction_policy FROM online_training WHERE id = 1"
            ).fetchone()["correction_policy"]
            if policy < CORRECTION_POLICY:
                # Earlier versions also trained on confirmations of the original label.
                # Preserve those records and rebuild only if they affected the head.
                confirmations = connection.execute("""
                    SELECT 1 FROM messages
                    WHERE lower(trim(corrected_label)) IN ('cold', 'warm', 'hot')
                      AND lower(trim(corrected_label)) = lower(trim(label))
                    LIMIT 1
                """).fetchone()
                if confirmations:
                    corrections = connection.execute(f"""
                        SELECT 1 FROM messages AS m WHERE {CHANGED_LABEL} LIMIT 1
                    """).fetchone()
                    connection.execute("""
                        UPDATE online_training
                        SET feedback_revision = CASE WHEN ? THEN feedback_revision + 1 ELSE 0 END,
                            trained_revision = 0, weights = NULL, bias = NULL,
                            example_count = 0, updated_at = NULL, last_error = NULL
                        WHERE id = 1
                    """, (bool(corrections),))
                connection.execute(
                    "UPDATE online_training SET correction_policy = ? WHERE id = 1",
                    (CORRECTION_POLICY,)
                )
            row = connection.execute(
                "SELECT model_fingerprint FROM online_training WHERE id = 1"
            ).fetchone()
            if row["model_fingerprint"] != fingerprint:
                corrections = connection.execute(f"""
                    SELECT 1 FROM messages AS m WHERE {CHANGED_LABEL} LIMIT 1
                """).fetchone()
                connection.execute("""
                    UPDATE online_training
                    SET model_fingerprint = ?,
                        trained_revision = CASE WHEN ? THEN 0 ELSE feedback_revision END,
                        weights = NULL, bias = NULL, example_count = 0,
                        updated_at = NULL, last_error = NULL
                    WHERE id = 1
                """, (fingerprint, bool(corrections)))


def save_features(connection, message_id, fingerprint, features):
    vector = np.asarray(features, dtype="<f4").reshape(-1)
    connection.execute("""
        INSERT OR IGNORE INTO message_features
            (message_id, model_fingerprint, vector)
        VALUES (?, ?, ?)
    """, (message_id, fingerprint, vector.tobytes()))


def record_correction(connection, message_id, label):
    """Return None for a missing ID, False for unchanged feedback, or True."""
    if label not in LABELS:
        raise ValueError("Label must be cold, warm, or hot")
    if not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    row = connection.execute(
        "SELECT label, corrected_label FROM messages WHERE id = ?", (message_id,)
    ).fetchone()
    if row is None:
        return None
    original = (row["label"] or "").strip().lower()
    previous = (row["corrected_label"] or "").strip().lower()
    previous = previous if previous in LABELS and previous != original else None
    desired = label if label != original else None
    if previous == desired:
        return False
    connection.execute(
        "UPDATE messages SET corrected_label = ? WHERE id = ?", (desired, message_id)
    )
    connection.execute("""
        UPDATE online_training
        SET feedback_revision = feedback_revision + 1, last_error = NULL
        WHERE id = 1
    """)
    return True


def softmax(logits):
    values = np.asarray(logits, dtype=np.float32)
    shifted = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class OnlineLearner:
    def __init__(self, db_path, fingerprint, labels, base_weights, base_bias, extract_features,
                 extract_training_features=None, method="frozen_transformer_classification_head"):
        if set(labels) != set(LABELS):
            raise ValueError("The base model must have cold, warm, and hot labels")
        self.db_path = db_path
        self.fingerprint = fingerprint
        self.labels = tuple(labels)
        self.base_weights = np.asarray(base_weights, dtype=np.float32).copy()
        self.base_bias = np.asarray(base_bias, dtype=np.float32).copy()
        self.extract_features = extract_features
        self.extract_training_features = extract_training_features
        self.method = method
        self._lock = threading.Lock()
        self._head = None
        self._active_revision = 0
        self._training = False
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        initialize_database(self.db_path, self.fingerprint)
        self._sync_head()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="lead-online-learning", daemon=True
        )
        self._thread.start()
        self.notify()

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def notify(self):
        self._wake.set()

    @property
    def active_revision(self):
        with self._lock:
            return self._active_revision

    def score(self, features, base_logits):
        with self._lock:
            head = self._head
            revision = self._active_revision
        if head is None:
            return base_logits, revision
        weights, bias = head
        return weights @ features + bias, revision

    def status(self):
        with closing(connect_database(self.db_path)) as connection:
            row = connection.execute(
                "SELECT * FROM online_training WHERE id = 1"
            ).fetchone()
        with self._lock:
            active_revision = self._active_revision
            training = self._training
        return {
            "enabled": True,
            "training": training,
            "pending": row["feedback_revision"] > row["trained_revision"],
            "feedback_revision": row["feedback_revision"],
            "trained_revision": row["trained_revision"],
            "active_revision": active_revision,
            "trained_examples": row["example_count"],
            "updated_at": row["updated_at"],
            "last_error": row["last_error"],
            "method": self.method,
        }

    def _sync_head(self):
        with closing(connect_database(self.db_path)) as connection:
            row = connection.execute(
                "SELECT * FROM online_training WHERE id = 1"
            ).fetchone()
        if row["model_fingerprint"] != self.fingerprint:
            return
        revision = row["trained_revision"]
        with self._lock:
            if revision == self._active_revision:
                return
        head = None
        if row["weights"] is not None and row["bias"] is not None:
            weights = np.frombuffer(row["weights"], dtype="<f4").copy().reshape(
                self.base_weights.shape
            )
            bias = np.frombuffer(row["bias"], dtype="<f4").copy().reshape(
                self.base_bias.shape
            )
            head = (weights, bias)
        with self._lock:
            self._head = head
            self._active_revision = revision

    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=3)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self._sync_head()
                with closing(connect_database(self.db_path)) as connection:
                    row = connection.execute("""
                        SELECT feedback_revision, trained_revision, model_fingerprint
                        FROM online_training WHERE id = 1
                    """).fetchone()
                if (row["model_fingerprint"] != self.fingerprint
                        or row["feedback_revision"] <= row["trained_revision"]):
                    continue
                # Briefly collect bursts of corrections into one rebuild.
                if self._stop.wait(1):
                    break
                with self._lock:
                    self._training = True
                self._train_latest()
                self._sync_head()
            except Exception as exc:
                LOGGER.exception("Online learning failed")
                try:
                    with closing(connect_database(self.db_path)) as connection:
                        with connection:
                            connection.execute("""
                                UPDATE online_training SET last_error = ?
                                WHERE id = 1 AND model_fingerprint = ?
                            """, (str(exc)[:500], self.fingerprint))
                except sqlite3.Error:
                    LOGGER.exception("Could not record the training error")
            finally:
                with self._lock:
                    self._training = False

    def _fill_missing_features(self):
        # Older predictions may predate feature storage.
        while not self._stop.is_set():
            with closing(connect_database(self.db_path)) as connection:
                rows = connection.execute(f"""
                    SELECT m.* FROM messages AS m
                    LEFT JOIN message_features AS f
                      ON f.message_id = m.id AND f.model_fingerprint = ?
                    WHERE {CHANGED_LABEL}
                      AND f.message_id IS NULL
                    ORDER BY m.id LIMIT ?
                """, (self.fingerprint, BATCH_SIZE)).fetchall()
            if not rows:
                return
            for row in rows:
                if self._stop.is_set():
                    return
                if self.extract_training_features is None:
                    features, _ = self.extract_features(row["message"])
                else:
                    features = self.extract_training_features(row)
                with closing(connect_database(self.db_path)) as connection:
                    with connection:
                        save_features(connection, row["id"], self.fingerprint, features)

    def _fit_head(self):
        # Rebuild from the base head so an edited correction replaces old feedback.
        weights = self.base_weights.copy()
        bias = self.base_bias.copy()
        label_indices = {label: index for index, label in enumerate(self.labels)}
        rng = np.random.default_rng(42)
        example_count = 0
        with closing(connect_database(self.db_path)) as connection:
            for epoch in range(EPOCHS):
                last_id = 0
                while not self._stop.is_set():
                    rows = connection.execute(f"""
                        SELECT m.id, lower(trim(m.corrected_label)) AS label, f.vector
                        FROM messages AS m
                        JOIN message_features AS f
                          ON f.message_id = m.id AND f.model_fingerprint = ?
                        WHERE m.id > ? AND {CHANGED_LABEL}
                        ORDER BY m.id LIMIT ?
                    """, (self.fingerprint, last_id, BATCH_SIZE)).fetchall()
                    if not rows:
                        break
                    last_id = rows[-1]["id"]
                    features = np.stack([
                        np.frombuffer(row["vector"], dtype="<f4") for row in rows
                    ])
                    if features.shape[1] != weights.shape[1]:
                        raise ValueError("Stored feature size does not match the base model")
                    targets = np.array([label_indices[row["label"]] for row in rows])
                    order = rng.permutation(len(rows))
                    features, targets = features[order], targets[order]
                    if epoch == 0:
                        example_count += len(rows)
                    probabilities = softmax(features @ weights.T + bias)
                    probabilities[np.arange(len(rows)), targets] -= 1
                    probabilities /= len(rows)
                    grad_weights = probabilities.T @ features
                    grad_weights += BASE_REGULARIZATION * (weights - self.base_weights)
                    grad_bias = probabilities.sum(axis=0)
                    weights -= LEARNING_RATE * grad_weights
                    bias -= LEARNING_RATE * grad_bias
        if self._stop.is_set():
            return None
        # Limit the influence of a very small feedback set.
        strength = min(1.0, example_count / 20.0)
        weights = self.base_weights + strength * (weights - self.base_weights)
        bias = self.base_bias + strength * (bias - self.base_bias)
        return weights, bias, example_count

    def _train_latest(self):
        with closing(connect_database(self.db_path)) as connection:
            row = connection.execute(
                "SELECT feedback_revision FROM online_training WHERE id = 1"
            ).fetchone()
            revision = row["feedback_revision"]
        self._fill_missing_features()
        if self._stop.is_set():
            return
        result = self._fit_head()
        if result is None:
            return
        weights, bias, count = result
        with closing(connect_database(self.db_path)) as connection:
            with connection:
                connection.execute("""
                    UPDATE online_training
                    SET trained_revision = ?, weights = ?, bias = ?,
                        example_count = ?, updated_at = ?, last_error = NULL
                    WHERE id = 1 AND feedback_revision = ?
                      AND trained_revision < ? AND model_fingerprint = ?
                """, (
                    revision, weights.astype("<f4").tobytes() if count else None,
                    bias.astype("<f4").tobytes() if count else None,
                    count, datetime.now().isoformat(), revision, revision, self.fingerprint
                ))
