import hashlib
import json
import os
import threading
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from conversation_intent import (
    CONTEXT_VERSION,
    analyze,
    feature_vector,
    initial_head,
)
from online_learning import (
    OnlineLearner,
    connect_database,
    record_correction,
    save_features,
    softmax,
)


MODEL_VERSION = "dl-v2-context"
MODEL_DIR = Path(os.environ.get("LEAD_MODEL_DIR", "lead_model")).resolve()
DB_PATH = Path(os.environ.get("LEADS_DB_PATH", "leads.db")).resolve()
CONTEXT_TURNS = int(os.environ.get("LEAD_CONTEXT_TURNS", "10"))
CONTEXT_IDLE_MINUTES = float(os.environ.get("LEAD_CONTEXT_IDLE_MINUTES", "1440"))
if CONTEXT_TURNS < 1 or CONTEXT_IDLE_MINUTES <= 0:
    raise ValueError("Conversation context settings must be positive")

HOT_FROM = 70
WARM_FROM = 40
LeadLabel = Literal["cold", "warm", "hot"]


def model_fingerprint(directory):
    files = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and (
            path.suffix in {".safetensors", ".json", ".model"}
            or path.name == "pytorch_model.bin"
        )
    )
    if not files:
        raise ValueError("No model files found")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.eval()
head = model.classifier
labels = tuple(model.config.id2label[i].lower() for i in range(model.config.num_labels))
model_lock = threading.Lock()
base_weights, base_bias = initial_head(labels)
fingerprint = hashlib.sha256(
    (model_fingerprint(MODEL_DIR) + CONTEXT_VERSION).encode("utf-8")
).hexdigest()


def extract_features(message):
    """Return the frozen XLM-RoBERTa projection and its message logits."""
    inputs = tokenizer(message.lower(), return_tensors="pt", truncation=True)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with model_lock, torch.inference_mode():
        hidden = model.base_model(**inputs, return_dict=True).last_hidden_state
        features = torch.tanh(head.dense(hidden[:, 0, :]))
        logits = head.out_proj(features)
        return (
            features[0].float().cpu().numpy().copy(),
            logits[0].float().cpu().numpy().copy(),
        )


def utc_time(value):
    if value is None:
        return None
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def optional_id(value):
    return (value.strip() or None) if value is not None else None


def behavior_points(delay, count):
    points = 0
    if delay is not None:
        if 0 <= delay <= 15:
            points += 10
        elif delay >= 1440:
            points -= 10
    if count >= 6:
        points += 10
    elif count >= 3:
        points += 5
    return points


def history_for(connection, message, conversation_id, at):
    if message.history is not None:
        turns = [
            {
                "role": turn.role,
                "text": turn.text,
                "message_id": optional_id(turn.message_id),
                "timestamp": turn.timestamp,
                "reviewed_label": None,
            }
            for turn in message.history
        ]
    else:
        rows = connection.execute("""
            SELECT message, external_message_id, occurred_at, created_at, label, corrected_label
            FROM messages
            WHERE customer_id = ? AND coalesce(conversation_id, customer_id) = ?
            ORDER BY id DESC LIMIT ?
        """, (message.customer_id, conversation_id, CONTEXT_TURNS)).fetchall()
        turns = [
            {
                "role": "customer", "text": row["message"],
                "message_id": row["external_message_id"],
                "timestamp": row["occurred_at"] or row["created_at"],
                "reviewed_label": (
                    row["corrected_label"] if row["corrected_label"] != row["label"] else None
                ),
            }
            for row in reversed(rows)
        ]

    cutoff = at - timedelta(minutes=CONTEXT_IDLE_MINUTES)
    usable = []
    for turn in turns:
        if message.message_id and turn["message_id"] == message.message_id:
            continue
        timestamp = utc_time(turn["timestamp"])
        if timestamp and timestamp > at:
            continue
        # An explicit reply can refer to an older agent question.
        referenced = (
            message.reply_to_message_id and turn["message_id"] == message.reply_to_message_id
            and turn["role"] == "agent"
        )
        if timestamp and timestamp < cutoff and not referenced:
            continue
        usable.append({
            "role": turn["role"], "text": turn["text"], "message_id": turn["message_id"],
            "timestamp": timestamp.isoformat() if timestamp else None,
            "reviewed_label": turn.get("reviewed_label"),
        })
    if usable and all(turn["timestamp"] for turn in usable):
        usable.sort(key=lambda turn: turn["timestamp"])
    recent = usable[-CONTEXT_TURNS:]
    if message.reply_to_message_id and not any(
        turn["message_id"] == message.reply_to_message_id for turn in recent
    ):
        target = next(
            (turn for turn in reversed(usable)
             if turn["message_id"] == message.reply_to_message_id), None
        )
        if target:
            recent.insert(0, target)
    for turn in recent:
        if turn["role"] != "customer" or not turn["message_id"] or turn["reviewed_label"]:
            continue
        row = connection.execute("""
            SELECT label, corrected_label FROM messages
            WHERE customer_id = ? AND conversation_id = ? AND external_message_id = ?
        """, (message.customer_id, conversation_id, turn["message_id"])).fetchone()
        if row and row["corrected_label"] != row["label"]:
            turn["reviewed_label"] = row["corrected_label"]
    return recent


def behavior_for(connection, message, conversation_id, at, history):
    cutoff = at - timedelta(minutes=CONTEXT_IDLE_MINUTES)
    row = connection.execute("""
        SELECT count(*) AS total FROM messages
        WHERE customer_id = ? AND coalesce(conversation_id, customer_id) = ?
          AND julianday(coalesce(occurred_at, created_at)) BETWEEN julianday(?) AND julianday(?)
    """, (message.customer_id, conversation_id, cutoff.isoformat(), at.isoformat())).fetchone()
    count = message.message_count
    if count is None:
        count = 1 + max(row["total"], sum(t["role"] == "customer" for t in history))
    count = max(1, count)

    delay = message.reply_delay_minutes
    delay_source = "supplied" if delay is not None else "unknown"
    if delay is None:
        target = next(
            (turn for turn in reversed(history)
             if message.reply_to_message_id and turn["message_id"] == message.reply_to_message_id
             and turn["role"] == "agent"), None
        )
        if target is None and history and history[-1]["role"] == "agent":
            target = history[-1]
        if target is None and history:
            target = history[-1]
        timestamp = utc_time(target["timestamp"]) if target else None
        if timestamp and timestamp <= at:
            delay = (at - timestamp).total_seconds() / 60
            delay_source = "agent" if target["role"] == "agent" else "previous_message"
    if delay is not None and delay < 0:
        delay, delay_source = None, "unknown"
    return delay, count, delay_source


def training_features(row):
    """Recreate the same contextual features when rebuilding corrected examples."""
    snapshot = json.loads(row["context_json"]) if row["context_json"] else {}
    _, raw_logits = extract_features(row["message"])
    raw_probs = dict(zip(labels, softmax(raw_logits).tolist()))
    result = analyze(
        row["message"], snapshot.get("history", ()), snapshot.get("reply_to_message_id"), raw_probs
    )
    delay = snapshot.get("delay", row["reply_delay_minutes"])
    count = snapshot.get("count", row["message_count"]) or 1
    return feature_vector(raw_logits, result, delay, count)


learner = OnlineLearner(
    DB_PATH, fingerprint, labels, base_weights, base_bias, extract_features,
    extract_training_features=training_features, method="frozen_transformer_conversation_head"
)


@asynccontextmanager
async def lifespan(application):
    learner.start()
    try:
        yield
    finally:
        learner.stop()


app = FastAPI(lifespan=lifespan)


class ConversationTurn(BaseModel):
    role: Literal["customer", "agent"]
    text: str
    message_id: Optional[str] = None
    timestamp: Optional[datetime] = None


class Msg(BaseModel):
    customer_id: str
    message: str
    reply_delay_minutes: Optional[float] = None
    message_count: Optional[int] = None
    confirmed_label: Optional[LeadLabel] = None
    conversation_id: Optional[str] = None
    message_id: Optional[str] = None
    reply_to_message_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    history: Optional[List[ConversationTurn]] = None


class Correction(BaseModel):
    id: int
    corrected_label: LeadLabel


class Outcome(BaseModel):
    id: int
    outcome: str


def version_for(revision):
    return f"{MODEL_VERSION}+online-r{revision}" if revision else MODEL_VERSION


def stored_response(connection, customer_id, conversation_id, message_id):
    if not message_id:
        return None
    row = connection.execute("""
        SELECT response_json FROM messages
        WHERE customer_id = ? AND conversation_id = ? AND external_message_id = ?
    """, (customer_id, conversation_id, message_id)).fetchone()
    if row and row["response_json"]:
        response = json.loads(row["response_json"])
        response["training_queued"] = False
        response["duplicate"] = True
        return response
    return None


@app.get("/")
def home():
    return {"status": "running", "model_version": version_for(learner.active_revision)}


@app.post("/predict")
def predict(m: Msg):
    m.message_id = optional_id(m.message_id)
    m.reply_to_message_id = optional_id(m.reply_to_message_id)
    conversation_id = optional_id(m.conversation_id) or m.customer_id
    at = utc_time(m.timestamp) or datetime.now(timezone.utc)
    if m.message_id:
        with closing(connect_database(DB_PATH)) as connection:
            duplicate = stored_response(connection, m.customer_id, conversation_id, m.message_id)
        if duplicate:
            return duplicate

    _, raw_logits = extract_features(m.message)
    raw_probs = dict(zip(labels, softmax(raw_logits).tolist()))
    message_label = max(raw_probs, key=raw_probs.get)
    text_score = 100 * (raw_probs["hot"] + 0.5 * raw_probs["warm"])
    queued = False

    with closing(connect_database(DB_PATH)) as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            duplicate = stored_response(connection, m.customer_id, conversation_id, m.message_id)
            if duplicate:
                return duplicate
            history = history_for(connection, m, conversation_id, at)
            delay, count, delay_source = behavior_for(
                connection, m, conversation_id, at, history
            )
            intent = analyze(m.message, history, m.reply_to_message_id, raw_probs)
            features = feature_vector(raw_logits, intent, delay, count)
            logits, revision = learner.score(features, base_weights @ features + base_bias)
            probabilities = dict(zip(labels, softmax(logits).tolist()))
            score = 100 * (probabilities["hot"] + 0.5 * probabilities["warm"])
            label = "hot" if score >= HOT_FROM else "warm" if score >= WARM_FROM else "cold"
            points = behavior_points(delay, count)
            snapshot = {
                "history": history, "reply_to_message_id": m.reply_to_message_id,
                "delay": delay, "count": count, "timestamp": at.isoformat(),
            }
            cursor = connection.execute("""
                INSERT INTO messages (
                    created_at, customer_id, message, reply_delay_minutes,
                    message_count, text_score, behavior_points, final_score,
                    label, confidence, model_version, conversation_id,
                    external_message_id, reply_to_message_id, occurred_at, context_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(), m.customer_id, m.message, delay, count,
                text_score, points, score, label, max(probabilities.values()),
                version_for(revision), conversation_id, m.message_id, m.reply_to_message_id,
                at.isoformat(), json.dumps(snapshot, ensure_ascii=False),
            ))
            message_id = cursor.lastrowid
            save_features(connection, message_id, fingerprint, features)
            if m.confirmed_label is not None:
                queued = record_correction(connection, message_id, m.confirmed_label)
            response = {
                "id": message_id,
                "label": label,
                "lead_status": label,
                "message_label": message_label,
                "message_intent": intent["message_intent"],
                "purchase_intent": intent["resolved_intent"],
                "reason": intent["reason"],
                "context_used": intent["context_used"],
                "reply_context": intent["reply_context"],
                "score": round(score, 1),
                "text_score": round(text_score, 1),
                "behavior_points": points,
                "message_count": count,
                "delay_minutes": None if delay is None else round(delay, 1),
                "delay_source": delay_source,
                "confidence": round(max(probabilities.values()), 3),
                "model_version": version_for(revision),
                "training_queued": bool(queued),
            }
            connection.execute(
                "UPDATE messages SET response_json = ? WHERE id = ?",
                (json.dumps(response, ensure_ascii=False), message_id)
            )

    if queued:
        learner.notify()
    return response


@app.post("/correct")
def correct(c: Correction):
    with closing(connect_database(DB_PATH)) as connection:
        with connection:
            changed = record_correction(connection, c.id, c.corrected_label)
            if changed is None:
                raise HTTPException(status_code=404, detail="Prediction ID not found")
    if changed:
        learner.notify()
    return {
        "ok": True,
        "id": c.id,
        "label": c.corrected_label,
        "training_queued": changed,
    }


@app.post("/outcome")
def outcome(o: Outcome):
    with closing(connect_database(DB_PATH)) as connection:
        with connection:
            cursor = connection.execute(
                "UPDATE messages SET outcome = ? WHERE id = ?", (o.outcome, o.id)
            )
            if cursor.rowcount == 0:
                raise HTTPException(status_code=404, detail="Prediction ID not found")
    return {"ok": True}


@app.get("/training/status")
def training_status():
    return learner.status()
