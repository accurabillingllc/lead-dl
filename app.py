import hashlib
import os
import threading
from contextlib import asynccontextmanager, closing
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from online_learning import (
    OnlineLearner,
    connect_database,
    record_correction,
    save_features,
    softmax,
)


MODEL_VERSION = "dl-v1"
MODEL_DIR = Path(os.environ.get("LEAD_MODEL_DIR", "lead_model")).resolve()
DB_PATH = Path(os.environ.get("LEADS_DB_PATH", "leads.db")).resolve()
HOT_FROM = 70
WARM_FROM = 40

LeadLabel = Literal["cold", "warm", "hot"]


def model_fingerprint(directory):
    """Identify the base weights and tokenizer used to produce stored features."""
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
base_weights = head.out_proj.weight.detach().float().cpu().numpy().copy()
base_bias = head.out_proj.bias.detach().float().cpu().numpy().copy()
fingerprint = model_fingerprint(MODEL_DIR)


def extract_features(message):
    """Use the frozen XLM-RoBERTa encoder and classification projection."""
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


learner = OnlineLearner(
    DB_PATH, fingerprint, labels, base_weights, base_bias, extract_features
)


@asynccontextmanager
async def lifespan(application):
    learner.start()
    try:
        yield
    finally:
        learner.stop()


app = FastAPI(lifespan=lifespan)


class Msg(BaseModel):
    customer_id: str
    message: str
    reply_delay_minutes: Optional[float] = None
    message_count: Optional[int] = None
    confirmed_label: Optional[LeadLabel] = None


class Correction(BaseModel):
    id: int
    corrected_label: LeadLabel


class Outcome(BaseModel):
    id: int
    outcome: str


def behavior_points(delay, count):
    points = 0
    if delay is not None:
        if delay <= 15:
            points += 10
        elif delay >= 1440:
            points -= 10
    if count >= 6:
        points += 10
    elif count >= 3:
        points += 5
    return points


def version_for(revision):
    return f"{MODEL_VERSION}+online-r{revision}" if revision else MODEL_VERSION


@app.get("/")
def home():
    return {"status": "running", "model_version": version_for(learner.active_revision)}


@app.post("/predict")
def predict(m: Msg):
    features, base_logits = extract_features(m.message)
    logits, revision = learner.score(features, base_logits)
    probabilities = dict(zip(labels, softmax(logits).tolist()))
    text_score = 100 * (probabilities["hot"] + 0.5 * probabilities["warm"])
    confidence = max(probabilities.values())
    queued = False

    with closing(connect_database(DB_PATH)) as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute("""
                SELECT created_at FROM messages
                WHERE customer_id = ? ORDER BY id DESC
            """, (m.customer_id,)).fetchall()
            count = m.message_count if m.message_count is not None else len(previous) + 1
            delay = m.reply_delay_minutes
            if delay is None and previous:
                delay = (datetime.now() - datetime.fromisoformat(previous[0]["created_at"])).total_seconds() / 60

            points = behavior_points(delay, count)
            final = max(0, min(100, text_score + points))
            label = "hot" if final >= HOT_FROM else "warm" if final >= WARM_FROM else "cold"
            cursor = connection.execute("""
                INSERT INTO messages (
                    created_at, customer_id, message, reply_delay_minutes,
                    message_count, text_score, behavior_points, final_score,
                    label, confidence, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(), m.customer_id, m.message, delay,
                count, text_score, points, final, label, confidence, version_for(revision)
            ))
            message_id = cursor.lastrowid
            save_features(connection, message_id, fingerprint, features)
            if m.confirmed_label is not None:
                queued = record_correction(connection, message_id, m.confirmed_label)

    if queued:
        learner.notify()
    return {
        "id": message_id,
        "label": label,
        "score": round(final, 1),
        "text_score": round(text_score, 1),
        "behavior_points": points,
        "message_count": count,
        "delay_minutes": None if delay is None else round(delay, 1),
        "confidence": round(confidence, 3),
        "model_version": version_for(revision),
        "training_queued": bool(queued),
    }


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
