import sqlite3
from datetime import datetime
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()
MODEL_VERSION = "dl-v1"

# Loads the Transformer you trained (the lead_model folder)
classifier = pipeline("text-classification", model="lead_model")

# Starting thresholds. These are guesses, tune them on real data.
HOT_FROM = 70
WARM_FROM = 40


def get_db():
    con = sqlite3.connect("leads.db")
    con.execute("""CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT, customer_id TEXT, message TEXT,
        reply_delay_minutes REAL, message_count INTEGER,
        text_score REAL, behavior_points REAL, final_score REAL,
        label TEXT, confidence REAL, model_version TEXT,
        corrected_label TEXT, outcome TEXT)""")
    return con


class Msg(BaseModel):
    customer_id: str
    message: str
    reply_delay_minutes: Optional[float] = None  # if missing, minutes since their last message
    message_count: Optional[int] = None          # if missing, counted from the saved log


class Correction(BaseModel):
    id: int
    corrected_label: str   # hot / warm / cold


class Outcome(BaseModel):
    id: int
    outcome: str           # bought / not_bought


def behavior_points(delay, count):
    """Simple, readable rules. Positive = more interested."""
    pts = 0
    if delay is not None:
        if delay <= 15:
            pts += 10      # replies fast
        elif delay >= 1440:
            pts -= 10      # takes more than a day
    if count >= 6:
        pts += 10          # active conversation
    elif count >= 3:
        pts += 5
    return pts


@app.get("/")
def home():
    return {"status": "running", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(m: Msg):
    out = classifier(m.message.lower(), top_k=None, truncation=True)
    if out and isinstance(out[0], list):
        out = out[0]
    probs = {o["label"]: o["score"] for o in out}

    # Text score: cold = 0, warm = 50, hot = 100, weighted by the model's probabilities
    text_score = 100 * (probs.get("hot", 0) + 0.5 * probs.get("warm", 0))
    confidence = max(probs.values())

    # Work out behavior values from the saved log when n8n doesn't send them
    con = get_db()
    prev = con.execute("SELECT created_at FROM messages WHERE customer_id=? ORDER BY id DESC",
                       (m.customer_id,)).fetchall()
    count = m.message_count if m.message_count is not None else len(prev) + 1
    delay = m.reply_delay_minutes
    if delay is None and prev:
        delay = (datetime.now() - datetime.fromisoformat(prev[0][0])).total_seconds() / 60

    pts = behavior_points(delay, count)
    final = max(0, min(100, text_score + pts))
    label = "hot" if final >= HOT_FROM else "warm" if final >= WARM_FROM else "cold"

    cur = con.execute(
        """INSERT INTO messages (created_at, customer_id, message, reply_delay_minutes,
           message_count, text_score, behavior_points, final_score, label, confidence,
           model_version) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (datetime.now().isoformat(), m.customer_id, m.message, delay,
         count, text_score, pts, final, label, confidence, MODEL_VERSION))
    con.commit()
    return {"id": cur.lastrowid, "label": label, "score": round(final, 1),
            "text_score": round(text_score, 1), "behavior_points": pts,
            "message_count": count,
            "delay_minutes": None if delay is None else round(delay, 1),
            "confidence": round(confidence, 3)}


@app.post("/correct")
def correct(c: Correction):
    con = get_db()
    con.execute("UPDATE messages SET corrected_label=? WHERE id=?", (c.corrected_label, c.id))
    con.commit()
    return {"ok": True}


@app.post("/outcome")
def outcome(o: Outcome):
    con = get_db()
    con.execute("UPDATE messages SET outcome=? WHERE id=?", (o.outcome, o.id))
    con.commit()
    return {"ok": True}
