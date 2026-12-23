"""Conversation intent and context features for lead scoring."""

import re
import unicodedata

import numpy as np


INTENTS = (
    "purchase", "interest", "rejection", "browsing", "acknowledgment",
    "negative_acknowledgment", "greeting", "unclear",
)
RESOLVED = ("purchase", "interest", "rejection", "browsing", "low_intent", "unclear")
SOURCES = ("current", "reply", "history", "model", "neutral")
MEANINGFUL = frozenset(("purchase", "interest", "rejection", "browsing"))
CONTEXT_VERSION = "conversation-intent-v1"

REJECTION = re.compile(
    r"\b(?:not interested|no longer interested|not buying|won'?t (?:buy|order)|"
    r"(?:do not|don'?t|didn'?t) (?:want|need|wish to) (?:to (?:buy|order)|it|this|one)|"
    r"not (?:planning|going|looking) to (?:buy|order|purchase)|"
    r"no thanks|no thank you|stop (?:messaging|contacting)|wrong number|"
    r"abhi (?:bilkul )?(?:nahi|nahin|nai)|(?:nahi|nahin|nai) chahiye|"
    r"(?:interested|interest) (?:nahi|nahin|nai)|"
    r"(?:buy|order|purchase) (?:nahi|nahin|nai) (?:karna|krna|karni)|"
    r"(?:mat|na) (?:bhejein|bhejna|karein|karna))\b"
)
BROWSING = re.compile(
    r"\b(?:just (?:browsing|looking(?: around| for now)?(?!\s+to\s+(?:buy|order|purchase)))|only (?:browsing|looking)|"
    r"just passing time|passing the time|time ?pass|sirf (?:dekh|dekhen|dekhna)|"
    r"bas (?:dekh|dekhta|dekh raha|dekh rahi)|bas time ?pass)\b"
)
TENTATIVE = re.compile(
    r"\b(?:maybe|might|not sure|thinking about|considering|perhaps|"
    r"shayad|soch raha|soch rahi|sochunga|sochungi)\b"
)
PURCHASE = re.compile(
    r"\b(?:i (?:really |definitely )?(?:want|need|plan|intend|am ready|will|would like)"
    r"\s+(?:to\s+)?(?:buy|order|purchase|place an order|confirm (?:my|the) order)|"
    r"i'?d like to (?:buy|order|purchase|place an order)|"
    r"ready to (?:buy|order|purchase|pay|confirm)|"
    r"(?:place|confirm|book|finalize) (?:my|the|an|this) order|"
    r"(?:send|share|give)(?: me| us)? (?:the |an? |your )?(?:invoice|payment link|bank details)|"
    r"(?:order|purchase) (?:confirm|place|karna|krna|karni|karo|kar dein)|"
    r"(?:buy|kharid|khareed) (?:karna|krna|karni|karunga|karungi|kar raha|kar rahi)|"
    r"(?:invoice|payment link|account number) (?:bhej|bhej dein|send))\b"
)
DESIRED_ITEM = re.compile(r"\b(?:mujhe|mjy|muje)\b.+\b(?:chahiye|chahye|chahiey)\b")
INFORMATION = re.compile(
    r"\b(?:price|pricing|cost|how much|details|information|info|features|warranty|"
    r"available|availability|stock|discount|sample|shipping|delivery charges|"
    r"rate|qeemat|keemat|kimat|kitne ka|kitni|kya hai|maloomat)\b"
)
ACK = re.compile(
    r"^(?:ok(?:ay)?|yes|yeah|yep|sure|alright|all right|fine|haan|han|ji|jee|"
    r"theek(?: hai)?|thik(?: hai)?|acha|achha|bilkul|got it|noted|go ahead|"
    r"please do|let's do it)"
    r"(?:\s+(?:yes|sure|thanks|thank you|ji|jee|theek hai|thik hai|please|"
    r"bhai|bro|sir|madam|noted))*$"
)
NEGATIVE_ACK = re.compile(r"^(?:no|nope|nah|nahi|nahin|nai|no thanks|no thank you)$")
GREETING = re.compile(
    r"^(?:hi|hello|hey|salam|salaam|assalamualaikum|assalam o alaikum|aoa)"
    r"(?:\s+(?:there|bro|bhai|sir|madam))?[.!?, ]*$"
)
QUESTION = re.compile(
    r"\?|^(?:shall|should|would|do you|are you|can i|may i|can we|"
    r"kya|kia|ap (?:order|confirm)|aap (?:order|confirm))\b"
)
PURCHASE_PROMPT = re.compile(
    r"\b(?:confirm|place|process|complete|finalize|book|submit) (?:your|the|an?|this) order\b|"
    r"\b(?:ready|want|like|wish) to (?:buy|order|purchase|pay)\b|"
    r"\b(?:send|share) (?:you )?(?:the |an? |your )?(?:invoice|payment link)\b|"
    r"\b(?:order|payment) (?:confirm|kar dein|karein|karein ge)\b|"
    r"\b(?:order (?:karna|krna|confirm)|invoice bhej)\b"
)
INTEREST_PROMPT = re.compile(
    r"\b(?:more (?:details|information|info)|(?:see|want|like|know) (?:the )?"
    r"(?:price|details|features|options)|share (?:the )?(?:price|details|information)|"
    r"(?:sample|details) (?:chahiye|chahye))\b"
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    return " ".join(text.replace("\u2019", "'").replace("\u2018", "'").split())


def detect_intent(text):
    text = normalize(text)
    if not text:
        return "unclear"
    acknowledgment = re.sub(r"[^\w\s']", " ", text)
    acknowledgment = " ".join(acknowledgment.split())
    if NEGATIVE_ACK.fullmatch(acknowledgment):
        return "negative_acknowledgment"
    if REJECTION.search(text):
        return "rejection"
    if BROWSING.search(text):
        return "browsing"
    if TENTATIVE.search(text):
        return "interest"
    if PURCHASE.search(text):
        return "purchase"
    if INFORMATION.search(text):
        return "interest"
    if DESIRED_ITEM.search(text):
        return "purchase"
    if ACK.fullmatch(acknowledgment):
        return "acknowledgment"
    if GREETING.fullmatch(text):
        return "greeting"
    return "unclear"


def agent_prompt(text):
    text = normalize(text)
    if not QUESTION.search(text):
        return "unclear"
    if re.search(r"\b(?:or|ya|or else|not|don't|dont)\b", text):
        return "unclear"
    if INTEREST_PROMPT.search(text):
        return "interest"
    if PURCHASE_PROMPT.search(text):
        return "purchase"
    return "unclear"


def prior_customer_intent(history):
    reviewed = {"hot": "purchase", "warm": "interest", "cold": "low_intent"}
    for turn in reversed(history):
        if turn.get("role") != "customer":
            continue
        if turn.get("reviewed_label") in reviewed:
            return reviewed[turn["reviewed_label"]]
        intent = detect_intent(turn.get("text", ""))
        if intent in MEANINGFUL:
            return intent
    return "unclear"


def analyze(message, history=(), reply_to_message_id=None, model_probs=None):
    current = detect_intent(message)
    target = None
    match = "none"
    if reply_to_message_id:
        target = next(
            (turn for turn in reversed(history)
             if turn.get("message_id") == reply_to_message_id), None
        )
        match = "matched" if target else "unresolved"
    elif history and history[-1].get("role") == "agent":
        target = history[-1]
        match = "recent"

    prior = prior_customer_intent(history)
    if current in MEANINGFUL:
        resolved, source = current, "current"
        reason = {
            "purchase": "Customer expressed purchase intent",
            "interest": "Customer asked for information or expressed interest",
            "rejection": "Customer expressed a rejection",
            "browsing": "Customer described browsing without buying",
        }[current]
    elif current == "negative_acknowledgment" and (
        (target and target.get("role") == "agent"
         and agent_prompt(target.get("text", "")) == "purchase")
        or (not target and normalize(message).strip(".!?, ") in ("no thanks", "no thank you"))
    ):
        resolved, source = "rejection", "reply" if target else "current"
        reason = "Customer declined the purchase or offer"
    elif current == "acknowledgment" and target and target.get("role") == "agent" and (
        prompt := agent_prompt(target.get("text", ""))
    ) in ("purchase", "interest"):
        resolved, source = prompt, "reply"
        reason = ("Acknowledgment of a purchase question" if prompt == "purchase"
                  else "Acknowledgment of an information question")
    elif current == "unclear" and model_probs and (
        model_probs["hot"] >= 0.8
        and model_probs["hot"] - max(model_probs["warm"], model_probs["cold"]) >= 0.25
    ):
        resolved, source = "purchase", "model"
        reason = "The trained model found strong purchase intent in the message"
    elif current in ("acknowledgment", "negative_acknowledgment", "greeting", "unclear") and prior != "unclear":
        resolved, source = prior, "history"
        reason = "Recent customer intent or reviewed status remains active"
    elif current in ("acknowledgment", "negative_acknowledgment", "greeting"):
        resolved, source = "unclear", "neutral"
        reason = "A greeting or acknowledgment has no clear purchase context"
    else:
        resolved, source = "unclear", "model"
        reason = "No clear purchase intent in the available context"

    return {
        "message_intent": current,
        "resolved_intent": resolved,
        "source": source,
        "reason": reason,
        "context_used": source in ("reply", "history"),
        "reply_context": match,
    }


def behavior_flags(delay, count):
    return np.array([
        float(delay is not None and 0 <= delay <= 15),
        float(delay is not None and delay >= 1440),
        float(count >= 3),
        float(count >= 6),
    ], dtype=np.float32)


def feature_vector(raw_logits, result, delay, count):
    logits = np.asarray(raw_logits, dtype=np.float32)
    logits = logits - logits.mean()
    # A short acknowledgment's standalone logits carry little context.
    if result["resolved_intent"] != "unclear":
        logits = np.clip(logits, -4, 4) * 0.45
    elif result["message_intent"] in ("acknowledgment", "negative_acknowledgment", "greeting"):
        logits = np.clip(logits, -4, 4) * 0.1
    current = np.eye(len(INTENTS), dtype=np.float32)[INTENTS.index(result["message_intent"])]
    resolved = np.eye(len(RESOLVED), dtype=np.float32)[RESOLVED.index(result["resolved_intent"])]
    source = np.eye(len(SOURCES), dtype=np.float32)[SOURCES.index(result["source"])]
    return np.concatenate((
        logits, current, resolved, source,
        behavior_flags(delay, count)
    ))


def initial_head(labels):
    """Start with the trained model's logits and add interpretable context features."""
    size = len(labels) + len(INTENTS) + len(RESOLVED) + len(SOURCES) + 4
    weights = np.zeros((len(labels), size), dtype=np.float32)
    weights[:, :len(labels)] = np.eye(len(labels), dtype=np.float32)
    start = len(labels) + len(INTENTS)
    adjustments = {
        "purchase": {"cold": -3.0, "warm": -0.5, "hot": 3.0},
        "interest": {"cold": -1.5, "warm": 3.5, "hot": -1.5},
        "rejection": {"cold": 3.0, "warm": -0.8, "hot": -3.0},
        "browsing": {"cold": 2.5, "warm": -0.5, "hot": -2.5},
        "low_intent": {"cold": 3.0, "warm": -0.8, "hot": -3.0},
    }
    for column, intent in enumerate(RESOLVED, start):
        for row, label in enumerate(labels):
            weights[row, column] = adjustments.get(intent, {}).get(label, 0.0)
    for row, label in enumerate(labels):
        weights[row, len(labels) + INTENTS.index("acknowledgment")] = {
            "cold": 0.4, "warm": 0.0, "hot": -0.4,
        }[label]
        weights[row, len(labels) + INTENTS.index("greeting")] = {
            "cold": 0.6, "warm": -0.1, "hot": -0.5,
        }[label]
        source_start = len(labels) + len(INTENTS) + len(RESOLVED)
        weights[row, source_start + SOURCES.index("neutral")] = {
            "cold": 2.0, "warm": 0.0, "hot": -2.0,
        }[label]
    for row, label in enumerate(labels):
        weights[row, -4:] = {
            "cold": (-0.12, 0.12, -0.05, -0.05),
            "warm": (0.04, 0.0, 0.04, 0.04),
            "hot": (0.08, -0.12, 0.05, 0.05),
        }[label]
    return weights, np.zeros(len(labels), dtype=np.float32)
