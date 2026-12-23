import unittest

import numpy as np

from conversation_intent import analyze, detect_intent, feature_vector, initial_head
from online_learning import softmax


class ConversationIntentTests(unittest.TestCase):
    labels = ("cold", "warm", "hot")

    def score(self, message, history=(), reply=None, raw=(-1, 2, -1), delay=None, count=1):
        probabilities = dict(zip(self.labels, softmax(raw)))
        result = analyze(message, history, reply, probabilities)
        features = feature_vector(raw, result, delay, count)
        weights, bias = initial_head(self.labels)
        probs = dict(zip(self.labels, softmax(weights @ features + bias)))
        score = 100 * (probs["hot"] + 0.5 * probs["warm"])
        label = "hot" if score >= 70 else "warm" if score >= 40 else "cold"
        return result, label

    def test_clear_intent_and_browsing(self):
        examples = {
            "Hi": "greeting",
            "I want to buy today": "purchase",
            "What is the price?": "interest",
            "I don't want to buy": "rejection",
            "I'm just passing time": "browsing",
            "I'm just looking": "browsing",
            "I am not going to buy": "rejection",
            "bas dekh raha hun": "browsing",
            "mujhe order karna hai": "purchase",
            "shayad I want to buy": "interest",
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(detect_intent(text), expected)

    def test_ok_uses_the_replied_to_question(self):
        history = [
            {"role": "agent", "text": "Shall I confirm your order?", "message_id": "a1"},
            {"role": "agent", "text": "Would you like more details?", "message_id": "a2"},
        ]
        result, label = self.score("OK", history, "a1", raw=(4, 0, -4))
        self.assertEqual(result["resolved_intent"], "purchase")
        self.assertEqual(result["reply_context"], "matched")
        self.assertEqual(label, "hot")
        result, label = self.score("OK", history, "a2", raw=(4, 0, -4))
        self.assertEqual(result["resolved_intent"], "interest")
        self.assertEqual(label, "warm")

    def test_ok_preserves_recent_customer_intent(self):
        history = [
            {"role": "customer", "text": "I want to buy today"},
            {"role": "agent", "text": "Thank you for contacting us."},
        ]
        result, label = self.score("OK", history, raw=(4, 0, -4))
        self.assertEqual(result["source"], "history")
        self.assertEqual(label, "hot")
        result, label = self.score("OK", (), raw=(-4, 0, 4))
        self.assertEqual(result["resolved_intent"], "unclear")
        self.assertEqual(label, "cold")

    def test_rejection_overrides_prior_purchase(self):
        history = [{"role": "customer", "text": "I want to buy today"}]
        result, label = self.score("No thanks, I'm not interested", history, raw=(-4, 0, 4))
        self.assertEqual(result["resolved_intent"], "rejection")
        self.assertEqual(label, "cold")

    def test_negative_reply_depends_on_question(self):
        purchase = [{"role": "agent", "text": "Shall I confirm your order?", "message_id": "a"}]
        result, label = self.score("No", purchase, "a")
        self.assertEqual(result["resolved_intent"], "rejection")
        self.assertEqual(label, "cold")
        history = [
            {"role": "customer", "text": "I want to buy today"},
            {"role": "agent", "text": "Do you have any questions?", "message_id": "b"},
        ]
        result, label = self.score("No", history, "b")
        self.assertEqual(result["resolved_intent"], "purchase")
        self.assertEqual(label, "hot")
        result, label = self.score("No thanks", history)
        self.assertEqual(result["resolved_intent"], "purchase")
        result, label = self.score("No thanks", history[:1])
        self.assertEqual(result["resolved_intent"], "rejection")
        self.assertEqual(label, "cold")

    def test_ambiguous_agent_question_does_not_confirm_purchase(self):
        history = [{"role": "agent", "text": "Should I confirm your order or cancel it?",
                    "message_id": "a"}]
        result, label = self.score("OK", history, "a", raw=(4, 0, -4))
        self.assertEqual(result["resolved_intent"], "unclear")
        self.assertEqual(label, "cold")

    def test_acknowledgment_uses_reviewed_status(self):
        history = [
            {"role": "customer", "text": "I want to buy", "reviewed_label": "cold"},
            {"role": "agent", "text": "Thank you for your time."},
        ]
        result, label = self.score("OK, thank you 👍", history, raw=(2, 0, -2))
        self.assertEqual(result["message_intent"], "acknowledgment")
        self.assertEqual(result["resolved_intent"], "low_intent")
        self.assertEqual(label, "cold")

    def test_model_and_behavior_are_used(self):
        result, label = self.score("Please reserve two units for tomorrow", raw=(-3, -2, 4))
        self.assertEqual(result["resolved_intent"], "purchase")
        self.assertEqual(result["source"], "model")
        self.assertEqual(label, "hot")
        result = analyze("OK", [], "missing")
        self.assertEqual(result["reply_context"], "unresolved")
        cold = feature_vector((-1, 0, 1), result, 1500, 1)
        active = feature_vector((-1, 0, 1), result, 3, 6)
        self.assertFalse(np.array_equal(cold, active))


if __name__ == "__main__":
    unittest.main()
