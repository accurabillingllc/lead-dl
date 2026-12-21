import random
import pandas as pd

random.seed(42)

products = ["the hoodie", "the starter package", "the earbuds", "the 5kg pack", "this product"]
products_ur = ["hoodie", "starter package", "earbuds", "5kg pack", "yeh product"]
qty = ["5", "10", "20", "50", "100"]

# ---------- English ----------
en = {
    "hot": [
        "What is the price for {q} units of {p}? I want to order this week",
        "I'd like to buy {p} today, how do I pay?",
        "Please send the invoice for {q} pieces of {p}",
        "Can you deliver {p} by Friday? I'm ready to confirm the order",
        "Send me your account details, I'll pay for {p} now",
        "Is {p} in stock? I need {q} immediately",
    ],
    "warm": [
        "What are the features of {p}?",
        "Do you have a sample of {p}?",
        "Is {p} available in other colors?",
        "What is the warranty on {p}?",
        "Do you offer discounts on bulk orders of {p}?",
        "Can you share more details about {p}?",
    ],
    "cold": [
        "Just browsing, thanks",
        "Not interested right now",
        "Please stop sending me messages",
        "Who is this? I didn't ask for this",
        "Too expensive for me, no thanks",
        "I already bought from someone else",
        "Wrong number",
        "Maybe next year, not now",
    ],
}

# ---------- Roman Urdu ----------
ur = {
    "hot": [
        "mujhe {q} {p} chahiye, kal tak deliver ho jayega?",
        "payment kaise karun? main abhi order confirm karta hun",
        "account number bhej dein, main {p} ka payment kar deta hun",
        "{q} {p} ka order place karna hai, invoice bhej dein",
        "{p} stock mein hai? mujhe aaj hi chahiye",
        "order confirm kar dein, cash on delivery ho jayega?",
    ],
    "warm": [
        "{p} ki price kya hai?",
        "kya {p} ka sample mil sakta hai?",
        "{p} mein kaun kaun se colors hain?",
        "warranty kitni milti hai {p} par?",
        "bulk order par discount milega?",
        "mujhe {p} ke baare mein thori detail chahiye",
        "bhai rate kya hai?",
    ],
    "cold": [
        "abhi zaroorat nahi, shukriya",
        "mujhe message mat karein",
        "bas dekh raha tha",
        "bohat mehnga hai, nahi chahiye",
        "kisi aur se le liya",
        "baad mein baat karte hain",
        "galat number hai",
        "aap kaun? maine kuch nahi manga",
    ],
}

# ---------- Mixed (code-mixed) ----------
mixed = {
    "hot": [
        "price kya hai for {q} pieces? I want to order today",
        "bhai {p} ready hai? payment abhi kar deta hun",
        "invoice bhej do please, order confirm hai",
    ],
    "warm": [
        "{p} ki details send karo please",
        "discount milega kya on bulk order?",
        "sample available hai? then I will decide",
    ],
    "cold": [
        "not interested bhai, thanks",
        "baad mein, abhi budget nahi hai",
        "please message mat karo",
    ],
}

# Common Roman Urdu spelling variations, because people don't spell consistently
variants = {"kya": ["kya", "kia"], "chahiye": ["chahiye", "chahye", "chahiey"],
            "hain": ["hain", "hn", "hein"], "nahi": ["nahi", "nahin", "nai"]}

openers = ["", "", "hi, ", "hello, ", "bhai ", "salam, ", "assalamualaikum, "]
closers = ["", "", "", " thanks", " please reply", " jaldi", "?"]


def vary(text):
    out = []
    for w in text.split(" "):
        core = w.strip(",?.")
        out.append(w.replace(core, random.choice(variants[core])) if core in variants else w)
    return " ".join(out)


def make(groups, lang, per_label):
    rows = []
    for label, templates in groups.items():
        for _ in range(per_label[label]):
            t = random.choice(templates)
            p = random.choice(products_ur if lang != "en" else products)
            text = t.format(p=p, q=random.choice(qty))
            if lang != "en":
                text = vary(text)
            text = random.choice(openers) + text + random.choice(closers)
            rows.append((text.lower().strip(), label, lang))
    return rows


rows = []
rows += make(en, "en", {"hot": 120, "warm": 150, "cold": 150})
rows += make(ur, "roman_urdu", {"hot": 120, "warm": 150, "cold": 150})
rows += make(mixed, "mixed", {"hot": 40, "warm": 40, "cold": 40})

df = pd.DataFrame(rows, columns=["message", "label", "language"])
df = df.drop_duplicates(subset="message").sample(frac=1, random_state=0).reset_index(drop=True)
df.to_csv("seed_messages.csv", index=False)

print(df.shape)
print(df.groupby(["language", "label"]).size())
print(df.head(10))
