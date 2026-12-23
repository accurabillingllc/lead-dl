# Lead DL — Conversation-aware Lead Scoring API

Yeh FastAPI service WhatsApp customer messages ko **Hot**, **Warm** ya **Cold** status deti hai. Ab latest message ke saath recent conversation, replied-to message aur activity ko bhi dekhti hai. Har request ka result SQLite mein save hota hai.

## Kaise kaam karta hai

| Conversation | Expected status |
| --- | --- |
| Customer: Hi | Cold |
| Customer: What is the price? | Warm |
| Customer: I want to buy today | Hot |
| Agent: Shall I confirm your order? Customer: OK | Hot |
| Agent: Would you like more details? Customer: OK | Warm |
| Customer: I am just passing time | Cold |
| Customer: No thanks, I am not interested | Cold |

Yeh examples expected behavior dikhate hain. Actual score trained model, context aur feedback se banta hai. Sirf "OK" se purchase ka yaqeen nahi hota. API replied-to agent question dekhti hai, phir recent customer intent dekhti hai. Context na mile to acknowledgment ko low-intent samajhti hai.

## Scoring

XLM-RoBERTa har current message ke logits nikalta hai. Conversation logic clear purchase, interest, rejection, browsing, greeting aur acknowledgment ke signals dekhti hai. Ek chhota classification head model logits, resolved intent aur activity features ko combine karta hai.

Final score `100 × (P(hot) + 0.5 × P(warm))` hai. `70` ya zyada Hot, `40` ya zyada Warm, aur baqi Cold hai. `text_score` sirf current message ke base model ka score hai. `behavior_points` purane activity rules ka summary hai. Final score mein behavior contextual head ke features ke zariye shamil hota hai.

Response mein `label` aur `lead_status` ek hi overall status hain. `message_label` sirf current message ke base model ka top label hai. `message_intent` current text ka detected intent hai. `purchase_intent` context se resolved intent hai. `reason` aur `reply_context` batate hain ke kaunsa evidence use hua. `confidence` contextual head ki sab se bari class probability hai.

## Setup

Git LFS se `lead_model/model.safetensors` ki full file download honi chahiye. Model taqreeban 1.1 GB hai. Project root se commands chalayein.

```bash
git lfs install
git clone https://github.com/accurabillingllc/lead-dl.git
cd lead-dl
git lfs pull
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install fastapi uvicorn torch transformers safetensors numpy pandas datasets scikit-learn accelerate
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Windows PowerShell par virtual environment aur run commands yeh hain.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn torch transformers safetensors numpy pandas datasets scikit-learn accelerate
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

API ki interactive docs `http://127.0.0.1:8000/docs` par hain. Model startup par load hota hai. `LEADS_DB_PATH` se database ka absolute path set kar sakte hain. Default `leads.db` project ke working folder mein hai. `LEAD_MODEL_DIR` se model folder set ho sakta hai.

## Predict with conversation context

`POST /predict` ke liye `customer_id` aur `message` zaroori hain. Purane requests bhi chalti hain. Agent ke messages aur exact reply samajhne ke liye `history` aur WhatsApp ke message IDs bhejein.

```json
{
  "customer_id": "C001",
  "conversation_id": "chat-1",
  "message_id": "customer-msg-3",
  "reply_to_message_id": "agent-msg-2",
  "timestamp": "2026-12-21T10:05:00Z",
  "message": "OK",
  "history": [
    {
      "role": "customer",
      "text": "I want to buy today",
      "message_id": "customer-msg-1",
      "timestamp": "2026-12-21T10:03:00Z"
    },
    {
      "role": "agent",
      "text": "Shall I confirm your order?",
      "message_id": "agent-msg-2",
      "timestamp": "2026-12-21T10:04:00Z"
    }
  ]
}
```

History mein current message se pehle ke turns oldest-first bhejein. Roles `customer` aur `agent` hain. `reply_to_message_id` mile to exact target match hota hai. ID na ho to latest agent question aur recent customer intent use ho sakte hain. ID mile magar target na mile to `reply_context` mein `unresolved` aata hai.

History omit karne par API apne SQLite records se recent customer messages leti hai. Agent ke WhatsApp replies tabhi available honge jab caller history bheje. `history: []` bhejne par stored history use nahi hoti.

`conversation_id` omit karne par `customer_id` conversation scope ban jata hai. `message_id` dene par isi customer aur conversation ki repeated request existing prediction ID return karti hai aur training dobara queue nahi hoti. `timestamp` mein timezone dena behtar hai.

`reply_delay_minutes` aur `message_count` optional hain. Delay omit ho to API available agent timestamp, ya pichle message ka waqt use karti hai. Count recent customer messages se nikalta hai. Default context 10 turns aur 1,440 minutes ka idle window hai. Inhein `LEAD_CONTEXT_TURNS` aur `LEAD_CONTEXT_IDLE_MINUTES` se set kar sakte hain. Explicitly replied-to agent message purana ho tab bhi use kiya ja sakta hai.

Example response ke important fields

```json
{
  "id": 12,
  "label": "hot",
  "lead_status": "hot",
  "message_label": "cold",
  "message_intent": "acknowledgment",
  "purchase_intent": "purchase",
  "reason": "Acknowledgment of a purchase question",
  "context_used": true,
  "reply_context": "matched",
  "score": 91.2,
  "training_queued": false
}
```

Scores illustrative hain. `reply_context` ki values `matched`, `recent`, `unresolved` ya `none` hain.

## Corrections aur training

`POST /correct` par prediction ki numeric `id` aur sahi label bhejein.

```json
{
  "id": 12,
  "corrected_label": "warm"
}
```

Original label se different correction background training queue karti hai. Unchanged label par training queue nahi hoti. Purani correction original label par wapas karne se us example ko training set se hata kar head rebuild hota hai. Corrected status matching future history turns mein use ho sakta hai jab message IDs available hon.

Training sirf corrected examples se contextual head update karti hai. Base Transformer frozen rehta hai. Head aur feedback `leads.db` mein save hote hain. `GET /training/status` se progress dekhein. `POST /outcome` sales result save karta hai aur training trigger nahi karta.

Existing database ko upgrade karte waqt schema automatically extend hota hai. Context head ki nayi version ke liye purani corrections se rebuild ho sakta hai. Purane records mein conversation history na ho to unke current message se features bante hain. Existing database ko preserve karein.

## Manual Transformer training

`seed_messages.csv` mein English, Roman Urdu aur mixed generated examples hain. Apne labeled CSV mein `message,label` columns rakhein. Labels `cold`, `warm` aur `hot` hain. `train_transformer.py` mein `DATA_FILE` set karke run karein.

```bash
.venv/bin/python train_transformer.py
```

Script baseline aur XLM-RoBERTa fine-tuning chalati hai. Yeh `lead_model` ki existing files overwrite kar sakti hai. Purana model chahiye ho to pehle copy rakh lein. `make_seed_data.py` demo CSV ko overwrite karke dobara generate karti hai.

## Files

| File | Kaam |
| --- | --- |
| `app.py` | API, conversation storage aur scoring |
| `conversation_intent.py` | Intent, reply context aur behavior features |
| `online_learning.py` | Correction-only background head training aur SQLite migration |
| `lead_model/` | Base model aur tokenizer |
| `train_transformer.py` | Manual full-model training |
| `make_seed_data.py`, `seed_messages.csv` | Generated seed data |
| `tests/` | Unit aur optional real-model integration tests |

Unit tests ke liye `python -m unittest discover -s tests -v` chalayein. Real model test ke liye `RUN_MODEL_TESTS=1` environment variable set karein.

## Test limitations

Intent rules English aur Roman Urdu ki common phrases cover karti hain. Saray expressions cover nahi hote. Representative reviewed conversations se results check karein. Agent questions aur customer replies ki ordering aur timestamps sahi hon to context behtar hota hai.