# Lead DL — Lead Scoring API

Yeh project customer ke message ko dekh kar batata hai ke lead kitni interested lagti hai. API message ko **hot**, **warm** ya **cold** label deti hai aur 0 se 100 tak score banati hai. Message ka text aur conversation ki activity dono score mein shamil hote hain.

## Project ka flow

1. Customer ka message aur `customer_id` `/predict` par bhejein.
2. XLM-RoBERTa model text ki hot, warm aur cold probabilities nikalta hai.
3. API conversation ki activity ke points add karti hai.
4. Final label aur score response mein milte hain. Prediction `leads.db` mein save ho jati hai.
5. Baad mein `/correct` se sahi label aur `/outcome` se sale ka result record kar sakte hain.

Yeh FastAPI service hai. Browser mein API ka interactive page `http://127.0.0.1:8000/docs` par milta hai.

## Labels aur scoring

| Label | Matlab | Final score |
| --- | --- | --- |
| Hot | Customer order ya payment ke liye tayyar lagta hai | 70–100 |
| Warm | Customer details ya price pooch raha hai | 40 ya zyada, 70 se kam |
| Cold | Filhaal interest kam hai ya customer mana kar raha hai | 40 se kam |

Text score ka formula `100 × (P(hot) + 0.5 × P(warm))` hai. Model ki probabilities se text score banta hai.

| Activity | Points |
| --- | --- |
| Reply delay 15 minutes ya kam | +10 |
| Reply delay 1,440 minutes ya zyada | −10 |
| Message count 3–5 | +5 |
| Message count 6 ya zyada | +10 |

Final score text score aur activity points ka total hai. API ise 0–100 ke andar rakhti hai. Thresholds `app.py` mein `HOT_FROM` aur `WARM_FROM` se set hote hain.

Agar `message_count` na bhejein to API us customer ki saved predictions se count nikalti hai. Agar `reply_delay_minutes` na bhejein aur purani prediction maujood ho to API us prediction ke waqt se guzre minutes use karti hai. Pehli prediction par delay khaali rehta hai.

`confidence` model ki sab se bari class probability hai. Yeh final score ya sale hone ka percentage nahi hai.

## Windows par setup

Git, Git LFS aur Python 3 chahiye. Model ka size taqreeban 1.1 GB hai, is liye clone aur pehli model download mein waqt lag sakta hai.

PowerShell mein repository clone karein.

```powershell
git lfs install
git clone https://github.com/accurabillingllc/lead-dl.git
cd lead-dl
git lfs pull
```

Agar project pehle se computer par hai to us folder mein PowerShell kholein aur clone wala step skip karein. `lead_model/model.safetensors` agar sirf chhoti pointer file ho to `git lfs pull` chalayein.

Virtual environment banayein aur packages install karein.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn torch transformers safetensors pandas datasets scikit-learn accelerate
```

Agar `py` command available nahi hai to pehli command mein `python` use karein. PyTorch ka package CPU ya GPU ke mutabiq alag ho sakta hai. Project ke saath fixed dependency versions ki file abhi nahi hai.

Linux ya macOS par environment banane aur packages install karne ke liye yeh commands use kar sakte hain.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install fastapi uvicorn torch transformers safetensors pandas datasets scikit-learn accelerate
```

## API chalana

Project ke root folder se PowerShell mein chalayein.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Linux ya macOS par `.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000` use karein.

Model startup par load hota hai. Server chalne ke baad `http://127.0.0.1:8000/` par status aur `http://127.0.0.1:8000/docs` par API docs khol sakte hain. Server rokne ke liye terminal mein Ctrl+C dabayein.

## API use karna

### Prediction

`POST /predict` ke liye `customer_id` aur `message` zaroori hain. `reply_delay_minutes` aur `message_count` optional hain.

Server chalte waqt doosri PowerShell window mein example chalayein.

```powershell
$prediction = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/predict' `
  -ContentType 'application/json' `
  -Body (@{
    customer_id = 'C001'
    message = 'payment kaise karun? main abhi order confirm karta hun'
  } | ConvertTo-Json)

$prediction
```

Response kuch is tarah ho sakta hai. Score message aur model ke mutabiq badal sakta hai.

```json
{
  "id": 1,
  "label": "hot",
  "score": 99.8,
  "text_score": 99.8,
  "behavior_points": 0,
  "message_count": 1,
  "delay_minutes": null,
  "confidence": 0.997
}
```

`id` saved prediction ki ID hai. Isi ID ko feedback ke liye use karein.

### Correct label record karna

Agar prediction ka label galat ho to `POST /correct` se sahi label save karein.

```powershell
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/correct' `
  -ContentType 'application/json' `
  -Body (@{ id = $prediction.id; corrected_label = 'hot' } | ConvertTo-Json)
```

### Sale ka result record karna

`POST /outcome` se usi prediction ka result save karein. Example mein `bought` use hua hai. Sale na ho to `not_bought` likh sakte hain.

```powershell
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/outcome' `
  -ContentType 'application/json' `
  -Body (@{ id = $prediction.id; outcome = 'bought' } | ConvertTo-Json)
```

Feedback sirf database mein save hota hai. In endpoints se model apne aap retrain nahi hota. Maujooda code label aur outcome ke text ko fixed values tak restrict nahi karta aur missing ID par bhi `ok` return kar sakta hai.

### Endpoint summary

| Method | Path | Kaam |
| --- | --- | --- |
| GET | `/` | API status aur model version |
| POST | `/predict` | Score aur label banakar save karna |
| POST | `/correct` | Saved prediction ka corrected label rakhna |
| POST | `/outcome` | Saved prediction ka sale result rakhna |

## Data aur model training

`seed_messages.csv` mein 820 generated example messages hain. In mein English, Roman Urdu aur mixed messages shamil hain. Columns `message`, `label` aur `language` hain.

Apna labeled data use karne ke liye CSV mein kam az kam `message` aur `label` columns rakhein. Labels `cold`, `warm` ya `hot` hon. Misal

```csv
message,label
"Please send the invoice",hot
"Price kya hai?",warm
"Abhi zaroorat nahi",cold
```

Yeh sirf format ki misal hai. Training ke liye har label ke kaafi examples rakhein taake train aur test split ho sake.

Training script mein `DATA_FILE` ko apni CSV ke path par set karein. Phir project root se PowerShell mein chalayein.

```powershell
.\.venv\Scripts\python.exe train_transformer.py
```

Script duplicate messages hata kar data ka 80% training aur 20% testing ke liye rakhti hai. Pehle TF-IDF aur logistic regression ka baseline chalati hai, phir `xlm-roberta-base` ko fine-tune karti hai. Dono ke classification reports terminal mein aate hain. Training ke liye base model download ho sakta hai. CPU par training mein zyada waqt lag sakta hai.

Training `lead_model` mein model aur tokenizer save karti hai. Is se existing model files overwrite ho sakti hain, is liye purana model chahiye ho to pehle uski copy rakhein.

Demo data dobara generate karne ke liye yeh command hai.

```powershell
.\.venv\Scripts\python.exe make_seed_data.py
```

Yeh `seed_messages.csv` ko overwrite karti hai. Apna data rakhna ho to uski copy pehle save karein.

## Files ka matlab

| File ya folder | Kaam |
| --- | --- |
| `app.py` | FastAPI endpoints, scoring rules aur SQLite storage |
| `lead_model/` | Trained model, tokenizer aur configuration |
| `lead_model/model.safetensors` | Model weights, Git LFS se milte hain |
| `train_transformer.py` | Baseline aur Transformer training |
| `make_seed_data.py` | Demo messages generate karna |
| `seed_messages.csv` | Generated training examples |
| `leads.db` | Local predictions aur feedback, zaroorat par create hoti hai |
| `split-zip.ps1` | Purana ZIP splitting helper, normal API setup ke liye zaroori nahi |
| `.gitattributes` | Model weights ke liye Git LFS setting |
| `.gitignore` | Local database, environment aur ZIP files ko Git se exclude karta hai |

Database customer IDs aur messages bhi save karti hai. `leads.db` local file hai aur repository mein upload nahi hoti.
