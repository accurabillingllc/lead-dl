# Works in Google Colab (GPU, fast) or in VS Code on your PC (CPU, slower).
# Needs a CSV with columns: message,label  (label = hot / warm / cold)
# Later, change DATA_FILE to your real, checked messages.
DATA_FILE = "seed_messages.csv"

import pandas as pd
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

LABELS = ["cold", "warm", "hot"]
MODEL = "xlm-roberta-base"   # multilingual model
set_seed(42)

# 1. Load and clean the real messages
df = pd.read_csv(DATA_FILE).dropna(subset=["message", "label"])
df["label"] = df["label"].str.strip().str.lower()
df = df[df["label"].isin(LABELS)].drop_duplicates(subset="message")
df["labels"] = df["label"].map({name: i for i, name in enumerate(LABELS)})
print(df["label"].value_counts())

train, test = train_test_split(df, test_size=0.2, random_state=42,
                               stratify=df["labels"])

# 2. Baseline: your current method, trained on the same data
base = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                     LogisticRegression(max_iter=1000, class_weight="balanced"))
base.fit(train["message"], train["labels"])
print("\n=== TF-IDF + logistic regression ===")
print(classification_report(test["labels"], base.predict(test["message"]),
                            target_names=LABELS))

# 3. Fine-tune the Transformer
tokenizer = AutoTokenizer.from_pretrained(MODEL)


def prepare(data):
    ds = Dataset.from_pandas(data[["message", "labels"]], preserve_index=False)
    return ds.map(lambda b: tokenizer(b["message"], truncation=True, max_length=128),
                  batched=True)


model = AutoModelForSequenceClassification.from_pretrained(
    MODEL,
    num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)),
    label2id={name: i for i, name in enumerate(LABELS)},
)

args = TrainingArguments(output_dir="out", num_train_epochs=4,
                         per_device_train_batch_size=16, learning_rate=2e-5,
                         weight_decay=0.01, save_strategy="no", report_to="none",
                         fp16=torch.cuda.is_available())

trainer = Trainer(model=model, args=args, train_dataset=prepare(train),
                  data_collator=DataCollatorWithPadding(tokenizer))
trainer.train()

preds = trainer.predict(prepare(test)).predictions.argmax(-1)
print("\n=== Transformer ===")
print(classification_report(test["labels"], preds, target_names=LABELS))

# 4. Save the new model
trainer.save_model("lead_model")
tokenizer.save_pretrained("lead_model")
