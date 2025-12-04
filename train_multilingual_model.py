# train_multilingual_model.py
import math
from pathlib import Path
import pandas as pd
import numpy as np
import evaluate
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

ROOT = Path.cwd()
HF_DIR = ROOT / "hf_datasets"
MODEL_NAME = "xlm-roberta-base"
OUT_DIR = ROOT / "models" / "xlm-r-multilingual"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters tuned for RTX 3060 (12GB VRAM)
EPOCHS = 3
PER_DEVICE_BATCH = 8       # reduce if OOM
GRAD_ACCUM = 2
LR = 2e-5
MAX_LEN = 256              # reduce to 128 if you need faster runs / less memory

def load_csv_as_dataset(path):
    df = pd.read_csv(path)
    # create text column
    df['text'] = (df.get('title','').fillna('') + ' ' + df['body'].fillna('')).astype(str)
    return Dataset.from_pandas(df[['text','label']])

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro')
    prec = precision_score(labels, preds, average='macro', zero_division=0)
    rec = recall_score(labels, preds, average='macro', zero_division=0)
    return {'accuracy': acc, 'f1_macro': f1, 'precision_macro': prec, 'recall_macro': rec}

def main():
    # load splits
    train_csv = HF_DIR / "train.csv"
    val_csv = HF_DIR / "validation.csv"
    test_csv = HF_DIR / "test.csv"
    if not train_csv.exists():
        raise FileNotFoundError("Run prepare_multilingual_dataset.py first to produce CSVs in hf_datasets")
    print("Loading CSVs...")
    train_ds = load_csv_as_dataset(train_csv)
    val_ds = load_csv_as_dataset(val_csv)
    test_ds = load_csv_as_dataset(test_csv)

    # quick GPU check
    print("Torch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        try:
            print("GPU count:", torch.cuda.device_count())
            print("GPU name:", torch.cuda.get_device_name(0))
        except Exception as e:
            print("GPU introspect error:", e)

    # label encoding
    le = LabelEncoder()
    le.fit(train_ds['label'])
    # map labels to ints
    def encode_labels(ex):
        ex['label'] = int(le.transform([ex['label']])[0])
        return ex
    train_ds = train_ds.map(encode_labels)
    val_ds = val_ds.map(encode_labels)
    test_ds = test_ds.map(encode_labels)

    print("Label classes:", list(le.classes_))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(le.classes_))

    # tokenization
    def preprocess(batch):
        return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=MAX_LEN)
    train_ds = train_ds.map(preprocess, batched=True)
    val_ds = val_ds.map(preprocess, batched=True)
    test_ds = test_ds.map(preprocess, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer)

    training_args = TrainingArguments(
        output_dir=str(OUT_DIR),
        eval_strategy="epoch",                    # evaluation at end of each epoch
        save_strategy="epoch",
        learning_rate=LR,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        dataloader_num_workers=4,                 # speed up data loading (adjust if needed)
        dataloader_pin_memory=True,               # speed up host -> GPU transfers
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        fp16=True,                                # mixed precision for RTX 3060
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=200,
        save_total_limit=3,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()
    # evaluate on test
    metrics = trainer.evaluate(test_ds)
    print("Test metrics:", metrics)
    # save tokenizer & label encoder
    tokenizer.save_pretrained(OUT_DIR)
    # save label mapping
    import joblib
    joblib.dump(le, OUT_DIR / "label_encoder.joblib")
    print("Model and tokenizer saved to", OUT_DIR)

if __name__ == "__main__":
    main()
