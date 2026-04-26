
# ==========================================
# TRAINING SCRIPT FOR GOOGLE COLAB
# ==========================================

# 1. INSTALL DEPENDENCIES
# !pip install -q transformers datasets sentencepiece accelerate scikit-learn pandas numpy

import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer, 
    DataCollatorWithPadding
)
from datasets import Dataset
import os

# CONFIG
MODEL_NM = 'microsoft/deberta-v3-base'
MAX_LEN = 512      # Base model can handle full length better
BATCH_SIZE = 8     # Smaller batch for Base model on Colab GPU
LR = 2e-5
EPOCHS = 3         # Base models train faster, but 3 is safe
WANDB_DISABLED = True

os.environ["WANDB_DISABLED"] = "true"

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.expm1(predictions.flatten())
    labels = np.expm1(labels.flatten())
    mae = mean_absolute_error(labels, predictions)
    return {"mae": mae}

def main():
    print("Assuming train_processed.csv and test_processed.csv are uploaded to content root...")
    
    # Load Data
    try:
        df = pd.read_csv("train_processed.csv")
        test_df = pd.read_csv("test_processed.csv")
    except FileNotFoundError:
        print("ERROR: Please upload 'train_processed.csv' and 'test_processed.csv' to Colab first.")
        return

    # Fill NaNs
    df['text_clean'] = df['text_clean'].fillna("")
    test_df['text_clean'] = test_df['text_clean'].fillna("")
    
    # Target Log Transform
    df['label'] = np.log1p(df['score'])
    
    # 80/20 Split (MUST MATCH LOCAL SPLIT RANDOM_STATE)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print(f"Tokenizing with {MODEL_NM}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NM)
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text_clean"], 
            padding=False, 
            truncation=True, 
            max_length=MAX_LEN
        )
    
    ds_train = Dataset.from_pandas(train_df)
    ds_val = Dataset.from_pandas(val_df)
    ds_test = Dataset.from_pandas(test_df)
    
    tok_ds_train = ds_train.map(tokenize_function, batched=True)
    tok_ds_val = ds_val.map(tokenize_function, batched=True)
    tok_ds_test = ds_test.map(tokenize_function, batched=True)
    
    # Cleanup columns
    cols_to_remove = [c for c in tok_ds_train.column_names if c not in ['input_ids', 'attention_mask', 'label']]
    tok_ds_train = tok_ds_train.remove_columns(cols_to_remove)
    tok_ds_val = tok_ds_val.remove_columns(cols_to_remove)
    tok_ds_test = tok_ds_test.remove_columns([c for c in tok_ds_test.column_names if c not in ['input_ids', 'attention_mask']])

    print("Initializing Model...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NM, num_labels=1)
    
    args = TrainingArguments(
        output_dir="deberta_base_checkpoints",
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="mae",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        report_to='none',
        save_total_limit=1
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tok_ds_train,
        eval_dataset=tok_ds_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics
    )
    
    print("Starting Training...")
    trainer.train()
    
    print("Generating Validation Predictions...")
    val_preds = trainer.predict(tok_ds_val).predictions.flatten()
    val_preds_orig = np.expm1(val_preds)
    val_df_save = pd.DataFrame({'id': val_df['id'], 'score_pred': val_preds_orig})
    val_df_save.to_csv("val_deberta.csv", index=False)
    print("Saved val_deberta.csv")

    print("Generating Test Predictions...")
    preds = trainer.predict(tok_ds_test).predictions.flatten()
    preds = np.expm1(preds)
    preds = np.maximum(0, preds)
    submission = pd.DataFrame({'id': test_df['id'], 'score': preds})
    submission.to_csv("submission_deberta.csv", index=False)
    print("Saved submission_deberta.csv")
    
    print("\nDONE! Please download 'val_deberta.csv' and 'submission_deberta.csv'.")

if __name__ == "__main__":
    main()
