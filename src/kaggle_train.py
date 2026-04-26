
# ==========================================
# TRAINING SCRIPT FOR KAGGLE (2x T4 GPU)
# ==========================================

# 1. USAGE
# Upload train_processed.csv and test_processed.csv to Kaggle Dataset
# Copy this code into a Kaggle Notebook cell
# Enable Accelerator: GPU T4 x2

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

# CONFIG FOR 2x T4 (32GB VRAM Total)
# T4 has 16GB per GPU. DeBERTa Base is ~400MB.
# We can fit a massive batch size.
MODEL_NM = 'microsoft/deberta-v3-base'
MAX_LEN = 512      
BATCH_SIZE = 16    # Per device! Total = 32. T4 can handle 16 with fp16 easily.
LR = 2e-5
EPOCHS = 2         # User requested 2 epochs
WANDB_DISABLED = True

os.environ["WANDB_DISABLED"] = "true"

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.expm1(predictions.flatten())
    labels = np.expm1(labels.flatten())
    mae = mean_absolute_error(labels, predictions)
    return {"mae": mae}

def main():
    print("Looking for data...")
    # Updated with user-provided paths
    TRAIN_PATH = "/kaggle/input/reddit-data/train_processed.csv"
    TEST_PATH = "/kaggle/input/reddit-data/test_processed.csv"
    
    if not os.path.exists(TRAIN_PATH):
        # Fallback to current directory for local testing
        if os.path.exists("train_processed.csv"):
            TRAIN_PATH = "train_processed.csv"
            TEST_PATH = "test_processed.csv"
        else:
            print(f"ERROR: Data not found at {TRAIN_PATH}")
            return

    # Load Data
    df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Fill NaNs
    df['text_clean'] = df['text_clean'].fillna("")
    test_df['text_clean'] = test_df['text_clean'].fillna("")
    
    # Target Log Transform
    df['label'] = np.log1p(df['score'])
    
    # 80/20 Split (CRITICAL: MUST MATCH LOCAL RANDOM STATE 42)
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
    
    # HF Trainer handles multi-GPU automatically if detected
    n_gpu = torch.cuda.device_count()
    print(f"Detected {n_gpu} GPUs. Training will distribute automatically.")

    # OOM FIX:
    # 1. Reduce Batch Size: 16 -> 8
    # 2. Add Gradient Accumulation: 2 steps (Effective Batch = 8 * 2GPUs * 2Steps = 32)
    # 3. Enable Gradient Checkpointing (Saves huge VRAM at cost of small speed)
    
    args = TrainingArguments(
        output_dir="deberta_base_kaggle",
        learning_rate=LR,
        # DDP ERROR FIX:
        # Gradient Checkpointing can cause "backward through graph a second time" in DDP
        # We will TURN IT OFF for now and rely on small batch size (8) to fit.
        # If OOM happens again, we will re-enable it with `ddp_find_unused_parameters=False` STRICT.
        
        per_device_train_batch_size=8,          
        per_device_eval_batch_size=16,          
        gradient_accumulation_steps=2,          
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="mae",
        greater_is_better=False,
        fp16=True, 
        report_to='none',
        save_total_limit=1,
        dataloader_num_workers=4,
        gradient_checkpointing=False,            # DISABLED TO FIX RUNTIME ERROR
        ddp_find_unused_parameters=None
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
    val_df_save.to_csv("val_deberta.csv", index=False) # Important for Local Tuning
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
