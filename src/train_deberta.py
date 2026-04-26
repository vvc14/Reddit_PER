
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
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from datasets import Dataset
import os

os.environ["WANDB_DISABLED"] = "true"

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.expm1(predictions.flatten())
    labels = np.expm1(labels.flatten())
    mae = mean_absolute_error(labels, predictions)
    return {"mae": mae}

def main():
    # MODEL_NM = 'microsoft/deberta-v3-small'
    
    # Check for existing checkpoints to continue training
    CHECKPOINT_DIR = "deberta_checkpoints"
    MODEL_NM = 'microsoft/deberta-v3-small'
    
    if os.path.exists(CHECKPOINT_DIR):
        checkpoints = [d for d in os.listdir(CHECKPOINT_DIR) if d.startswith('checkpoint-')]
        if len(checkpoints) > 0:
            # Sort by step number
            checkpoints.sort(key=lambda x: int(x.split('-')[1]))
            latest_checkpoint = os.path.join(CHECKPOINT_DIR, checkpoints[-1])
            print(f"Found existing checkpoint. Resuming from: {latest_checkpoint}")
            MODEL_NM = latest_checkpoint
    
    print(f"Using Model: {MODEL_NM}")
    MAX_LEN = 384     # Reduced from 512 for speed
    BATCH_SIZE = 16   # Increased from 8
    LR = 2e-5
    EPOCHS = 2        # Reduced from 3
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    TEST_PATH = os.path.join(DATA_DIR, 'test_processed.csv')
    
    print(f"Loading data from {TRAIN_PATH}...")
    df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    
    # Fill NaNs
    df['text_clean'] = df['text_clean'].fillna("")
    test_df['text_clean'] = test_df['text_clean'].fillna("")
    
    # Target Log Transform
    df['label'] = np.log1p(df['score'])
    
    # 80/20 Split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print("Tokenizing...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NM)
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text_clean"], 
            padding=False, 
            truncation=True, 
            max_length=MAX_LEN
        )
    
    # Create HF Datasets
    ds_train = Dataset.from_pandas(train_df)
    ds_val = Dataset.from_pandas(val_df)
    ds_test = Dataset.from_pandas(test_df)
    
    tok_ds_train = ds_train.map(tokenize_function, batched=True)
    tok_ds_val = ds_val.map(tokenize_function, batched=True)
    tok_ds_test = ds_test.map(tokenize_function, batched=True)
    
    # Remove unused columns
    cols_to_remove = [c for c in tok_ds_train.column_names if c not in ['input_ids', 'attention_mask', 'label']]
    tok_ds_train = tok_ds_train.remove_columns(cols_to_remove)
    tok_ds_val = tok_ds_val.remove_columns(cols_to_remove)
    # Test ds doesn't have label, but that's fine for prediction
    tok_ds_test = tok_ds_test.remove_columns([c for c in tok_ds_test.column_names if c not in ['input_ids', 'attention_mask']])

    print("Initializing Model...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NM, num_labels=1)
    
    args = TrainingArguments(
        output_dir="deberta_checkpoints",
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
        report_to='none'
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tok_ds_train,
        eval_dataset=tok_ds_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)] # Stop if no improvement for 3 eval steps
    )
    
    print("Training...")
    trainer.train()
    
    print("Evaluating Best Model...")
    metrics = trainer.evaluate()
    print(f"Final Validation MAE: {metrics['eval_mae']:.4f}")
    
    print("Generating Validation Predictions...")
    val_preds = trainer.predict(tok_ds_val).predictions.flatten()
    val_preds_orig = np.expm1(val_preds)
    
    val_df_save = pd.DataFrame({'id': val_df['id'], 'score_pred': val_preds_orig, 'score_true': val_df['score']})
    VAL_PATH = os.path.join(DATA_DIR, 'val_deberta.csv')
    val_df_save.to_csv(VAL_PATH, index=False)
    print(f"Saved validation predictions to {VAL_PATH}")

    print("Generating Test Predictions...")
    preds = trainer.predict(tok_ds_test).predictions.flatten()
    preds = np.expm1(preds)
    preds = np.maximum(0, preds) # Clip negatives
    
    submission = pd.DataFrame({'id': test_df['id'], 'score': preds})
    SUB_PATH = os.path.join(DATA_DIR, 'submission_deberta.csv')
    submission.to_csv(SUB_PATH, index=False)
    print(f"Saved submission to {SUB_PATH}")

if __name__ == "__main__":
    main()
