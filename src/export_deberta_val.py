
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
from datasets import Dataset
import os

os.environ["WANDB_DISABLED"] = "true"

def main():
    MODEL_NM = 'microsoft/deberta-v3-small'
    CHECKPOINT_DIR = 'deberta_checkpoints'
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    
    # Find the latest/best checkpoint folder
    checkpoints = [d for d in os.listdir(CHECKPOINT_DIR) if d.startswith('checkpoint-')]
    if not checkpoints:
        print("No checkpoints found.")
        return
    best_ckpt = os.path.join(CHECKPOINT_DIR, sorted(checkpoints, key=lambda x: int(x.split('-')[1]))[-1])
    print(f"Loading best checkpoint: {best_ckpt}")

    df = pd.read_csv(TRAIN_PATH)
    df['text_clean'] = df['text_clean'].fillna("")
    df['label'] = np.log1p(df['score'])
    
    _, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    tokenizer = AutoTokenizer.from_pretrained(best_ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(best_ckpt)
    
    def tokenize_function(examples):
        return tokenizer(examples["text_clean"], truncation=True, max_length=384)
    
    ds_val = Dataset.from_pandas(val_df)
    tok_ds_val = ds_val.map(tokenize_function, batched=True)
    
    args = TrainingArguments(output_dir="temp", fp16=torch.cuda.is_available(), per_device_eval_batch_size=32)
    trainer = Trainer(model=model, args=args, data_collator=DataCollatorWithPadding(tokenizer=tokenizer))
    
    print("Predicting on Validation Set...")
    val_preds = trainer.predict(tok_ds_val).predictions.flatten()
    val_preds_orig = np.expm1(val_preds)
    
    val_df_save = pd.DataFrame({'id': val_df['id'], 'score_pred': val_preds_orig, 'score_true': val_df['score']})
    VAL_PATH = os.path.join(DATA_DIR, 'val_deberta.csv')
    val_df_save.to_csv(VAL_PATH, index=False)
    print(f"Saved validation predictions to {VAL_PATH}")

if __name__ == "__main__":
    main()
