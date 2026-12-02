import os
import sys
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding, set_seed
from datasets import Dataset

# Prints at the beginning
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")

cuda_available = torch.cuda.is_available()

print(f"PyTorch version: {torch.__version__}")
print(f"PyTorch CUDA version: {torch.version.cuda}")
print(f"CUDA availability: {cuda_available}")

if not cuda_available:
    raise RuntimeError("CUDA is unavailable. RoBERTa training stopped instead of using CPU.")

device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)

print(f"Transformers version: {transformers.__version__}")
print(f"CUDA device count: {torch.cuda.device_count()}")
print(f"Device being used: {device}")
print(f"GPU: {gpu_name}")

# Configurations
MODEL_NAME = "roberta-base"
TEXT_COLUMN = "text_clean"
NUM_LABELS = 8
MAX_LENGTH = 512
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01
SEED = 42
PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
PER_DEVICE_EVAL_BATCH_SIZE = 2
fp16 = True
print(f"FP16 enabled: {fp16}")

# Reproducibility
set_seed(SEED)

# Dirs
PROJECT_ROOT = Path.cwd()
PROCESSED_DIR = PROJECT_ROOT / "processed"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
MODELS_DIR = PROJECT_ROOT / "models" / "roberta_baseline"
FINAL_MODEL_DIR = MODELS_DIR / "final"
RESULTS_DIR = PROJECT_ROOT / "results" / "roberta_baseline"
PLOTS_DIR = RESULTS_DIR / "plots"
PREDS_DIR = RESULTS_DIR / "predictions"
BERT_RESULTS_DIR = PROJECT_ROOT / "results" / "bert_baseline"

for d in [SCRIPTS_DIR, MODELS_DIR, MODELS_DIR / "checkpoints", FINAL_MODEL_DIR, RESULTS_DIR, PLOTS_DIR, PREDS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Load and validate data
print(f"Baseline input column: {TEXT_COLUMN}")
assert TEXT_COLUMN == "text_clean"
assert TEXT_COLUMN != "text_masked"

train_df = pd.read_parquet(PROCESSED_DIR / "train_clean.parquet")
val_df = pd.read_parquet(PROCESSED_DIR / "validation_clean.parquet")
test_df = pd.read_parquet(PROCESSED_DIR / "test_clean.parquet")

for name, df in zip(
    ["Train", "Validation", "Test"],
    [train_df, val_df, test_df]
):
    assert "text_clean" in df.columns
    assert "label" in df.columns
    assert "source_row_id" in df.columns

    assert df["text_clean"].isna().sum() == 0
    assert (df["text_clean"].str.strip() == "").sum() == 0
    assert df["label"].isin(range(8)).all()

    print(f"{name} size: {len(df)}")

# Label config
LABEL_NAMES = [
    "adhd",
    "anxiety",
    "bipolar",
    "bpd",
    "depression",
    "none",
    "ocd",
    "ptsd"
]

id2label = {i: label for i, label in enumerate(LABEL_NAMES)}
label2id = {label: i for i, label in enumerate(LABEL_NAMES)}

# Convert to HuggingFace datasets
train_hf = Dataset.from_pandas(train_df[["text_clean", "label"]], preserve_index=False)
val_hf = Dataset.from_pandas(val_df[["text_clean", "label"]], preserve_index=False)
test_hf = Dataset.from_pandas(test_df[["text_clean", "label"]], preserve_index=False)

# Tokenization
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

def tokenize(batch):
    return tokenizer(
        batch["text_clean"],
        truncation=True,
        max_length=MAX_LENGTH
    )

train_hf = train_hf.map(tokenize, batched=True)
val_hf = val_hf.map(tokenize, batched=True)
test_hf = test_hf.map(tokenize, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=8,
    id2label=id2label,
    label2id=label2id
)

# Metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='macro', zero_division=0)
    _, _, weighted_f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted', zero_division=0)
    return {
        'accuracy': acc,
        'macro_precision': precision,
        'macro_recall': recall,
        'macro_f1': f1,
        'weighted_f1': weighted_f1
    }

# TrainingArguments
args = TrainingArguments(
    output_dir=str(MODELS_DIR / "checkpoints"),
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=WEIGHT_DECAY,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    save_total_limit=2,
    seed=SEED,
    data_seed=SEED,
    report_to="none",
    fp16=fp16
)

trainer_kwargs = {
    "model": model,
    "args": args,
    "train_dataset": train_hf,
    "eval_dataset": val_hf,
    "data_collator": data_collator,
    "compute_metrics": compute_metrics,
}

try:
    from packaging import version
    if version.parse(transformers.__version__) >= version.parse("4.45.0"):
         trainer_kwargs["processing_class"] = tokenizer
    else:
         trainer_kwargs["tokenizer"] = tokenizer
except:
     trainer_kwargs["tokenizer"] = tokenizer

trainer = Trainer(**trainer_kwargs)

print(f"\nTrainer device: {trainer.args.device}")
if trainer.args.device.type != "cuda":
    raise RuntimeError(f"Trainer is not using CUDA: {trainer.args.device}")

print("\nGPU CHECK PASSED — RoBERTa WILL TRAIN ON GPU\n")

print("=" * 60)
print("EXPERIMENT 2 — RoBERTa BASELINE")
print("=" * 60)
print(f"Model:\n{MODEL_NAME}\n")
print(f"Input:\n{TEXT_COLUMN}\n")
print(f"Max length:\n{MAX_LENGTH}\n")
print(f"Train size:\n{len(train_df)}\n")
print(f"Validation size:\n{len(val_df)}\n")
print(f"Test size:\n{len(test_df)}\n")
print(f"Learning rate:\n{LEARNING_RATE}\n")
print(f"Epochs:\n{NUM_EPOCHS}\n")
print(f"Physical train batch:\n{PER_DEVICE_TRAIN_BATCH_SIZE}\n")
print(f"Gradient accumulation:\n{GRADIENT_ACCUMULATION_STEPS}\n")
print(f"Effective batch:\n{PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}\n")
print(f"Eval batch:\n{PER_DEVICE_EVAL_BATCH_SIZE}\n")
print("Primary metric:\nMacro F1\n")
print(f"Device:\n{device}\n")
print(f"GPU:\n{gpu_name}\n")
print(f"FP16:\n{fp16}\n")
print("=" * 60)

# Train with fallback
start_time = time.time()
actual_train_batch_size = PER_DEVICE_TRAIN_BATCH_SIZE
actual_grad_accum = GRADIENT_ACCUMULATION_STEPS

try:
    trainer.train()
except RuntimeError as e:
    if "CUDA out of memory" in str(e):
        print("CUDA out of memory during training!")
        torch.cuda.empty_cache()
        import gc; gc.collect()
        print("Please manually change PER_DEVICE_TRAIN_BATCH_SIZE to 1 and GRADIENT_ACCUMULATION_STEPS to 16 in the script and rerun from the beginning.")
        sys.exit(1)
    else:
        raise

training_runtime = time.time() - start_time

print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
best_metric = trainer.state.best_metric
print(f"Best validation Macro F1: {best_metric}")
print(f"Training runtime: {training_runtime:.2f} seconds")

# Validation Evaluation
print("Evaluating on Validation Set...")
val_metrics = trainer.evaluate(eval_dataset=val_hf)
with open(RESULTS_DIR / "validation_metrics.json", "w") as f:
    json.dump(val_metrics, f, indent=4)

# Test Evaluation
print("Evaluating on Test Set...")
test_metrics = trainer.evaluate(eval_dataset=test_hf)
with open(RESULTS_DIR / "test_metrics.json", "w") as f:
    json.dump(test_metrics, f, indent=4)

# Predictions on Test Set
print("Generating Predictions for Test Set...")
test_outputs = trainer.predict(test_hf)
logits = test_outputs.predictions
test_preds = np.argmax(logits, axis=-1)

# Softmax for confidence
import scipy.special
probs = scipy.special.softmax(logits, axis=-1)
confidence = np.max(probs, axis=-1)

# Classification Report
print("Classification Report:")
report_dict = classification_report(test_df["label"], test_preds, target_names=LABEL_NAMES, output_dict=True, zero_division=0)
report_str = classification_report(test_df["label"], test_preds, target_names=LABEL_NAMES, zero_division=0)
print(report_str)

report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(RESULTS_DIR / "test_classification_report.csv")

# Confusion Matrix
cm = confusion_matrix(test_df["label"], test_preds, labels=range(8))
cm_df = pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES)
cm_df.to_csv(RESULTS_DIR / "test_confusion_matrix.csv")

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(len(LABEL_NAMES))
plt.xticks(tick_marks, LABEL_NAMES, rotation=45)
plt.yticks(tick_marks, LABEL_NAMES)
plt.ylabel('True label')
plt.xlabel('Predicted label')

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "test_confusion_matrix.png")
plt.close()

# Save test predictions
pred_df = pd.DataFrame({
    "source_row_id": test_df["source_row_id"],
    "true_label_id": test_df["label"],
    "true_label_name": test_df["label"].map(id2label),
    "predicted_label_id": test_preds,
    "predicted_label_name": pd.Series(test_preds).map(id2label),
    "confidence": confidence
})
pred_df.to_csv(PREDS_DIR / "test_predictions.csv", index=False)

# Training History
log_history = trainer.state.log_history
hist_df = pd.DataFrame(log_history)
hist_df.to_csv(RESULTS_DIR / "training_history.csv", index=False)

# Plots
if 'loss' in hist_df.columns and 'step' in hist_df.columns:
    loss_data = hist_df.dropna(subset=['loss'])
    if not loss_data.empty:
        plt.figure(figsize=(8, 6))
        plt.plot(loss_data['step'], loss_data['loss'], label='Training Loss')
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.savefig(PLOTS_DIR / "training_loss.png")
        plt.close()

if 'eval_macro_f1' in hist_df.columns and 'epoch' in hist_df.columns:
    val_data = hist_df.dropna(subset=["eval_macro_f1", "epoch"])

    val_data = val_data[
        val_data["epoch"].isin([1.0, 2.0, 3.0])
    ].drop_duplicates(
        subset=["epoch"],
        keep="first"
    )

    val_data = val_data.sort_values("epoch")
        
    if not val_data.empty:
        plt.figure(figsize=(8, 6))
        plt.plot(val_data['epoch'], val_data['eval_macro_f1'], label='Validation Macro F1', marker='o')
        plt.xticks(val_data['epoch'], [f"Epoch {int(e)}" for e in val_data['epoch']])
        plt.xlabel('Epoch')
        plt.ylabel('Macro F1')
        plt.title('Validation Macro F1')
        plt.legend()
        plt.savefig(PLOTS_DIR / "validation_macro_f1.png")
        plt.close()
    else:
        print("Not enough evaluation points to plot validation_macro_f1.png")
else:
    print("eval_macro_f1 not found in history, skipping plot.")

# Save final model
trainer.save_model(str(FINAL_MODEL_DIR))
tokenizer.save_pretrained(str(FINAL_MODEL_DIR))

# Experiment Config
experiment_config = {
    "model_name": MODEL_NAME,
    "text_column": TEXT_COLUMN,
    "num_labels": NUM_LABELS,
    "label_mapping": id2label,
    "max_length": MAX_LENGTH,
    "learning_rate": LEARNING_RATE,
    "epochs": NUM_EPOCHS,
    "weight_decay": WEIGHT_DECAY,
    "seed": SEED,
    "physical_train_batch_size": actual_train_batch_size,
    "gradient_accumulation_steps": actual_grad_accum,
    "effective_train_batch_size": actual_train_batch_size * actual_grad_accum,
    "eval_batch_size": trainer.args.per_device_eval_batch_size,
    "device": str(device),
    "cuda_available": cuda_available,
    "gpu_name": gpu_name,
    "fp16": fp16,
    "train_size": len(train_df),
    "validation_size": len(val_df),
    "test_size": len(test_df),
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "best_validation_macro_f1": best_metric,
    "training_runtime": training_runtime
}

with open(RESULTS_DIR / "experiment_config.json", "w") as f:
    json.dump(experiment_config, f, indent=4)

# Mid-Sem BERT vs RoBERTa Comparison
bert_test_metrics_path = BERT_RESULTS_DIR / "test_metrics.json"
bert_val_metrics_path = BERT_RESULTS_DIR / "validation_metrics.json"

bert_val_acc = "N/A"
bert_val_f1 = "N/A"
bert_test_acc = "N/A"
bert_test_f1 = "N/A"
bert_test_prec = "N/A"
bert_test_rec = "N/A"
bert_test_wf1 = "N/A"

if bert_test_metrics_path.exists() and bert_val_metrics_path.exists():
    with open(bert_val_metrics_path, "r") as f:
        bert_val = json.load(f)
        bert_val_acc = bert_val.get("eval_accuracy", "N/A")
        bert_val_f1 = bert_val.get("eval_macro_f1", "N/A")
        
    with open(bert_test_metrics_path, "r") as f:
        bert_test = json.load(f)
        bert_test_acc = bert_test.get("eval_accuracy", "N/A")
        bert_test_f1 = bert_test.get("eval_macro_f1", "N/A")
        bert_test_prec = bert_test.get("eval_macro_precision", "N/A")
        bert_test_rec = bert_test.get("eval_macro_recall", "N/A")
        bert_test_wf1 = bert_test.get("eval_weighted_f1", "N/A")

comparison_data = [
    {
        "model": "BERT",
        "validation_accuracy": bert_val_acc,
        "validation_macro_f1": bert_val_f1,
        "test_accuracy": bert_test_acc,
        "test_macro_f1": bert_test_f1,
        "test_macro_precision": bert_test_prec,
        "test_macro_recall": bert_test_rec,
        "test_weighted_f1": bert_test_wf1
    },
    {
        "model": "RoBERTa",
        "validation_accuracy": val_metrics.get("eval_accuracy", "N/A"),
        "validation_macro_f1": val_metrics.get("eval_macro_f1", "N/A"),
        "test_accuracy": test_metrics.get("eval_accuracy", "N/A"),
        "test_macro_f1": test_metrics.get("eval_macro_f1", "N/A"),
        "test_macro_precision": test_metrics.get("eval_macro_precision", "N/A"),
        "test_macro_recall": test_metrics.get("eval_macro_recall", "N/A"),
        "test_weighted_f1": test_metrics.get("eval_weighted_f1", "N/A")
    }
]

comp_df = pd.DataFrame(comparison_data)
comp_df.to_csv(PROJECT_ROOT / "results" / "midsem_model_comparison.csv", index=False)

# Final Terminal Summary
print("=" * 60)
print("EXPERIMENT 2 — RoBERTa BASELINE COMPLETE")
print("=" * 60)
print(f"MODEL\n{MODEL_NAME}\n")
print(f"INPUT\n{TEXT_COLUMN}\n")
print(f"DEVICE\n{device}\n")
print(f"GPU\n{gpu_name if gpu_name else 'N/A'}\n")
print(f"TRAIN SIZE\n{len(train_df)}\n")
print(f"VALIDATION SIZE\n{len(val_df)}\n")
print(f"TEST SIZE\n{len(test_df)}\n")

print("BEST VALIDATION RESULTS\n")
print(f"Accuracy: {val_metrics.get('eval_accuracy', 'N/A'):.4f}")
print(f"Macro Precision: {val_metrics.get('eval_macro_precision', 'N/A'):.4f}")
print(f"Macro Recall: {val_metrics.get('eval_macro_recall', 'N/A'):.4f}")
print(f"Macro F1: {val_metrics.get('eval_macro_f1', 'N/A'):.4f}")
print(f"Weighted F1: {val_metrics.get('eval_weighted_f1', 'N/A'):.4f}\n")

print("FINAL TEST RESULTS\n")
print(f"Accuracy: {test_metrics.get('eval_accuracy', 'N/A'):.4f}")
print(f"Macro Precision: {test_metrics.get('eval_macro_precision', 'N/A'):.4f}")
print(f"Macro Recall: {test_metrics.get('eval_macro_recall', 'N/A'):.4f}")
print(f"Macro F1: {test_metrics.get('eval_macro_f1', 'N/A'):.4f}")
print(f"Weighted F1: {test_metrics.get('eval_weighted_f1', 'N/A'):.4f}\n")

print("PER-CLASS TEST F1\n")
for label_name in LABEL_NAMES:
    if label_name in report_dict:
        print(f"{label_name.capitalize()}: {report_dict[label_name]['f1-score']:.4f}")

print("\n" + "=" * 60)
print("MID-SEM MODEL COMPARISON")
print("=" * 60)

print(f"\nBERT")
print(f"Test Accuracy: {bert_test_acc if isinstance(bert_test_acc, str) else f'{bert_test_acc:.4f}'}")
print(f"Test Macro F1: {bert_test_f1 if isinstance(bert_test_f1, str) else f'{bert_test_f1:.4f}'}")

roberta_test_acc = test_metrics.get('eval_accuracy', 'N/A')
roberta_test_f1 = test_metrics.get('eval_macro_f1', 'N/A')
print(f"\nRoBERTa")
print(f"Test Accuracy: {roberta_test_acc if isinstance(roberta_test_acc, str) else f'{roberta_test_acc:.4f}'}")
print(f"Test Macro F1: {roberta_test_f1 if isinstance(roberta_test_f1, str) else f'{roberta_test_f1:.4f}'}")

if not isinstance(bert_test_f1, str) and not isinstance(roberta_test_f1, str):
    diff = roberta_test_f1 - bert_test_f1
    print(f"\nDifference in Macro F1:\n{diff:+.4f}")
    if diff > 0:
        print("\nRoBERTa performed better than BERT.")
    elif diff < 0:
        print("\nBERT performed better than RoBERTa.")
    else:
        print("\nBoth models performed equally well.")
else:
    print("\nDifference in Macro F1:\nN/A (Missing BERT metrics)")

print("\n" + "=" * 60)
