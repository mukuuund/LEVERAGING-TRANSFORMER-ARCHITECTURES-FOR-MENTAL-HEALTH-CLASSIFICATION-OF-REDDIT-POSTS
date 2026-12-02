
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
import transformers

from datasets import Dataset

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SCRIPT_VERSION = "OPT-125M-FP32-AMP-FIX-v3"

MODEL_NAME = "facebook/opt-125m"
TEXT_COLUMN = "text_clean"

LABEL_NAMES = [
    "adhd",
    "anxiety",
    "bipolar",
    "bpd",
    "depression",
    "none",
    "ocd",
    "ptsd",
]

NUM_LABELS = len(LABEL_NAMES)

MAX_LENGTH = 512
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01
SEED = 42

# RTX 3050 4GB configuration.
# Effective batch size remains 16.

TRAIN_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16
EVAL_BATCH_SIZE = 1

USE_FP16_AMP = True


# ============================================================
# 2. PROJECT DIRECTORIES
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "processed"

MODEL_DIR = (
    ROOT / "models" / "opt_125m_baseline"
)

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
FINAL_DIR = MODEL_DIR / "final"

RESULTS_DIR = (
    ROOT / "results" / "opt_125m_baseline"
)

PLOTS_DIR = RESULTS_DIR / "plots"

PREDICTIONS_DIR = RESULTS_DIR / "predictions"

for directory in [
    CHECKPOINT_DIR,
    FINAL_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    PREDICTIONS_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 3. ENVIRONMENT AND GPU CHECK
# ============================================================

print("=" * 64)
print(SCRIPT_VERSION)
print("=" * 64)

print("Running script:", Path(__file__).resolve())
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA GPU not available. "
        "Verify your CUDA-enabled PyTorch environment."
    )

GPU_NAME = torch.cuda.get_device_name(0)

print("CUDA GPU:", GPU_NAME)
print("CUDA availability:", torch.cuda.is_available())

set_seed(SEED)


# ============================================================
# 4. LABEL CONFIGURATION
# ============================================================

id2label = {
    i: name
    for i, name in enumerate(LABEL_NAMES)
}

label2id = {
    name: i
    for i, name in id2label.items()
}


# ============================================================
# 5. LOAD AND VALIDATE DATASETS
# ============================================================

def read_split(filename, title):

    path = PROCESSED_DIR / filename

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing {title} split: {path}"
        )

    frame = pd.read_parquet(path)

    required = {
        TEXT_COLUMN,
        "label",
        "source_row_id"
    }

    missing = required.difference(frame.columns)

    if missing:

        raise ValueError(
            f"{title} missing columns: {sorted(missing)}"
        )

    valid_text = frame[TEXT_COLUMN].map(
        lambda x: isinstance(x, str) and bool(x.strip())
    )

    if not valid_text.all():

        raise ValueError(
            f"{title} contains null or blank text."
        )

    if not frame["label"].isin(
        range(NUM_LABELS)
    ).all():

        raise ValueError(
            f"{title} labels must be integers 0 to 7."
        )

    frame = frame.copy()

    frame["label"] = frame["label"].astype(
        "int64"
    )

    print(f"{title}: {len(frame):,} rows")

    return frame


train_df = read_split(
    "train_clean.parquet",
    "Train"
)

val_df = read_split(
    "validation_clean.parquet",
    "Validation"
)

test_df = read_split(
    "test_clean.parquet",
    "Test"
)


# ============================================================
# 6. OPT TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

# Preserve OPT's pretrained pad token.
# <pad> = ID 1
# </s>  = ID 2

if tokenizer.pad_token_id is None:

    raise RuntimeError(
        "Unexpected OPT tokenizer without pad token."
    )

tokenizer.padding_side = "right"

print(
    "Padding token:",
    tokenizer.pad_token,
    tokenizer.pad_token_id
)

print(
    "EOS token:",
    tokenizer.eos_token,
    tokenizer.eos_token_id
)


# ============================================================
# 7. TOKENIZE DATASETS
# ============================================================

def prepare_dataset(frame):

    ds = Dataset.from_pandas(
        frame[[TEXT_COLUMN, "label"]],
        preserve_index=False
    )

    ds = ds.map(
        lambda batch: tokenizer(
            batch[TEXT_COLUMN],
            max_length=MAX_LENGTH,
            truncation=True
        ),
        batched=True,
        remove_columns=[TEXT_COLUMN]
    )

    return ds


train_ds = prepare_dataset(train_df)

val_ds = prepare_dataset(val_df)

test_ds = prepare_dataset(test_df)


collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ============================================================
# 8. LOAD OPT-125M MODEL
# FIX: FP32 WEIGHTS + FP16 AUTOMATIC MIXED PRECISION
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
    dtype=torch.float32
)

# Critical fix:
# Keep all trainable parameters in FP32.
# Do NOT use model.half() with Trainer(fp16=True).

model = model.float()

model.config.pad_token_id = tokenizer.pad_token_id

model.config.problem_type = (
    "single_label_classification"
)

# Disable KV cache during training.
model.config.use_cache = False


# ============================================================
# 9. VERIFY MODEL PARAMETERS
# ============================================================

bad_dtypes = [
    (name, str(param.dtype))
    for name, param in model.named_parameters()
    if (
        param.requires_grad
        and param.dtype != torch.float32
    )
]

if bad_dtypes:

    raise RuntimeError(
        f"Trainable weights are not FP32: "
        f"{bad_dtypes[:5]}"
    )

num_parameters = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

if trainable_parameters != num_parameters:

    raise RuntimeError(
        "Some parameters are frozen. "
        "Full fine-tuning requires all parameters."
    )

assert model.config.num_labels == NUM_LABELS

print("Model:", model.__class__.__name__)

print(
    "Parameter dtype:",
    next(model.parameters()).dtype
)

print(
    "Total parameters:",
    f"{num_parameters:,}"
)

print(
    "Trainable parameters:",
    f"{trainable_parameters:,}"
)

print("FP32 parameter check: PASSED")


# ============================================================
# 10. VERIFY CLASSIFICATION OUTPUT
# ============================================================

model.eval()

with torch.inference_mode():

    example = tokenizer(
        [
            "Example one",
            "A longer example two"
        ],
        return_tensors="pt",
        padding=True
    )

    example_logits = model(
        **example
    ).logits


if tuple(example_logits.shape) != (
    2,
    NUM_LABELS
):

    raise RuntimeError(
        f"Expected logits (2, {NUM_LABELS}), "
        f"got {tuple(example_logits.shape)}"
    )

print(
    "Classification logits shape:",
    tuple(example_logits.shape)
)

del example_logits
del example

model.train()


# ============================================================
# 11. METRICS
# ============================================================

def compute_metrics(eval_prediction):

    logits = eval_prediction.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    true = eval_prediction.label_ids

    pred = np.argmax(
        logits,
        axis=-1
    )

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            true,
            pred,
            labels=list(range(NUM_LABELS)),
            average="macro",
            zero_division=0
        )
    )

    weighted_f1 = precision_recall_fscore_support(
        true,
        pred,
        labels=list(range(NUM_LABELS)),
        average="weighted",
        zero_division=0
    )[2]

    return {
        "accuracy": float(
            accuracy_score(true, pred)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1)
    }


# ============================================================
# 12. TRAINING ARGUMENTS
# ============================================================

args = TrainingArguments(

    output_dir=str(CHECKPOINT_DIR),

    learning_rate=LEARNING_RATE,

    per_device_train_batch_size=TRAIN_BATCH_SIZE,

    gradient_accumulation_steps=GRAD_ACCUM_STEPS,

    per_device_eval_batch_size=EVAL_BATCH_SIZE,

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

    # Use FP16 autocasting.
    # Trainable weights remain FP32.
    fp16=USE_FP16_AMP,

    bf16=False,

    # Memory saving for RTX 3050 4GB.
    gradient_checkpointing=True,

    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },

    eval_accumulation_steps=8,

    optim="adamw_torch",

    remove_unused_columns=True
)


# ============================================================
# 13. CREATE TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=args,

    train_dataset=train_ds,

    eval_dataset=val_ds,

    data_collator=collator,

    compute_metrics=compute_metrics,

    processing_class=tokenizer
)

if trainer.args.device.type != "cuda":

    raise RuntimeError(
        f"Trainer is not using CUDA: "
        f"{trainer.args.device}"
    )


# Verify FP32 before training starts.

if any(
    p.requires_grad and p.dtype != torch.float32
    for p in trainer.model.parameters()
):

    raise RuntimeError(
        "Unsafe FP16 trainable weights found "
        "immediately before training."
    )


print("\nTRAINING CONFIGURATION")

print("Device:", trainer.args.device)

print("Physical batch:", TRAIN_BATCH_SIZE)

print(
    "Gradient accumulation:",
    GRAD_ACCUM_STEPS
)

print(
    "Effective batch:",
    TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS
)

print("Maximum sequence length:", MAX_LENGTH)

print("Learning rate:", LEARNING_RATE)

print("Epochs:", NUM_EPOCHS)

print("FP16 AMP:", USE_FP16_AMP)

print("Gradient checkpointing: enabled")

print("FP32 AMP safety check: PASSED")


# ============================================================
# 14. TRAIN MODEL
# ============================================================

print("\n" + "=" * 64)

print("STARTING OPT-125M TRAINING")

print("=" * 64)


start = time.perf_counter()

try:

    trainer.train()

except RuntimeError as exc:

    if "out of memory" in str(exc).lower():

        raise RuntimeError(
            "CUDA OUT OF MEMORY on 4GB GPU. "
            "Close GPU programs and rerun. "
            "If necessary, set MAX_LENGTH=256, "
            "but document this change because it "
            "affects comparison with BERT/RoBERTa."
        ) from exc

    raise


runtime = time.perf_counter() - start

best_checkpoint = (
    trainer.state.best_model_checkpoint
)

best_val_f1 = trainer.state.best_metric

print("Training completed.")

print(
    "Best validation Macro F1:",
    best_val_f1
)

print(
    "Training time:",
    runtime
)


# ============================================================
# 15. JSON HELPER
# ============================================================

def write_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            default=lambda x: (
                x.item()
                if isinstance(x, np.generic)
                else str(x)
            )
        )


# ============================================================
# 16. VALIDATION AND TEST EVALUATION
# ============================================================

print("\nEvaluating validation set...")

val_metrics = trainer.evaluate(
    eval_dataset=val_ds
)

print("\nEvaluating test set...")

test_metrics = trainer.evaluate(
    eval_dataset=test_ds
)


write_json(
    RESULTS_DIR / "validation_metrics.json",
    val_metrics
)

write_json(
    RESULTS_DIR / "test_metrics.json",
    test_metrics
)


# ============================================================
# 17. TEST PREDICTIONS
# ============================================================

predict_output = trainer.predict(test_ds)

logits = predict_output.predictions

if isinstance(logits, tuple):
    logits = logits[0]


logits = np.asarray(
    logits,
    dtype=np.float64
)

# Stable softmax calculation.

logits -= np.max(
    logits,
    axis=-1,
    keepdims=True
)

probs = np.exp(logits)

probs /= probs.sum(
    axis=-1,
    keepdims=True
)

test_preds = np.argmax(
    probs,
    axis=-1
)

confidence = np.max(
    probs,
    axis=-1
)


# ============================================================
# 18. CLASSIFICATION REPORT
# ============================================================

report = classification_report(

    test_df["label"].to_numpy(),

    test_preds,

    labels=list(range(NUM_LABELS)),

    target_names=LABEL_NAMES,

    output_dict=True,

    zero_division=0
)


print("\nTEST CLASSIFICATION REPORT")

print(
    classification_report(
        test_df["label"].to_numpy(),
        test_preds,
        labels=list(range(NUM_LABELS)),
        target_names=LABEL_NAMES,
        zero_division=0
    )
)


pd.DataFrame(report).T.to_csv(
    RESULTS_DIR / "test_classification_report.csv"
)


# ============================================================
# 19. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    test_df["label"].to_numpy(),

    test_preds,

    labels=list(range(NUM_LABELS))
)


pd.DataFrame(
    cm,
    index=LABEL_NAMES,
    columns=LABEL_NAMES
).to_csv(
    RESULTS_DIR / "test_confusion_matrix.csv"
)


fig, ax = plt.subplots(
    figsize=(10, 8)
)

heatmap = ax.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

fig.colorbar(
    heatmap,
    ax=ax
)

ax.set_xticks(
    range(NUM_LABELS),
    LABEL_NAMES,
    rotation=45,
    ha="right"
)

ax.set_yticks(
    range(NUM_LABELS),
    LABEL_NAMES
)

ax.set_xlabel("Predicted label")

ax.set_ylabel("True label")

ax.set_title(
    "OPT-125M Test Confusion Matrix"
)

threshold = cm.max() / 2

for i in range(NUM_LABELS):

    for j in range(NUM_LABELS):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i, j] > threshold
                else "black"
            )
        )


fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "test_confusion_matrix.png",
    dpi=160
)

plt.close(fig)


# ============================================================
# 20. SAVE TEST PREDICTIONS
# ============================================================

pred_df = pd.DataFrame({

    "source_row_id":
        test_df["source_row_id"].to_numpy(),

    "true_label_id":
        test_df["label"].to_numpy(),

    "true_label_name":
        test_df["label"].map(id2label).to_numpy(),

    "predicted_label_id":
        test_preds,

    "predicted_label_name":
        [id2label[int(i)] for i in test_preds],

    "confidence":
        confidence
})


pred_df.to_csv(
    PREDICTIONS_DIR / "test_predictions.csv",
    index=False
)


# ============================================================
# 21. TRAINING HISTORY
# ============================================================

history = pd.DataFrame(
    trainer.state.log_history
)

history.to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)


# ============================================================
# 22. TRAINING PLOTS
# ============================================================

def plot_history(
    key,
    xkey,
    filename,
    title,
    ylabel
):

    if key not in history.columns:
        return

    if xkey not in history.columns:
        return

    frame = history.dropna(
        subset=[key, xkey]
    ).sort_values(xkey)

    if frame.empty:
        return


    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        frame[xkey],
        frame[key],
        marker=(
            "o"
            if key.startswith("eval_")
            else None
        )
    )

    ax.set_xlabel(xkey.title())

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / filename,
        dpi=160
    )

    plt.close(fig)


plot_history(
    "loss",
    "step",
    "training_loss.png",
    "OPT-125M Training Loss",
    "Loss"
)


plot_history(
    "eval_macro_f1",
    "epoch",
    "validation_macro_f1.png",
    "OPT-125M Validation Macro F1",
    "Macro F1"
)


# ============================================================
# 23. SAVE FINAL MODEL
# ============================================================

trainer.save_model(
    str(FINAL_DIR)
)

tokenizer.save_pretrained(
    str(FINAL_DIR)
)


# ============================================================
# 24. EXPERIMENT CONFIGURATION
# ============================================================

write_json(
    RESULTS_DIR / "experiment_config.json",
    {

        "script_version": SCRIPT_VERSION,

        "model_name": MODEL_NAME,

        "architecture":
            "decoder-only causal transformer",

        "text_column": TEXT_COLUMN,

        "num_labels": NUM_LABELS,

        "label_mapping": id2label,

        "max_length": MAX_LENGTH,

        "learning_rate": LEARNING_RATE,

        "epochs": NUM_EPOCHS,

        "weight_decay": WEIGHT_DECAY,

        "seed": SEED,

        "physical_train_batch_size":
            TRAIN_BATCH_SIZE,

        "gradient_accumulation_steps":
            GRAD_ACCUM_STEPS,

        "effective_train_batch_size":
            TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS,

        "eval_batch_size":
            EVAL_BATCH_SIZE,

        "fp16_amp":
            USE_FP16_AMP,

        "trainable_weights_dtype":
            "float32",

        "gradient_checkpointing":
            True,

        "optimizer":
            "adamw_torch",

        "gpu_name":
            GPU_NAME,

        "pytorch_version":
            torch.__version__,

        "transformers_version":
            transformers.__version__,

        "train_size":
            len(train_df),

        "validation_size":
            len(val_df),

        "test_size":
            len(test_df),

        "best_checkpoint":
            best_checkpoint,

        "best_validation_macro_f1":
            best_val_f1,

        "training_runtime_seconds":
            runtime
    }
)


# ============================================================
# 25. BERT VS ROBERTA VS OPT COMPARISON
# ============================================================

def read_baseline_row(name, folder):

    row = {
        "model": name
    }

    for split, filename in [

        ("validation", "validation_metrics.json"),

        ("test", "test_metrics.json")

    ]:

        path = (
            ROOT
            / "results"
            / folder
            / filename
        )

        if path.exists():

            with open(
                path,
                encoding="utf-8"
            ) as f:

                metrics = json.load(f)

        else:

            metrics = {}


        for metric in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1"
        ]:

            row[f"{split}_{metric}"] = (
                metrics.get(
                    f"eval_{metric}",
                    np.nan
                )
            )

    return row


comparison = pd.DataFrame([

    read_baseline_row(
        "BERT",
        "bert_baseline"
    ),

    read_baseline_row(
        "RoBERTa",
        "roberta_baseline"
    ),

    read_baseline_row(
        "OPT-125M",
        "opt_125m_baseline"
    )
])


comparison.to_csv(
    ROOT / "results" / "three_model_comparison.csv",
    index=False
)


# ============================================================
# 26. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 64)

print("OPT-125M TRAINING COMPLETE")

print("=" * 64)

print("Best checkpoint:", best_checkpoint)

print(
    "Training time (seconds):",
    round(runtime, 2)
)


for title, metrics in [

    ("VALIDATION", val_metrics),

    ("TEST", test_metrics)

]:

    print(f"\n{title} METRICS")

    for name in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]:

        value = metrics.get(
            f"eval_{name}",
            float("nan")
        )

        print(
            f"{name}: {value:.4f}"
        )


print("\nPER-CLASS TEST F1")

for name in LABEL_NAMES:

    print(
        f"{name}: "
        f"{report[name]['f1-score']:.4f}"
    )


print("\nTHREE-MODEL COMPARISON")

print(
    comparison[[
        "model",
        "validation_macro_f1",
        "test_accuracy",
        "test_macro_f1"
    ]].to_string(index=False)
)


print("\nSaved model:", FINAL_DIR)

print("Saved metrics:", RESULTS_DIR)

print("\nMODEL TRAINING COMPLETE")
