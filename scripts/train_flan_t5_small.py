
"""
FLAN-T5-Small: 8-class mental-health text classification.

Commands:
  python scripts/train_flan_t5_small.py --smoke-test-only
  python scripts/train_flan_t5_small.py
  python scripts/train_flan_t5_small.py --resume
  python scripts/train_flan_t5_small.py --mode test
"""

import argparse
import gc
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm.auto import tqdm

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_ID = "google/flan-t5-small"

DATA_DIR = ROOT / "processed"

CKPT_DIR = (
    ROOT / "models/flan_t5_small_baseline/checkpoints"
)

BEST_DIR = (
    ROOT / "models/flan_t5_small_baseline/final"
)

OUT_DIR = (
    ROOT / "results/flan_t5_small_baseline"
)

T5_OUT = (
    ROOT / "results/t5_small_baseline"
)

LABELS = [
    "adhd",
    "anxiety",
    "bipolar",
    "bpd",
    "depression",
    "none",
    "ocd",
    "ptsd",
]

ID_TO_LABEL = dict(enumerate(LABELS))

LABEL_TO_ID = {
    name: index
    for index, name in ID_TO_LABEL.items()
}

PROMPT = (
    "Classify the following mental health text into "
    "exactly one category: adhd, anxiety, bipolar, bpd, "
    "depression, none, ocd, ptsd. "
    "Return only the category name. Text: "
)

MAX_INPUT = 128
MAX_TARGET = 16


# ============================================================
# JSON UTILITIES
# ============================================================

def save_json(path, data):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            default=lambda x: (
                x.item()
                if isinstance(x, np.generic)
                else str(x)
            ),
        )


# ============================================================
# DATASET
# ============================================================

def read_split(split):
    path = DATA_DIR / f"{split}_clean.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path).copy()

    required = {"text_clean", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing required columns in {path}"
        )

    valid_text = df.text_clean.map(
        lambda x: (
            isinstance(x, str)
            and bool(x.strip())
        )
    )

    if not valid_text.all():
        raise ValueError(
            f"Invalid or empty text in {path}"
        )

    if df.label.isna().any():
        raise ValueError(
            f"Null labels in {path}"
        )

    df["label"] = df["label"].astype(int)

    if not df.label.isin(range(8)).all():
        raise ValueError(
            "Invalid class IDs. Verify the T5 label mapping."
        )

    if "source_row_id" not in df.columns:
        df["source_row_id"] = np.arange(len(df))

    print(
        f"{split}: {len(df):,} records",
        flush=True,
    )

    return df


# ============================================================
# TOKENIZATION
# ============================================================

def encode(df, tokenizer):
    inputs = tokenizer(
        [
            PROMPT + text
            for text in df.text_clean
        ],
        truncation=True,
        max_length=MAX_INPUT,
    )

    targets = tokenizer(
        text_target=[
            ID_TO_LABEL[int(label)]
            for label in df.label
        ],
        truncation=True,
        max_length=MAX_TARGET,
    )

    return [
        {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": target,
        }
        for ids, mask, target in zip(
            inputs["input_ids"],
            inputs["attention_mask"],
            targets["input_ids"],
        )
    ]


# ============================================================
# MIXED PRECISION
# ============================================================

def amp(bf16):
    if bf16:
        return torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        )

    return nullcontext()


def enable_training(model):
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )

    except TypeError:
        model.gradient_checkpointing_enable()

    model.config.use_cache = False
    model.train()


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Ground-truth and prediction counts differ."
        )

    class_ids = list(range(8))

    pm, rm, fm, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_ids,
        average="macro",
        zero_division=0,
    )

    pw, rw, fw, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_ids,
        average="weighted",
        zero_division=0,
    )

    invalid = int(
        np.count_nonzero(y_pred == -1)
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(pm),
        "macro_recall": float(rm),
        "macro_f1": float(fm),
        "weighted_precision": float(pw),
        "weighted_recall": float(rw),
        "weighted_f1": float(fw),
        "invalid_generated_labels": invalid,
        "invalid_rate": (
            invalid / len(y_true)
            if len(y_true)
            else 0.0
        ),
    }


# ============================================================
# VALIDATION / TEST EVALUATION
# ============================================================

@torch.inference_mode()
def evaluate(
    model,
    tokenizer,
    features,
    df,
    args,
    device,
    bf16,
    split,
):
    model.eval()

    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
    )

    predicted = []
    generated_text = []

    total_loss = 0.0
    total_tokens = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    iterator = tqdm(
        range(
            0,
            len(features),
            args.eval_batch_size,
        ),
        desc=f"{split.title()} evaluation",
        unit="batch",
        dynamic_ncols=True,
    )

    for offset in iterator:
        batch_features = features[
            offset:offset + args.eval_batch_size
        ]

        batch = collator(batch_features)

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        with amp(bf16):
            output = model(**batch)

            sequences = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=MAX_TARGET,
                num_beams=1,
                do_sample=False,
            )

        loss = output.loss

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite {split} loss"
            )

        token_count = int(
            batch["labels"].ne(-100).sum().item()
        )

        total_loss += (
            float(loss.item()) * token_count
        )

        total_tokens += token_count

        decoded = tokenizer.batch_decode(
            sequences,
            skip_special_tokens=True,
        )

        decoded = [
            text.strip().lower()
            for text in decoded
        ]

        generated_text.extend(decoded)

        predicted.extend(
            LABEL_TO_ID.get(text, -1)
            for text in decoded
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    runtime = time.perf_counter() - start

    truth = df.label.to_numpy(dtype=np.int64)

    scores = calculate_metrics(
        truth,
        predicted,
    )

    scores.update({
        "loss": (
            total_loss / max(total_tokens, 1)
        ),
        "runtime_seconds": runtime,
        "avg_inference_ms_per_sample": (
            runtime * 1000 / max(len(df), 1)
        ),
    })

    # Timing includes the loss forward pass
    # and generation, not generation alone.

    return (
        scores,
        np.asarray(
            predicted,
            dtype=np.int64,
        ),
        generated_text,
    )


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def checkpoint_paths():
    return sorted(
        CKPT_DIR.glob("checkpoint-*.pt"),
        key=lambda p: int(
            p.stem.rsplit("-", 1)[1]
        ),
    )


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    next_batch,
    step,
    best_f1,
    history,
    config,
    elapsed,
    keep,
):
    CKPT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = (
        CKPT_DIR / f"checkpoint-{step:08d}.pt"
    )

    temporary = destination.with_suffix(".tmp")

    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "next_batch": next_batch,
        "step": step,
        "best_f1": best_f1,
        "history": history,
        "config": config,
        "elapsed": elapsed,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        ),
    }

    torch.save(state, temporary)

    os.replace(
        temporary,
        destination,
    )

    for old in checkpoint_paths()[:-keep]:
        old.unlink(missing_ok=True)

    tqdm.write(
        f"[CHECKPOINT SAVED] {destination.name}"
    )


def restore_checkpoint(
    model,
    optimizer,
    scheduler,
    config,
):
    checkpoints = checkpoint_paths()

    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found in {CKPT_DIR}"
        )

    latest = checkpoints[-1]

    state = torch.load(
        latest,
        map_location="cpu",
        weights_only=True,
    )

    if state["config"] != config:
        raise ValueError(
            "Checkpoint configuration mismatch. "
            "Resume using the original hyperparameters."
        )

    model.load_state_dict(
        state["model"]
    )

    optimizer.load_state_dict(
        state["optimizer"]
    )

    scheduler.load_state_dict(
        state["scheduler"]
    )

    torch.set_rng_state(
        state["cpu_rng"]
    )

    if (
        torch.cuda.is_available()
        and len(state["cuda_rng"]) > 0
    ):
        torch.cuda.set_rng_state_all(
            state["cuda_rng"]
        )

    print(
        f"[RESUMED] {latest.name} "
        f"epoch={state['epoch']} "
        f"next_batch={state['next_batch']}"
    )

    return state


# ============================================================
# SAVE FINAL TEST RESULTS
# ============================================================

def save_test_results(df, result):
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    scores, predictions, generated = result

    truth = df.label.to_numpy(
        dtype=np.int64
    )

    predictions_dir = (
        OUT_DIR / "predictions"
    )

    predictions_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_df = pd.DataFrame({
        "source_row_id": df.source_row_id.to_numpy(),
        "true_label_id": truth,
        "true_label_name": [
            ID_TO_LABEL[int(x)]
            for x in truth
        ],
        "predicted_label_id": predictions,
        "predicted_label_name": [
            ID_TO_LABEL.get(
                int(x),
                "invalid",
            )
            for x in predictions
        ],
        "generated_text": generated,
        "is_valid": predictions != -1,
    })

    prediction_df.to_csv(
        predictions_dir / "test_predictions.csv",
        index=False,
    )

    report = classification_report(
        truth,
        predictions,
        labels=list(range(8)),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    save_json(
        OUT_DIR / "classification_report.json",
        report,
    )

    report_df = pd.DataFrame(report).T

    report_df.to_csv(
        OUT_DIR / "test_classification_report.csv"
    )

    matrix = confusion_matrix(
        truth,
        predictions,
        labels=list(range(8)) + [-1],
    )[:8, :]

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS + ["invalid"],
    )

    matrix_df.to_csv(
        OUT_DIR / "test_confusion_matrix.csv"
    )

    save_json(
        OUT_DIR / "test_metrics.json",
        scores,
    )

    return matrix, report_df


# ============================================================
# VISUALIZATIONS
# ============================================================

def make_plots(history, matrix, report):
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_df = pd.DataFrame(history)

    def line_plot(
        filename,
        x,
        y,
        title,
        xlabel,
    ):
        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(
            x,
            y,
            marker="o" if xlabel == "Epoch" else None,
        )

        ax.set(
            title=title,
            xlabel=xlabel,
            ylabel=title,
        )

        ax.grid(alpha=0.3)
        fig.tight_layout()

        fig.savefig(
            OUT_DIR / filename,
            dpi=200,
        )

        plt.close(fig)

    # Training loss
    if {
        "step",
        "train_loss",
    }.issubset(history_df.columns):

        rows = history_df.dropna(
            subset=["step", "train_loss"]
        )

        if not rows.empty:
            line_plot(
                "training_loss.png",
                rows["step"],
                rows["train_loss"],
                "Training Loss",
                "Optimizer Step",
            )

    # Validation plots
    plot_specs = [
        (
            "val_accuracy",
            "validation_accuracy.png",
            "Validation Accuracy",
        ),
        (
            "val_loss",
            "validation_loss.png",
            "Validation Loss",
        ),
        (
            "val_macro_f1",
            "validation_macro_f1.png",
            "Validation Macro-F1",
        ),
    ]

    for column, filename, title in plot_specs:
        if {
            "epoch",
            column,
        }.issubset(history_df.columns):

            rows = history_df.dropna(
                subset=["epoch", column]
            ).sort_values("epoch")

            if not rows.empty:
                line_plot(
                    filename,
                    rows["epoch"],
                    rows[column],
                    title,
                    "Epoch",
                )

    # Confusion matrix
    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues",
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks(np.arange(9))
    ax.set_yticks(np.arange(8))

    ax.set_xticklabels(
        LABELS + ["invalid"],
        rotation=40,
        ha="right",
    )

    ax.set_yticklabels(LABELS)

    ax.set(
        xlabel="Predicted Label",
        ylabel="True Label",
        title="FLAN-T5 Test Confusion Matrix",
    )

    threshold = (
        matrix.max() / 2
        if matrix.max() > 0
        else 1
    )

    for i in range(8):
        for j in range(9):
            value = matrix[i, j]

            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    fig.tight_layout()

    fig.savefig(
        OUT_DIR / "confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)

    # Per-class metrics
    class_report = report.loc[LABELS]

    x = np.arange(len(LABELS))

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    metrics_to_plot = [
        (-0.25, "precision"),
        (0.0, "recall"),
        (0.25, "f1-score"),
    ]

    for shift, metric in metrics_to_plot:
        ax.bar(
            x + shift,
            class_report[metric],
            width=0.24,
            label=metric,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        LABELS,
        rotation=30,
        ha="right",
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")

    ax.set_title(
        "FLAN-T5 Per-Class Test Metrics"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUT_DIR / "per_class_metrics.png",
        dpi=200,
    )

    plt.close(fig)


# ============================================================
# T5 VS FLAN-T5 COMPARISON
# ============================================================

def generate_comparison(
    flan_metrics,
    flan_report,
    flan_config,
):
    metrics_path = (
        T5_OUT / "test_metrics.json"
    )

    if not metrics_path.exists():
        print(
            "[NOTE] Existing T5 metrics not found. "
            "Comparison skipped."
        )
        return

    with metrics_path.open(
        encoding="utf-8"
    ) as f:
        t5_metrics = json.load(f)

    config_path = (
        T5_OUT / "experiment_config.json"
    )

    t5_config = {}

    if config_path.exists():
        with config_path.open(
            encoding="utf-8"
        ) as f:
            t5_config = json.load(f)

    specifications = [
        ("Parameters", "parameter_count",
         t5_config, flan_config),

        ("Accuracy", "accuracy",
         t5_metrics, flan_metrics),

        ("Macro Precision", "macro_precision",
         t5_metrics, flan_metrics),

        ("Macro Recall", "macro_recall",
         t5_metrics, flan_metrics),

        ("Macro-F1", "macro_f1",
         t5_metrics, flan_metrics),

        ("Weighted-F1", "weighted_f1",
         t5_metrics, flan_metrics),

        ("Test Loss", "loss",
         t5_metrics, flan_metrics),

        ("Invalid Rate", "invalid_rate",
         t5_metrics, flan_metrics),

        ("Inference ms/sample",
         "avg_inference_ms_per_sample",
         t5_metrics, flan_metrics),

        ("Training Time (s)",
         "training_runtime_seconds",
         t5_config, flan_config),
    ]

    rows = []

    for name, key, left, right in specifications:
        a = left.get(key)
        b = right.get(key)

        valid_a = (
            isinstance(a, (int, float))
            and np.isfinite(a)
        )

        valid_b = (
            isinstance(b, (int, float))
            and np.isfinite(b)
        )

        difference = (
            b - a
            if valid_a and valid_b
            else None
        )

        rows.append({
            "Metric": name,
            "T5-Small": a if valid_a else None,
            "FLAN-T5-Small": b if valid_b else None,
            "Difference": difference,
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUT_DIR / "t5_vs_flan_t5_comparison.csv",
        index=False,
    )

    save_json(
        OUT_DIR / "t5_vs_flan_t5_comparison.json",
        rows,
    )

    print("\nT5-Small vs FLAN-T5-Small")
    print(comparison.to_string(index=False))

    # Overall metrics comparison
    overall_keys = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]

    common = [
        key for key in overall_keys
        if key in t5_metrics
        and key in flan_metrics
    ]

    if common:
        x = np.arange(len(common))

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.bar(
            x - 0.2,
            [t5_metrics[k] for k in common],
            0.4,
            label="T5-Small",
        )

        ax.bar(
            x + 0.2,
            [flan_metrics[k] for k in common],
            0.4,
            label="FLAN-T5-Small",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            common,
            rotation=25,
            ha="right",
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUT_DIR / "t5_vs_flan_t5_overall_metrics.png",
            dpi=200,
        )

        plt.close(fig)

    # Per-class comparisons
    report_path = (
        T5_OUT / "test_classification_report.csv"
    )

    if report_path.exists():
        t5_report = pd.read_csv(
            report_path,
            index_col=0,
        )

        classes = [
            label for label in LABELS
            if label in t5_report.index
            and label in flan_report.index
        ]

        for metric, filename in [
            (
                "f1-score",
                "t5_vs_flan_t5_per_class_f1.png",
            ),
            (
                "recall",
                "t5_vs_flan_t5_per_class_recall.png",
            ),
        ]:
            x = np.arange(len(classes))

            fig, ax = plt.subplots(
                figsize=(11, 5)
            )

            ax.bar(
                x - 0.2,
                t5_report.loc[classes, metric],
                0.4,
                label="T5-Small",
            )

            ax.bar(
                x + 0.2,
                flan_report.loc[classes, metric],
                0.4,
                label="FLAN-T5-Small",
            )

            ax.set_xticks(x)
            ax.set_xticklabels(
                classes,
                rotation=30,
                ha="right",
            )

            ax.set_ylim(0, 1.05)
            ax.set_ylabel(metric)
            ax.legend()

            fig.tight_layout()

            fig.savefig(
                OUT_DIR / filename,
                dpi=200,
            )

            plt.close(fig)

    # Evaluation latency comparison
    latency_key = "avg_inference_ms_per_sample"

    if (
        latency_key in t5_metrics
        and latency_key in flan_metrics
    ):
        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        ax.bar(
            ["T5-Small", "FLAN-T5-Small"],
            [
                t5_metrics[latency_key],
                flan_metrics[latency_key],
            ],
        )

        ax.set_ylabel("Milliseconds per sample")
        ax.set_title(
            "Evaluation Latency: Forward + Generation"
        )

        fig.tight_layout()

        fig.savefig(
            OUT_DIR / "t5_vs_flan_t5_inference_time.png",
            dpi=200,
        )

        plt.close(fig)


# ============================================================
# SMOKE TEST
# ============================================================

def run_smoke_test():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_ID
    ).to(device)

    sample_df = pd.DataFrame({
        "text_clean": [
            "I keep checking the door repeatedly.",
            "I have felt hopeless and exhausted.",
        ],
        "label": [6, 4],
    })

    features = encode(
        sample_df,
        tokenizer,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
    )

    batch = collator(features)

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    enable_training(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01,
    )

    with amp(bf16):
        loss = model(**batch).loss

    if not torch.isfinite(loss).item():
        raise RuntimeError(
            "Smoke test produced non-finite loss."
        )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    optimizer.step()

    optimizer.zero_grad(
        set_to_none=True
    )

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    with torch.inference_mode():
        generated = model.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            max_new_tokens=MAX_TARGET,
            do_sample=False,
        )

    decoded = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
    )

    print("[PASS] Model loading")
    print("[PASS] Forward pass")
    print("[PASS] Backward pass")
    print("[PASS] Optimizer update")
    print("[PASS] Generation")
    print("Generated:", decoded)

    if device.type == "cuda":
        memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        print(
            f"Peak allocated VRAM: {memory:.1f} MiB"
        )

    print("[SMOKE TEST PASSED]")

    # No production checkpoints are modified.


# ============================================================
# TRAINING
# ============================================================

def train(args, device, bf16):
    train_df = read_split("train")
    val_df = read_split("validation")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_ID
    ).to(device)

    train_features = encode(
        train_df,
        tokenizer,
    )

    val_features = encode(
        val_df,
        tokenizer,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
    )

    batches_per_epoch = math.ceil(
        len(train_features) / args.batch_size
    )

    steps_per_epoch = math.ceil(
        batches_per_epoch / args.grad_accum
    )

    total_steps = (
        steps_per_epoch * args.epochs
    )

    warmup_steps = max(
        1,
        round(total_steps * 0.06),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01,
    )

    def lr_factor(step):
        if step < warmup_steps:
            return (
                (step + 1) / warmup_steps
            )

        return max(
            0.0,
            (total_steps - step)
            / max(1, total_steps - warmup_steps),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_factor,
    )

    # Keep original checkpoint config format.
    config = {
        "model": MODEL_ID,
        "train_records": len(train_features),
        "validation_records": len(val_features),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "seed": args.seed,
        "warmup_steps": warmup_steps,
        "total_optimizer_steps": total_steps,
        "max_input": MAX_INPUT,
        "max_target": MAX_TARGET,
        "labels": LABELS,
        "instruction_prefix": PROMPT,
    }

    start_epoch = 0
    start_batch = 0
    global_step = 0

    best_f1 = -1.0

    history = []
    previous_runtime = 0.0

    if args.resume:
        state = restore_checkpoint(
            model,
            optimizer,
            scheduler,
            config,
        )

        start_epoch = int(state["epoch"])
        start_batch = int(state["next_batch"])
        global_step = int(state["step"])
        best_f1 = float(state["best_f1"])

        history = state["history"]

        previous_runtime = float(
            state["elapsed"]
        )

        del state

    elif checkpoint_paths():
        raise RuntimeError(
            "Existing FLAN checkpoints found. "
            "Use --resume to preserve them."
        )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Model parameters: {parameter_count:,}"
    )

    print(
        f"Optimizer steps: {total_steps:,} "
        f"| Warmup: {warmup_steps:,}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    optimizer.zero_grad(
        set_to_none=True
    )

    running_loss = 0.0
    running_batches = 0

    for epoch in range(
        start_epoch,
        args.epochs,
    ):
        enable_training(model)

        generator = torch.Generator().manual_seed(
            args.seed + epoch
        )

        indices = torch.randperm(
            len(train_features),
            generator=generator,
        ).tolist()

        first_batch = (
            start_batch
            if epoch == start_epoch
            else 0
        )

        progress = tqdm(
            range(
                first_batch,
                batches_per_epoch,
            ),
            initial=first_batch,
            total=batches_per_epoch,
            desc=f"Train {epoch + 1}/{args.epochs}",
            unit="batch",
            dynamic_ncols=True,
        )

        for batch_i in progress:
            sample_indices = indices[
                batch_i * args.batch_size:
                (batch_i + 1) * args.batch_size
            ]

            features = [
                train_features[i]
                for i in sample_indices
            ]

            batch = collator(features)

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            # Correct accumulation divisor for
            # the final, potentially smaller group.
            group_size = min(
                args.grad_accum,
                batches_per_epoch
                - (
                    (batch_i // args.grad_accum)
                    * args.grad_accum
                ),
            )

            with amp(bf16):
                loss = model(**batch).loss

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss at "
                    f"epoch={epoch + 1}, "
                    f"batch={batch_i + 1}"
                )

            (loss / group_size).backward()

            running_loss += float(loss.item())
            running_batches += 1

            boundary = (
                (batch_i + 1) % args.grad_accum == 0
                or batch_i + 1 == batches_per_epoch
            )

            if not boundary:
                continue

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(
                set_to_none=True
            )

            global_step += 1

            if global_step % args.log_every == 0:
                average_loss = (
                    running_loss
                    / max(running_batches, 1)
                )

                history.append({
                    "step": global_step,
                    "train_loss": average_loss,
                })

                progress.set_postfix(
                    step=f"{global_step}/{total_steps}",
                    loss=f"{average_loss:.4f}",
                    lr=(
                        f"{scheduler.get_last_lr()[0]:.2e}"
                    ),
                )

                running_loss = 0.0
                running_batches = 0

            if (
                global_step
                % args.checkpoint_every
                == 0
            ):
                elapsed = (
                    previous_runtime
                    + time.perf_counter()
                    - start_time
                )

                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    batch_i + 1,
                    global_step,
                    best_f1,
                    history,
                    config,
                    elapsed,
                    args.keep_checkpoints,
                )

        if running_batches:
            history.append({
                "step": global_step,
                "train_loss": (
                    running_loss / running_batches
                ),
            })

            running_loss = 0.0
            running_batches = 0

        # ====================================================
        # VALIDATION
        # ====================================================

        print(
            f"\n[VALIDATION] Epoch "
            f"{epoch + 1}/{args.epochs}"
        )

        val_scores, _, _ = evaluate(
            model,
            tokenizer,
            val_features,
            val_df,
            args,
            device,
            bf16,
            "validation",
        )

        history.append({
            "epoch": epoch + 1,
            "step": global_step,
            **{
                f"val_{key}": value
                for key, value in val_scores.items()
            },
        })

        OUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        pd.DataFrame(history).to_csv(
            OUT_DIR / "training_history.csv",
            index=False,
        )

        save_json(
            OUT_DIR / "training_history.json",
            history,
        )

        save_json(
            OUT_DIR / "latest_validation_metrics.json",
            val_scores,
        )

        print(
            f"Epoch {epoch + 1} | "
            f"Accuracy={val_scores['accuracy']:.4f} | "
            f"Macro-F1={val_scores['macro_f1']:.4f}"
        )

        # Save best model by validation macro-F1.
        if val_scores["macro_f1"] > best_f1:
            best_f1 = val_scores["macro_f1"]

            BEST_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            model.save_pretrained(
                BEST_DIR,
                safe_serialization=True,
            )

            tokenizer.save_pretrained(
                BEST_DIR
            )

            save_json(
                BEST_DIR / "best_model_info.json",
                {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "validation_macro_f1": best_f1,
                    "model": MODEL_ID,
                },
            )

            save_json(
                OUT_DIR / "validation_metrics.json",
                val_scores,
            )

            print(
                f"[BEST MODEL SAVED] "
                f"Epoch {epoch + 1}"
            )

        elapsed = (
            previous_runtime
            + time.perf_counter()
            - start_time
        )

        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch + 1,
            0,
            global_step,
            best_f1,
            history,
            config,
            elapsed,
            args.keep_checkpoints,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_runtime = (
        previous_runtime
        + time.perf_counter()
        - start_time
    )

    peak_gpu = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
        if device.type == "cuda"
        else None
    )

    experiment_config = {
        **config,
        "best_validation_macro_f1": best_f1,
        "training_runtime_seconds": total_runtime,
        "peak_gpu_allocated_mb": peak_gpu,
        "bf16": bf16,
        "parameter_count": parameter_count,
    }

    save_json(
        OUT_DIR / "experiment_config.json",
        experiment_config,
    )

    save_json(
        OUT_DIR / "training_config.json",
        experiment_config,
    )

    del model, optimizer, scheduler
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return history, experiment_config


# ============================================================
# FINAL HELD-OUT TEST
# ============================================================

def test(
    args,
    device,
    bf16,
    history,
    config,
):
    if not (BEST_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"Best trained model missing: {BEST_DIR}"
        )

    test_df = read_split("test")

    tokenizer = AutoTokenizer.from_pretrained(
        BEST_DIR
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        BEST_DIR
    ).to(device)

    test_features = encode(
        test_df,
        tokenizer,
    )

    print(
        "\n[TEST] Evaluating best saved model"
    )

    result = evaluate(
        model,
        tokenizer,
        test_features,
        test_df,
        args,
        device,
        bf16,
        "test",
    )

    matrix, report = save_test_results(
        test_df,
        result,
    )

    make_plots(
        history,
        matrix,
        report,
    )

    generate_comparison(
        result[0],
        report,
        config,
    )

    print(
        json.dumps(
            result[0],
            indent=2,
        )
    )

    print(f"\nBest model: {BEST_DIR}")
    print(f"Results: {OUT_DIR}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "FLAN-T5-Small mental-health "
            "classification training"
        )
    )

    parser.add_argument(
        "--mode",
        choices=["train", "test"],
        default="train",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--smoke-test-only",
        action="store_true",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    positive_values = [
        args.epochs,
        args.batch_size,
        args.eval_batch_size,
        args.grad_accum,
        args.checkpoint_every,
        args.keep_checkpoints,
        args.log_every,
    ]

    if min(positive_values) < 1:
        parser.error(
            "Epochs, batch sizes and checkpoint "
            "options must be positive."
        )

    if args.smoke_test_only:
        run_smoke_test()
        return

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            args.seed
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    device_name = (
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "CPU"
    )

    print(
        f"Device: {device_name} | BF16: {bf16}"
    )

    if args.mode == "train":
        history, config = train(
            args,
            device,
            bf16,
        )

    else:
        history_path = (
            OUT_DIR / "training_history.json"
        )

        config_path = (
            OUT_DIR / "training_config.json"
        )

        history = (
            json.loads(
                history_path.read_text(
                    encoding="utf-8"
                )
            )
            if history_path.exists()
            else []
        )

        config = (
            json.loads(
                config_path.read_text(
                    encoding="utf-8"
                )
            )
            if config_path.exists()
            else {}
        )

    test(
        args,
        device,
        bf16,
        history,
        config,
    )


if __name__ == "__main__":
    main()
