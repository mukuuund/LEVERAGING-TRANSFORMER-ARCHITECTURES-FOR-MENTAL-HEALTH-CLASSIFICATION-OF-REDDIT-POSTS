
r"""Experiment 4: full fine-tuning SmolLM2-135M for eight-class classification.

From the project root:
    .\.venv\Scripts\python.exe scripts\train_smollm2_135m.py --smoke-test-only
    .\.venv\Scripts\python.exe scripts\train_smollm2_135m.py
"""

import argparse
import gc
import json
import os
import tempfile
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
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


# ============================================================
# CONFIGURATION
# ============================================================

VERSION = "SmolLM2-135M-FP32-AMP-RESUME-v3.2"

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"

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

ID2LABEL = dict(enumerate(LABEL_NAMES))
LABEL2ID = {name: i for i, name in ID2LABEL.items()}

NUM_LABELS = len(LABEL_NAMES)

TEXT_COLUMN = "text_clean"

MAX_LENGTH = 512
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01
SEED = 42

# Effective batch size remains 16.
TRAIN_BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 8
EVAL_BATCH_SIZE = 2

# Save recovery checkpoints every 250 optimizer steps.
CHECKPOINT_EVERY_STEPS = 250


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "processed"

MODEL_DIR = ROOT / "models" / "smollm2_135m_baseline"

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
FINAL_DIR = MODEL_DIR / "final"

RESULTS_DIR = ROOT / "results" / "smollm2_135m_baseline"

PLOTS_DIR = RESULTS_DIR / "plots"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"


# ============================================================
# HELPERS
# ============================================================

def save_json(path, data):
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            default=lambda x: (
                x.item()
                if isinstance(x, np.generic)
                else str(x)
            ),
        )


def read_split(filename, expected_size):

    path = PROCESSED_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    required = {
        TEXT_COLUMN,
        "label",
        "source_row_id",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing columns {missing}"
        )

    if len(df) != expected_size:
        raise ValueError(
            f"{filename}: expected {expected_size}, "
            f"found {len(df)}"
        )

    valid_text = df[TEXT_COLUMN].map(
        lambda x: isinstance(x, str) and bool(x.strip())
    )

    if not valid_text.all():
        raise ValueError(
            f"{filename}: empty/nonstring text"
        )

    if not df["label"].isin(range(NUM_LABELS)).all():
        raise ValueError(
            f"{filename}: labels must be 0..7"
        )

    df = df.copy()
    df["label"] = df["label"].astype("int64")

    print(f"{filename}: {len(df):,} rows")

    return df


# ============================================================
# TOKENIZER AND MODEL
# ============================================================

def load_tokenizer_and_config():

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tok.pad_token_id is None:

        if tok.eos_token is None:
            raise RuntimeError(
                "Tokenizer has no PAD and no EOS token"
            )

        tok.pad_token = tok.eos_token

    tok.padding_side = "right"

    cfg = AutoConfig.from_pretrained(MODEL_NAME)

    if cfg.model_type != "llama":
        raise RuntimeError(
            f"Unexpected model type: {cfg.model_type}"
        )

    cfg.num_labels = NUM_LABELS
    cfg.id2label = ID2LABEL
    cfg.label2id = LABEL2ID
    cfg.pad_token_id = tok.pad_token_id

    cfg.problem_type = "single_label_classification"
    cfg.use_cache = False

    print(
        f"Tokenizer: {type(tok).__name__}; "
        f"PAD ID: {tok.pad_token_id}; "
        f"EOS ID: {tok.eos_token_id}"
    )

    return tok, cfg


def load_fresh_classifier(config):

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        config=config,
        dtype=torch.float32,
    )

    model.float()
    model.config.use_cache = False

    if model.config.num_labels != NUM_LABELS:
        raise RuntimeError(
            "Wrong number of output classes"
        )

    if not all(
        p.requires_grad and p.dtype == torch.float32
        for p in model.parameters()
    ):
        raise RuntimeError(
            "Full fine-tuning requires FP32 trainable parameters"
        )

    return model


# ============================================================
# GPU SMOKE TEST WITH FP16 OVERFLOW HANDLING
# ============================================================

def run_smoke_test(model, tokenizer):

    """
    Test forward/backward, a full-length CUDA optimizer step,
    GPU memory usage, and model save/reload.

    This modifies the smoke-test model's weights.
    Actual training must load a fresh pretrained model.
    """

    print("\n=== SMOKE TEST (not full training) ===")

    model.eval()

    samples = tokenizer(
        [
            "I feel anxious and exhausted.",
            "Today was an ordinary day.",
        ],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    labels = torch.tensor(
        [1, 5],
        dtype=torch.long,
    )

    with torch.inference_mode():
        output = model(**samples, labels=labels)

    if tuple(output.logits.shape) != (2, NUM_LABELS):
        raise RuntimeError("Wrong classification logits shape")

    if not torch.isfinite(output.loss).item():
        raise RuntimeError("Non-finite CPU loss")

    print("[PASS] Classification logits and finite loss")

    model.train()
    model.zero_grad(set_to_none=True)

    output = model(**samples, labels=labels)
    output.loss.backward()

    grad = model.score.weight.grad

    if (
        grad is None
        or not torch.isfinite(grad).all()
        or grad.norm().item() <= 0
    ):
        raise RuntimeError(
            "Classifier gradient check failed"
        )

    model.zero_grad(set_to_none=True)

    print("[PASS] CPU forward/backward and gradients")

    # Enable memory-efficient gradient checkpointing.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    if not model.is_gradient_checkpointing:
        raise RuntimeError(
            "Gradient checkpointing was not enabled"
        )

    model.train()
    model.to("cuda")

    torch.cuda.reset_peak_memory_stats()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Lower initial loss scale helps avoid early FP16 overflow.
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=128.0,
    )

    before = model.score.weight.detach().cpu().clone()

    # Test real physical batch size at maximum sequence length.
    ids = torch.randint(
        10,
        min(1000, model.config.vocab_size),
        (TRAIN_BATCH_SIZE, MAX_LENGTH),
        device="cuda",
    )

    mask = torch.ones(
        (TRAIN_BATCH_SIZE, MAX_LENGTH),
        device="cuda",
        dtype=torch.long,
    )

    gold = torch.full(
        (TRAIN_BATCH_SIZE,),
        4,
        device="cuda",
        dtype=torch.long,
    )

    # Retry if loss scaling causes non-finite gradients.
    # GradScaler skips unsafe optimizer steps automatically.
    for attempt in range(8):

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            "cuda",
            dtype=torch.float16,
        ):
            result = model(
                input_ids=ids,
                attention_mask=mask,
                labels=gold,
            )

        if not torch.isfinite(result.loss).item():
            raise RuntimeError(
                "Non-finite loss during CUDA forward pass. "
                "This is not merely a loss-scaling overflow."
            )

        scaler.scale(result.loss).backward()

        scaler.unscale_(optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        finite_gradients = bool(
            torch.isfinite(grad_norm).item()
        )

        previous_scale = scaler.get_scale()

        # If gradients overflowed, this skips the update.
        scaler.step(optimizer)
        scaler.update()

        if finite_gradients:

            torch.cuda.synchronize()

            if torch.equal(
                before,
                model.score.weight.detach().cpu(),
            ):
                raise RuntimeError(
                    "Classifier weights did not change"
                )

            print(
                f"[PASS] Finite AMP gradients "
                f"at scale {previous_scale:g}"
            )

            break

        print(
            f"[WARN] FP16 gradient overflow, "
            f"attempt {attempt + 1}; "
            f"scale {previous_scale:g} -> "
            f"{scaler.get_scale():g}"
        )

    else:
        raise RuntimeError(
            "Non-finite gradients persisted after "
            "8 attempts. Do not begin full training."
        )

    peak_alloc = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**2
    )

    print(
        f"[PASS] CUDA batch={TRAIN_BATCH_SIZE}, "
        f"512-token FP16 AMP+AdamW update"
    )

    print(
        f"Peak allocated: {peak_alloc:.1f} MiB"
    )

    print(
        f"Peak reserved: {peak_reserved:.1f} MiB"
    )

    # Remove optimizer state before CPU save/reload.
    optimizer.zero_grad(set_to_none=True)

    del optimizer
    del scaler
    del result
    del ids
    del mask
    del gold
    del before

    model.cpu()
    model.gradient_checkpointing_disable()

    torch.cuda.empty_cache()
    gc.collect()

    model.eval()

    with tempfile.TemporaryDirectory(
        prefix="smollm2_check_"
    ) as directory:

        model.save_pretrained(directory)
        tokenizer.save_pretrained(directory)

        reload_model = (
            AutoModelForSequenceClassification.from_pretrained(
                directory,
                dtype=torch.float32,
            )
        )

        reload_model.eval()

        with torch.inference_mode():
            original_logits = model(**samples).logits
            reloaded_logits = reload_model(**samples).logits

        if not torch.allclose(
            original_logits,
            reloaded_logits,
            atol=1e-5,
            rtol=1e-5,
        ):
            raise RuntimeError(
                "Saved model did not reproduce logits"
            )

        del reload_model

    print("[PASS] Model save and reload")

    print("=== SMOKE TEST PASSED ===\n")


# ============================================================
# DATA TOKENIZATION
# ============================================================

def tokenize_dataframe(frame, tok):

    ds = Dataset.from_pandas(
        frame[[TEXT_COLUMN, "label"]],
        preserve_index=False,
    )

    return ds.map(
        lambda batch: tok(
            batch[TEXT_COLUMN],
            truncation=True,
            max_length=MAX_LENGTH,
        ),
        batched=True,
        remove_columns=[TEXT_COLUMN],
    )


# ============================================================
# EVALUATION METRICS
# ============================================================

def compute_metrics(pred):

    logits = (
        pred.predictions[0]
        if isinstance(pred.predictions, tuple)
        else pred.predictions
    )

    y_true = pred.label_ids
    y_hat = np.argmax(logits, axis=-1)

    prec, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_hat,
            labels=range(NUM_LABELS),
            average="macro",
            zero_division=0,
        )
    )

    weighted = precision_recall_fscore_support(
        y_true,
        y_hat,
        labels=range(NUM_LABELS),
        average="weighted",
        zero_division=0,
    )[2]

    return {
        "accuracy": float(
            accuracy_score(y_true, y_hat)
        ),
        "macro_precision": float(prec),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(weighted),
    }


# ============================================================
# TRAINING PLOTS
# ============================================================

def plot_training_history(log_history):

    df = pd.DataFrame(log_history)

    df.to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False,
    )

    if {"step", "loss"}.issubset(df.columns):

        loss_df = (
            df.dropna(subset=["step", "loss"])
            .sort_values("step")
        )

        if not loss_df.empty:

            fig, ax = plt.subplots(figsize=(8, 5))

            ax.plot(
                loss_df["step"],
                loss_df["loss"],
            )

            ax.set(
                title="SmolLM2-135M Training Loss",
                xlabel="Optimizer step",
                ylabel="Training loss",
            )

            fig.tight_layout()

            fig.savefig(
                PLOTS_DIR / "training_loss.png",
                dpi=160,
            )

            plt.close(fig)

    if {"epoch", "eval_macro_f1"}.issubset(
        df.columns
    ):

        val_df = (
            df.dropna(
                subset=["epoch", "eval_macro_f1"]
            )
            .sort_values("epoch")
        )

        val_df = val_df[
            val_df["epoch"].between(
                0.999,
                NUM_EPOCHS + 0.001,
            )
        ]

        val_df = val_df.drop_duplicates(
            subset=["epoch"],
            keep="first",
        )

        if not val_df.empty:

            fig, ax = plt.subplots(figsize=(8, 5))

            ax.plot(
                val_df["epoch"],
                val_df["eval_macro_f1"],
                marker="o",
            )

            ax.set(
                title="SmolLM2-135M Validation Macro F1",
                xlabel="Epoch",
                ylabel="Macro F1",
            )

            ax.set_xticks(
                list(range(1, NUM_EPOCHS + 1))
            )

            fig.tight_layout()

            fig.savefig(
                PLOTS_DIR / "validation_macro_f1.png",
                dpi=160,
            )

            plt.close(fig)


def draw_confusion_matrix(matrix):

    fig, ax = plt.subplots(figsize=(10, 8))

    heatmap = ax.imshow(
        matrix,
        cmap="Blues",
    )

    fig.colorbar(heatmap, ax=ax)

    ax.set_xticks(
        range(NUM_LABELS),
        LABEL_NAMES,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        range(NUM_LABELS),
        LABEL_NAMES,
    )

    ax.set(
        title="SmolLM2-135M Test Confusion Matrix",
        xlabel="Predicted",
        ylabel="True",
    )

    threshold = matrix.max() / 2

    for i in range(NUM_LABELS):
        for j in range(NUM_LABELS):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > threshold
                    else "black"
                ),
            )

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "test_confusion_matrix.png",
        dpi=160,
    )

    plt.close(fig)


# ============================================================
# PREVIOUS BASELINE RESULTS
# ============================================================

def read_previous_results(
    model_name,
    subdir,
    arch,
    fallback_count,
):

    folder = ROOT / "results" / subdir

    def load(name):

        path = folder / name

        if not path.is_file():
            return {}

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            return json.load(f)

    val = load("validation_metrics.json")
    test = load("test_metrics.json")
    config = load("experiment_config.json")

    return {
        "model": model_name,
        "architecture": arch,
        "parameters": config.get(
            "total_parameters",
            fallback_count,
        ),
        "max_seq_length": config.get(
            "max_length",
            MAX_LENGTH,
        ),
        "fine_tuning": "Full fine-tuning",
        "validation_macro_f1": val.get(
            "eval_macro_f1",
            np.nan,
        ),
        "test_accuracy": test.get(
            "eval_accuracy",
            np.nan,
        ),
        "test_macro_precision": test.get(
            "eval_macro_precision",
            np.nan,
        ),
        "test_macro_recall": test.get(
            "eval_macro_recall",
            np.nan,
        ),
        "test_macro_f1": test.get(
            "eval_macro_f1",
            np.nan,
        ),
        "test_weighted_f1": test.get(
            "eval_weighted_f1",
            np.nan,
        ),
        "training_duration_sec": config.get(
            "training_runtime_seconds",
            config.get(
                "training_runtime",
                np.nan,
            ),
        ),
    }


# ============================================================
# AUTOMATIC CHECKPOINT CALLBACK
# ============================================================

class BackupCheckpointCallback(TrainerCallback):

    """
    Save a full checkpoint every 250 optimizer steps.

    Keep evaluation at epoch boundaries.
    The checkpoint includes optimizer/scheduler state.
    """

    def on_step_end(
        self,
        args,
        state,
        control,
        **kwargs,
    ):

        if (
            state.global_step > 0
            and state.global_step
            % CHECKPOINT_EVERY_STEPS == 0
        ):
            control.should_save = True

        return control


# ============================================================
# FIND LATEST COMPLETE CHECKPOINT
# ============================================================

def find_latest_complete_checkpoint():

    folders = sorted(
        [
            p
            for p in CHECKPOINT_DIR.glob("checkpoint-*")
            if p.is_dir()
            and p.name[len("checkpoint-"):].isdigit()
        ],
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True,
    )

    for folder in folders:

        incomplete = (
            folder / "checkpoint-is-incomplete.txt"
        ).exists()

        model_saved = any(
            (folder / name).is_file()
            for name in (
                "model.safetensors",
                "pytorch_model.bin",
                "model.safetensors.index.json",
            )
        )

        state_saved = all(
            (folder / name).is_file()
            for name in (
                "trainer_state.json",
                "optimizer.pt",
                "scheduler.pt",
            )
        )

        if (
            not incomplete
            and model_saved
            and state_saved
        ):
            return str(folder)

        print(
            f"[WARN] Skipping incomplete checkpoint: {folder}"
        )

    if folders:
        raise RuntimeError(
            "Checkpoint folders exist, but none have "
            "complete model, optimizer, scheduler and "
            "trainer state files. Inspect them before "
            "restarting. No checkpoint has been deleted."
        )

    return None


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=VERSION
    )

    parser.add_argument(
        "--smoke-test-only",
        action="store_true",
    )

    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="Skip a previously passed hardware test.",
    )

    options = parser.parse_args()

    if (
        options.smoke_test_only
        and options.skip_smoke_test
    ):
        parser.error(
            "Cannot combine --smoke-test-only "
            "and --skip-smoke-test"
        )

    for folder in (
        CHECKPOINT_DIR,
        FINAL_DIR,
        RESULTS_DIR,
        PLOTS_DIR,
        PREDICTIONS_DIR,
    ):
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    last_checkpoint = find_latest_complete_checkpoint()

    if last_checkpoint and not options.smoke_test_only:
        print(
            f"Resuming from checkpoint: {last_checkpoint}"
        )

    print("=" * 65)
    print("EXPERIMENT 4:", VERSION)
    print("Script:", Path(__file__).resolve())

    print(
        "PyTorch:",
        torch.__version__,
        "Transformers:",
        transformers.__version__,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. CPU training disabled."
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    set_seed(SEED)

    # --------------------------------------------------------
    # Read datasets
    # --------------------------------------------------------

    train_frame = read_split(
        "train_clean.parquet",
        41875,
    )

    val_frame = read_split(
        "validation_clean.parquet",
        5243,
    )

    test_frame = read_split(
        "test_clean.parquet",
        5250,
    )

    tok, cfg = load_tokenizer_and_config()

    model = load_fresh_classifier(cfg)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Model: {type(model).__name__}; "
        f"parameters: {total_params:,}"
    )

    # --------------------------------------------------------
    # Hardware smoke test
    # --------------------------------------------------------

    should_test = (
        options.smoke_test_only
        or (
            not last_checkpoint
            and not options.skip_smoke_test
        )
    )

    if should_test:

        try:
            run_smoke_test(model, tok)

        except torch.cuda.OutOfMemoryError as exc:

            raise RuntimeError(
                "Batch size 2 exceeds available GPU memory. "
                "Before beginning a new run, change "
                "TRAIN_BATCH_SIZE=1, GRAD_ACCUM_STEPS=16, "
                "EVAL_BATCH_SIZE=1."
            ) from exc

    else:
        print("Skipping smoke test.")

    # Discard smoke-test weights.
    del model

    gc.collect()
    torch.cuda.empty_cache()

    if options.smoke_test_only:

        print(
            "Smoke-test-only completed. "
            "Training was NOT started."
        )

        return

    # --------------------------------------------------------
    # Load fresh pretrained model
    # --------------------------------------------------------

    set_seed(SEED)

    model = load_fresh_classifier(cfg)

    print(
        "Fresh pretrained SmolLM2 weights loaded."
    )

    # --------------------------------------------------------
    # Tokenize datasets
    # --------------------------------------------------------

    print("Tokenizing training dataset...")
    train_ds = tokenize_dataframe(train_frame, tok)

    print("Tokenizing validation dataset...")
    val_ds = tokenize_dataframe(val_frame, tok)

    print("Tokenizing test dataset...")
    test_ds = tokenize_dataframe(test_frame, tok)

    collator = DataCollatorWithPadding(
        tokenizer=tok
    )

    # --------------------------------------------------------
    # Training arguments
    # --------------------------------------------------------

    args = TrainingArguments(

        output_dir=str(CHECKPOINT_DIR),

        learning_rate=LEARNING_RATE,

        per_device_train_batch_size=TRAIN_BATCH_SIZE,

        per_device_eval_batch_size=EVAL_BATCH_SIZE,

        gradient_accumulation_steps=GRAD_ACCUM_STEPS,

        num_train_epochs=NUM_EPOCHS,

        weight_decay=WEIGHT_DECAY,

        # Validate and select the best model each epoch.
        eval_strategy="epoch",

        # Epoch saving plus periodic callback checkpoints.
        save_strategy="epoch",

        logging_strategy="steps",
        logging_steps=100,

        load_best_model_at_end=True,

        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,

        save_total_limit=3,

        # Keep optimizer/scheduler for true resumption.
        save_only_model=False,

        seed=SEED,
        data_seed=SEED,

        report_to="none",

        # Full fine-tuning, FP32 weights + FP16 AMP.
        fp16=True,
        bf16=False,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        eval_accumulation_steps=8,

        optim="adamw_torch",

        max_grad_norm=1.0,

        dataloader_num_workers=0,

        remove_unused_columns=True,
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(

        model=model,

        args=args,

        train_dataset=train_ds,

        eval_dataset=val_ds,

        data_collator=collator,

        compute_metrics=compute_metrics,

        processing_class=tok,

        callbacks=[
            BackupCheckpointCallback()
        ],
    )

    if trainer.args.device.type != "cuda":
        raise RuntimeError(
            "Trainer was not placed on CUDA"
        )

    print("=" * 65)
    print("STARTING SMOLLM2-135M TRAINING")
    print("=" * 65)

    print(
        "Effective batch size:",
        TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS,
    )

    print(
        "Checkpoint interval:",
        CHECKPOINT_EVERY_STEPS,
        "optimizer steps",
    )

    print(
        "Resume checkpoint:",
        last_checkpoint or "None (new training)",
    )

    # --------------------------------------------------------
    # Training with automatic resume
    # --------------------------------------------------------

    started = time.perf_counter()

    try:

        trainer.train(
            resume_from_checkpoint=last_checkpoint
        )

    except torch.cuda.OutOfMemoryError as exc:

        raise RuntimeError(
            "GPU out of memory during training. "
            "Do not silently change experiment settings."
        ) from exc

    duration = time.perf_counter() - started

    best_checkpoint = (
        trainer.state.best_model_checkpoint
    )

    best_val_f1 = trainer.state.best_metric

    # --------------------------------------------------------
    # Training history and charts
    # --------------------------------------------------------

    plot_training_history(
        list(trainer.state.log_history)
    )

    # --------------------------------------------------------
    # Final validation and test evaluation
    # --------------------------------------------------------

    validation_metrics = trainer.evaluate(
        eval_dataset=val_ds
    )

    prediction_output = trainer.predict(
        test_ds,
        metric_key_prefix="test",
    )

    test_metrics = {
        (
            "eval_" + k[5:]
            if k.startswith("test_")
            else k
        ): v
        for k, v in prediction_output.metrics.items()
    }

    save_json(
        RESULTS_DIR / "validation_metrics.json",
        validation_metrics,
    )

    save_json(
        RESULTS_DIR / "test_metrics.json",
        test_metrics,
    )

    logits = prediction_output.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    logits = np.asarray(
        logits,
        dtype=np.float64,
    )

    logits -= logits.max(
        axis=1,
        keepdims=True,
    )

    probs = np.exp(logits)

    probs /= probs.sum(
        axis=1,
        keepdims=True,
    )

    predictions = probs.argmax(axis=1)

    labels = test_frame["label"].to_numpy()

    if len(predictions) != len(test_frame):
        raise RuntimeError(
            "Predictions do not match test dataset length"
        )

    # --------------------------------------------------------
    # Save test predictions
    # --------------------------------------------------------

    pd.DataFrame({

        "source_row_id":
            test_frame["source_row_id"].to_numpy(),

        "true_label_id":
            labels,

        "true_label_name": [
            ID2LABEL[int(y)]
            for y in labels
        ],

        "predicted_label_id":
            predictions,

        "predicted_label_name": [
            ID2LABEL[int(y)]
            for y in predictions
        ],

        "confidence":
            probs.max(axis=1),

    }).to_csv(
        PREDICTIONS_DIR / "test_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Classification report and confusion matrix
    # --------------------------------------------------------

    report = classification_report(
        labels,
        predictions,
        labels=list(range(NUM_LABELS)),
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).T.to_csv(
        RESULTS_DIR / "test_classification_report.csv"
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(NUM_LABELS)),
    )

    pd.DataFrame(
        matrix,
        index=LABEL_NAMES,
        columns=LABEL_NAMES,
    ).to_csv(
        RESULTS_DIR / "test_confusion_matrix.csv"
    )

    draw_confusion_matrix(matrix)

    # --------------------------------------------------------
    # Save best final model
    # --------------------------------------------------------

    trainer.save_model(str(FINAL_DIR))
    tok.save_pretrained(str(FINAL_DIR))

    clean_model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(FINAL_DIR),
            dtype=torch.float32,
        )
    )

    if clean_model.config.num_labels != NUM_LABELS:
        raise RuntimeError(
            "Saved model has incorrect number of classes"
        )

    if not torch.equal(
        clean_model.score.weight.cpu(),
        trainer.model.score.weight.detach().cpu(),
    ):
        raise RuntimeError(
            "Saved/reloaded classifier weights do not match"
        )

    del clean_model

    # --------------------------------------------------------
    # Save experiment configuration
    # --------------------------------------------------------

    save_json(
        RESULTS_DIR / "experiment_config.json",
        {
            "script_version": VERSION,
            "model_name": MODEL_NAME,

            "architecture":
                "decoder-only Llama-family SmolLM2, 30 layers, GQA",

            "label_mapping": ID2LABEL,
            "text_column": TEXT_COLUMN,
            "num_labels": NUM_LABELS,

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

            "eval_batch_size": EVAL_BATCH_SIZE,

            "fp16_amp": True,
            "trainable_weights_dtype": "float32",
            "gradient_checkpointing": True,
            "optimizer": "adamw_torch",

            "backup_checkpoint_steps":
                CHECKPOINT_EVERY_STEPS,

            "gpu_name":
                torch.cuda.get_device_name(0),

            "pytorch_version":
                torch.__version__,

            "transformers_version":
                transformers.__version__,

            "total_parameters":
                total_params,

            "trainable_parameters":
                total_params,

            "train_size": len(train_frame),
            "validation_size": len(val_frame),
            "test_size": len(test_frame),

            "best_checkpoint": best_checkpoint,
            "best_validation_macro_f1": best_val_f1,

            "training_runtime_seconds": duration,
        },
    )

    # --------------------------------------------------------
    # Compare all four models
    # --------------------------------------------------------

    comparison = pd.DataFrame([

        read_previous_results(
            "BERT-base",
            "bert_baseline",
            "Encoder-only",
            110_000_000,
        ),

        read_previous_results(
            "RoBERTa-base",
            "roberta_baseline",
            "Encoder-only",
            125_000_000,
        ),

        read_previous_results(
            "OPT-125M",
            "opt_125m_baseline",
            "Decoder-only",
            125_245_440,
        ),

        read_previous_results(
            "SmolLM2-135M",
            "smollm2_135m_baseline",
            "Decoder-only",
            total_params,
        ),
    ])

    comparison.to_csv(
        ROOT / "results" / "four_model_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n=== SMOLLM2 TRAINING COMPLETE ===")

    print(
        "Best checkpoint:",
        best_checkpoint,
    )

    print(
        "Best validation Macro F1:",
        best_val_f1,
    )

    print(
        "Training duration this session (s):",
        round(duration, 2),
    )

    print(
        "Validation:",
        validation_metrics,
    )

    print(
        "Test:",
        test_metrics,
    )

    print(
        "Per-class test F1:",
        {
            name: round(
                report[name]["f1-score"],
                4,
            )
            for name in LABEL_NAMES
        },
    )

    print(
        comparison[[
            "model",
            "validation_macro_f1",
            "test_accuracy",
            "test_macro_f1",
        ]].to_string(index=False)
    )

    print(
        "Model saved to:",
        FINAL_DIR,
    )

    print(
        "Results saved to:",
        RESULTS_DIR,
    )


if __name__ == "__main__":
    main()
