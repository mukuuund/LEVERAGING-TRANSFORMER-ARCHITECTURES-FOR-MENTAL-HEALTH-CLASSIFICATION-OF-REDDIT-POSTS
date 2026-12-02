
"""T5-v1.1-Small: training, checkpoints, validation and testing."""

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

MODEL_ID = "google/t5-v1_1-small"

DATA_DIR = ROOT / "processed"

CKPT_DIR = (
    ROOT / "models/t5_small_baseline/checkpoints"
)

BEST_DIR = (
    ROOT / "models/t5_small_baseline/final"
)

OUT_DIR = (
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

ID2LABEL = dict(enumerate(LABELS))

LABEL2ID = {
    name: idx
    for idx, name in ID2LABEL.items()
}

PREFIX = "classify mental health: "

MAX_INPUT = 128
MAX_TARGET = 16


# ============================================================
# JSON UTILITIES
# ============================================================

def save_json(path, obj):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ============================================================
# LOAD DATA
# ============================================================

def read_data(split):
    path = DATA_DIR / f"{split}_clean.parquet"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {path}"
        )

    df = pd.read_parquet(path).copy()

    required = {"text_clean", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{path}: text_clean and label columns required"
        )

    valid_text = df.text_clean.map(
        lambda s: isinstance(s, str) and bool(s.strip())
    )

    if not valid_text.all():
        raise ValueError(
            f"Empty or invalid text in {path}"
        )

    if df.label.isna().any():
        raise ValueError(
            f"Missing labels in {path}"
        )

    df["label"] = df["label"].astype(int)

    if not df.label.isin(range(len(LABELS))).all():
        raise ValueError(
            f"Unexpected class IDs in {path}"
        )

    if "source_row_id" not in df:
        df["source_row_id"] = np.arange(len(df))

    print(
        f"{split}: {len(df):,} records",
        flush=True,
    )

    return df


# ============================================================
# TOKENIZATION
# ============================================================

def encode(df, tok):
    inputs = tok(
        [
            PREFIX + text
            for text in df.text_clean
        ],
        truncation=True,
        max_length=MAX_INPUT,
    )

    targets = tok(
        text_target=[
            ID2LABEL[int(i)]
            for i in df.label
        ],
        truncation=True,
        max_length=MAX_TARGET,
    )

    return [
        {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": label_ids,
        }
        for ids, mask, label_ids in zip(
            inputs["input_ids"],
            inputs["attention_mask"],
            targets["input_ids"],
        )
    ]


# ============================================================
# BF16 SUPPORT
# ============================================================

def amp(bf16):
    if bf16:
        return torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
        )

    return nullcontext()


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def metrics(truth, preds):
    labels = list(range(8))

    pm, rm, fm, _ = precision_recall_fscore_support(
        truth,
        preds,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    pw, rw, fw, _ = precision_recall_fscore_support(
        truth,
        preds,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    invalid = int(
        np.count_nonzero(
            np.asarray(preds) == -1
        )
    )

    return {
        "accuracy": float(
            accuracy_score(truth, preds)
        ),
        "macro_precision": float(pm),
        "macro_recall": float(rm),
        "macro_f1": float(fm),
        "weighted_precision": float(pw),
        "weighted_recall": float(rw),
        "weighted_f1": float(fw),
        "invalid_generated_labels": invalid,
        "invalid_rate": invalid / len(truth),
    }


# ============================================================
# VALIDATION AND TESTING WITH PROGRESS BAR
# ============================================================

@torch.inference_mode()
def evaluate(
    model,
    tok,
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
        tok,
        model=model,
        label_pad_token_id=-100,
    )

    predicted = []
    generated_text = []
    confidences = []

    loss_total = 0.0
    token_count = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    # Progress bar for validation/test
    iterator = tqdm(
        range(
            0,
            len(features),
            args.eval_batch_size,
        ),
        desc=f"{split.title()} evaluation",
        unit="batch",
        dynamic_ncols=True,
        leave=True,
    )

    for offset in iterator:
        batch = collator(
            features[
                offset:offset + args.eval_batch_size
            ]
        )

        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        with amp(bf16):
            forward = model(**batch)

            if split == "test":
                gen = model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=MAX_TARGET,
                    num_beams=1,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

                sequences = gen.sequences

            else:
                sequences = model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=MAX_TARGET,
                    num_beams=1,
                    do_sample=False,
                )

        if not torch.isfinite(forward.loss).item():
            raise RuntimeError(
                f"Non-finite {split} loss"
            )

        n_tokens = int(
            batch["labels"]
            .ne(-100)
            .sum()
            .item()
        )

        token_count += n_tokens

        loss_total += (
            float(forward.loss.item()) * n_tokens
        )

        texts = [
            s.strip().lower()
            for s in tok.batch_decode(
                sequences,
                skip_special_tokens=True,
            )
        ]

        generated_text.extend(texts)

        predicted.extend(
            LABEL2ID.get(text, -1)
            for text in texts
        )

        # Token probability estimates are saved
        # only during testing.
        # They are NOT calibrated class probabilities.

        if split == "test":
            tokens = sequences[
                :, 1:1 + len(gen.scores)
            ]

            if gen.scores:
                log_probs = torch.stack(
                    [
                        logits.float()
                        .log_softmax(-1)
                        .gather(
                            1,
                            tokens[:, t:t + 1],
                        )
                        .squeeze(1)
                        for t, logits in enumerate(
                            gen.scores
                        )
                    ],
                    dim=1,
                )

                good = (
                    tokens.ne(tok.pad_token_id)
                    &
                    tokens.ne(tok.eos_token_id)
                )

                counts = good.sum(dim=1)

                mean = (
                    log_probs
                    .masked_fill(~good, 0)
                    .sum(dim=1)
                    /
                    counts.clamp(min=1)
                ).exp()

                mean = torch.where(
                    counts > 0,
                    mean,
                    torch.zeros_like(mean),
                )

                confidences.extend(
                    mean.cpu().tolist()
                )

            else:
                confidences.extend(
                    [0.0] * len(texts)
                )

    if device.type == "cuda":
        torch.cuda.synchronize()

    duration = time.perf_counter() - start

    y_true = df.label.to_numpy(
        dtype=np.int64
    )

    scores = metrics(
        y_true,
        predicted,
    )

    scores.update({
        "loss": (
            loss_total / max(token_count, 1)
        ),
        "runtime_seconds": duration,
        "avg_inference_ms_per_sample": (
            duration * 1000 / len(df)
        ),
    })

    return (
        scores,
        np.asarray(predicted, dtype=np.int64),
        generated_text,
        confidences,
    )


# ============================================================
# SAVE TEST RESULTS
# ============================================================

def save_test_results(df, result):
    scores, preds, raw, confidences = result

    truth = df.label.to_numpy(
        dtype=np.int64
    )

    predictions_dir = OUT_DIR / "predictions"

    predictions_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = pd.DataFrame({
        "source_row_id": df.source_row_id.to_numpy(),

        "true_label_id": truth,

        "true_label_name": [
            ID2LABEL[int(i)]
            for i in truth
        ],

        "predicted_label_id": preds,

        "predicted_label_name": [
            ID2LABEL.get(int(i), "invalid")
            for i in preds
        ],

        "generated_text": raw,

        "mean_token_probability_not_calibrated": (
            confidences
        ),

        "is_valid": preds != -1,
    })

    predictions.to_csv(
        predictions_dir / "test_predictions.csv",
        index=False,
    )

    report = pd.DataFrame(
        classification_report(
            truth,
            preds,
            labels=list(range(8)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
    ).T

    report.to_csv(
        OUT_DIR / "test_classification_report.csv"
    )

    # Keep invalid predictions visible
    # using a ninth confusion-matrix column.
    matrix = confusion_matrix(
        truth,
        preds,
        labels=list(range(8)) + [-1],
    )[:8, :]

    pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS + ["invalid"],
    ).to_csv(
        OUT_DIR / "test_confusion_matrix.csv"
    )

    save_json(
        OUT_DIR / "test_metrics.json",
        scores,
    )

    return matrix, report


# ============================================================
# GENERATE SIX PLOTS
# ============================================================

def make_plots(history, matrix, report):
    directory = OUT_DIR / "plots"

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.DataFrame(history)

    # 1. Training loss
    if {
        "step",
        "train_loss",
    }.issubset(df.columns):

        logs = df.dropna(
            subset=["step", "train_loss"]
        )

        if not logs.empty:
            fig, ax = plt.subplots(
                figsize=(8, 5)
            )

            ax.plot(
                logs.step,
                logs.train_loss,
            )

            ax.set(
                xlabel="Optimizer step",
                ylabel="Training loss",
                title="T5 Training Loss",
            )

            fig.tight_layout()

            fig.savefig(
                directory / "training_loss.png",
                dpi=300,
            )

            plt.close(fig)

    # 2, 3, 4. Validation plots
    plot_specs = [
        (
            "val_loss",
            "validation_loss.png",
            "Validation Loss",
        ),
        (
            "val_accuracy",
            "validation_accuracy.png",
            "Validation Accuracy",
        ),
        (
            "val_macro_f1",
            "validation_macro_f1.png",
            "Validation Macro-F1",
        ),
    ]

    for col, filename, title in plot_specs:

        if {"epoch", col}.issubset(df.columns):
            rows = df.dropna(
                subset=["epoch", col]
            )

            if not rows.empty:
                fig, ax = plt.subplots(
                    figsize=(8, 5)
                )

                ax.plot(
                    rows.epoch,
                    rows[col],
                    marker="o",
                )

                ax.set(
                    xlabel="Epoch",
                    ylabel=title,
                    title=title,
                )

                ax.set_xticks(
                    sorted(rows.epoch.unique())
                )

                fig.tight_layout()

                fig.savefig(
                    directory / filename,
                    dpi=300,
                )

                plt.close(fig)

    # 5. Confusion matrix
    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    im = ax.imshow(
        matrix,
        cmap="Blues",
    )

    fig.colorbar(
        im,
        ax=ax,
    )

    ax.set_xticks(
        range(9),
        LABELS + ["invalid"],
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        range(8),
        LABELS,
    )

    ax.set(
        xlabel="Predicted label",
        ylabel="True label",
        title=(
            "Test Confusion Matrix "
            "(invalid predictions included)"
        ),
    )

    fig.tight_layout()

    fig.savefig(
        directory / "test_confusion_matrix.png",
        dpi=300,
    )

    plt.close(fig)

    # 6. Per-class metrics
    subset = report.loc[LABELS]

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    x = np.arange(8)

    for offset, col in [
        (-0.25, "precision"),
        (0, "recall"),
        (0.25, "f1-score"),
    ]:
        ax.bar(
            x + offset,
            subset[col],
            width=0.25,
            label=col,
        )

    ax.set_xticks(
        x,
        LABELS,
        rotation=35,
        ha="right",
    )

    ax.set(
        ylim=(0, 1),
        ylabel="Score",
        title="Per-Class Test Metrics",
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        directory / "per_class_metrics.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def checkpoints():
    return sorted(
        CKPT_DIR.glob("checkpoint-*.pt"),
        key=lambda p: int(
            p.stem.split("-")[-1]
        ),
    )


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    next_batch,
    global_step,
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

    dst = (
        CKPT_DIR
        / f"checkpoint-{global_step:08d}.pt"
    )

    tmp = dst.with_suffix(".tmp")

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "next_batch": next_batch,
        "step": global_step,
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

    # Atomic replacement after successful write.
    torch.save(payload, tmp)
    os.replace(tmp, dst)

    # Retain newest checkpoints.
    for old in checkpoints()[:-keep]:
        old.unlink()

    tqdm.write(
        f"[CHECKPOINT SAVED] {dst.name}"
    )


def restore_checkpoint(
    model,
    optimizer,
    scheduler,
    config,
):
    all_ckpts = checkpoints()

    if not all_ckpts:
        raise FileNotFoundError(
            f"No recovery checkpoints in {CKPT_DIR}"
        )

    latest = all_ckpts[-1]

    # Only load checkpoints created locally
    # by this trusted training pipeline.
    state = torch.load(
        latest,
        map_location="cpu",
        weights_only=True,
    )

    if state["config"] != config:
        raise ValueError(
            "Checkpoint training configuration differs. "
            "Resume with the original settings."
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
        and state["cuda_rng"]
    ):
        torch.cuda.set_rng_state_all(
            state["cuda_rng"]
        )

    tqdm.write(
        f"[RESUMED] {latest.name} "
        f"(epoch index {state['epoch']}, "
        f"next batch {state['next_batch']})"
    )

    return state


# ============================================================
# TRAINING MODE
# ============================================================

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
# TRAINING PIPELINE WITH LIVE PROGRESS BAR
# ============================================================

def train(args, device, bf16):
    train_df = read_data("train")
    val_df = read_data("validation")

    tok = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_ID
    ).to(device)

    # T5-v1.1 has an untied language model head.
    model.config.tie_word_embeddings = False

    train_features = encode(
        train_df,
        tok,
    )

    val_features = encode(
        val_df,
        tok,
    )

    collator = DataCollatorForSeq2Seq(
        tok,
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

    def factor(step):
        if step < warmup_steps:
            return (
                (step + 1) / warmup_steps
            )

        return max(
            0.0,
            (
                (total_steps - step)
                /
                max(
                    1,
                    total_steps - warmup_steps,
                )
            ),
        )

    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=factor,
        )
    )

    # Maintain compatibility with recovery
    # checkpoints from the earlier custom loop.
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
    }

    start_epoch = 0
    start_batch = 0
    global_step = 0

    best_f1 = -1.0
    history = []
    earlier_seconds = 0.0

    # ========================================================
    # RESUME CHECKPOINT
    # ========================================================

    if args.resume:
        state = restore_checkpoint(
            model,
            optimizer,
            scheduler,
            config,
        )

        start_epoch = state["epoch"]
        start_batch = state["next_batch"]
        global_step = state["step"]

        best_f1 = state["best_f1"]
        history = state["history"]
        earlier_seconds = state["elapsed"]

        del state

    elif checkpoints():
        raise RuntimeError(
            "Existing checkpoints found. "
            "Use --resume or archive old checkpoints."
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(
        "Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print(
        f"Optimizer steps: {total_steps:,}; "
        f"warmup: {warmup_steps:,}"
    )

    beginning = time.perf_counter()

    optimizer.zero_grad(
        set_to_none=True
    )

    running_loss = 0.0
    running_batches = 0

    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(
        start_epoch,
        args.epochs,
    ):
        enable_training(model)

        # Deterministic shuffle for each epoch.
        order_gen = (
            torch.Generator()
            .manual_seed(args.seed + epoch)
        )

        indices = torch.randperm(
            len(train_features),
            generator=order_gen,
        ).tolist()

        first_batch = (
            start_batch
            if epoch == start_epoch
            else 0
        )

        # ====================================================
        # TRAINING PROGRESS BAR
        # ====================================================

        progress = tqdm(
            range(
                first_batch,
                batches_per_epoch,
            ),
            initial=first_batch,
            total=batches_per_epoch,
            desc=(
                f"Train {epoch + 1}/{args.epochs}"
            ),
            unit="batch",
            dynamic_ncols=True,
            leave=True,
        )

        for batch_i in progress:
            idx = indices[
                batch_i * args.batch_size:
                (batch_i + 1) * args.batch_size
            ]

            batch = collator([
                train_features[i]
                for i in idx
            ])

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            # Correct scaling for final
            # partial gradient accumulation group.
            size = min(
                args.grad_accum,
                batches_per_epoch
                -
                (
                    (batch_i // args.grad_accum)
                    * args.grad_accum
                ),
            )

            with amp(bf16):
                loss = model(**batch).loss

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss at "
                    f"epoch {epoch + 1}, "
                    f"batch {batch_i + 1}"
                )

            (
                loss / size
            ).backward()

            running_loss += float(
                loss.item()
            )

            running_batches += 1

            at_boundary = (
                (batch_i + 1) % args.grad_accum == 0
                or
                batch_i + 1 == batches_per_epoch
            )

            if not at_boundary:
                continue

            # =================================================
            # OPTIMIZER UPDATE
            # =================================================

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

            # =================================================
            # LOGGING + PROGRESS BAR UPDATE
            # =================================================

            if global_step % args.log_every == 0:
                average = (
                    running_loss
                    /
                    max(1, running_batches)
                )

                history.append({
                    "step": global_step,
                    "train_loss": average,
                })

                running_loss = 0.0
                running_batches = 0

                progress.set_postfix(
                    step=(
                        f"{global_step}/{total_steps}"
                    ),
                    loss=f"{average:.4f}",
                    lr=(
                        f"{scheduler.get_last_lr()[0]:.2e}"
                    ),
                )

            # =================================================
            # SAVE CHECKPOINT EVERY 500 OPTIMIZER STEPS
            # =================================================

            if (
                global_step % args.checkpoint_every
                == 0
            ):
                elapsed = (
                    earlier_seconds
                    +
                    time.perf_counter()
                    -
                    beginning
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

        progress.close()

        if running_batches:
            history.append({
                "step": global_step,
                "train_loss": (
                    running_loss / running_batches
                ),
            })

            running_loss = 0.0
            running_batches = 0

        # =====================================================
        # VALIDATION
        # =====================================================

        tqdm.write(
            f"[VALIDATION] Epoch "
            f"{epoch + 1}/{args.epochs}"
        )

        val_scores, _, _, _ = evaluate(
            model,
            tok,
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
            OUT_DIR / "latest_validation_metrics.json",
            val_scores,
        )

        tqdm.write(
            f"Epoch {epoch + 1} | "
            f"val accuracy={val_scores['accuracy']:.4f} "
            f"macro-F1={val_scores['macro_f1']:.4f}"
        )

        # =====================================================
        # BEST MODEL SAVING
        # =====================================================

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

            tok.save_pretrained(
                BEST_DIR
            )

            save_json(
                OUT_DIR / "validation_metrics.json",
                val_scores,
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

            tqdm.write(
                "[BEST MODEL SAVED] "
                f"Epoch {epoch + 1}"
            )

        # =====================================================
        # SAVE RECOVERY CHECKPOINT AFTER EACH EPOCH
        # =====================================================

        elapsed = (
            earlier_seconds
            +
            time.perf_counter()
            -
            beginning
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

    # ========================================================
    # EXPERIMENT METADATA
    # ========================================================

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_runtime = (
        earlier_seconds
        +
        time.perf_counter()
        -
        beginning
    )

    peak = (
        torch.cuda.max_memory_allocated()
        /
        (1024 ** 2)
        if device.type == "cuda"
        else None
    )

    save_json(
        OUT_DIR / "experiment_config.json",
        {
            **config,

            "best_validation_macro_f1": best_f1,

            "training_runtime_seconds": total_runtime,

            "peak_gpu_allocated_mb": peak,

            "bf16": bf16,

            "parameter_count": sum(
                p.numel()
                for p in model.parameters()
            ),
        },
    )

    del model, optimizer, scheduler

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return history


# ============================================================
# FINAL TESTING
# ============================================================

def test(
    args,
    device,
    bf16,
    history,
):
    if not (
        BEST_DIR / "config.json"
    ).is_file():
        raise FileNotFoundError(
            f"Best trained model missing at {BEST_DIR}"
        )

    df = read_data("test")

    tok = AutoTokenizer.from_pretrained(
        BEST_DIR
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        BEST_DIR
    ).to(device)

    features = encode(
        df,
        tok,
    )

    tqdm.write(
        "[TEST] Running final evaluation "
        "using best saved checkpoint"
    )

    result = evaluate(
        model,
        tok,
        features,
        df,
        args,
        device,
        bf16,
        "test",
    )

    matrix, report = save_test_results(
        df,
        result,
    )

    make_plots(
        history,
        matrix,
        report,
    )

    print(
        json.dumps(
            result[0],
            indent=2,
        )
    )

    print(
        f"Checkpoints: {CKPT_DIR}\n"
        f"Best model: {BEST_DIR}\n"
        f"Results: {OUT_DIR}"
    )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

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

    for name in (
        "epochs",
        "batch_size",
        "eval_batch_size",
        "grad_accum",
        "checkpoint_every",
        "keep_checkpoints",
        "log_every",
    ):
        if getattr(args, name) < 1:
            parser.error(
                f"--{name.replace('_', '-')} "
                "must be positive"
            )

    if args.lr <= 0:
        parser.error(
            "--lr must be positive"
        )

    if (
        args.mode == "test"
        and args.resume
    ):
        parser.error(
            "--resume is only for training"
        )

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

    bf16 = bool(
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    name = (
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "CPU"
    )

    print(
        f"Device: {name} | BF16: {bf16}"
    )

    if args.mode == "train":
        history = train(
            args,
            device,
            bf16,
        )

    else:
        log_path = (
            OUT_DIR / "training_history.csv"
        )

        history = (
            pd.read_csv(log_path).to_dict("records")
            if log_path.is_file()
            else []
        )

    test(
        args,
        device,
        bf16,
        history,
    )


if __name__ == "__main__":
    main()
