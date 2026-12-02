
r"""Evaluate fine-tuned FLAN-T5-Small on the existing keyword-masked test set.

Run manually from project root:
    .\.venv\Scripts\python.exe scripts\evaluate_flant5_masked.py

Inference only: does not retrain or modify baseline files.
"""

import argparse
import contextlib
import json
import os
import time
import warnings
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
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/flan_t5_small_baseline/final"
TEST_PATH = ROOT / "processed/test_clean.parquet"
BASELINE_DIR = ROOT / "results/flan_t5_small_baseline"
OUTPUT_DIR = ROOT / "results/flan_t5_keyword_masking"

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

LABEL_IDS = list(range(len(LABELS)))

LABEL_TO_ID = {
    name: i
    for i, name in enumerate(LABELS)
}

# IMPORTANT:
# This prompt must be identical to the original
# FLAN-T5 training and baseline evaluation prompt.

PROMPT = (
    "Classify the following mental health text into "
    "exactly one category: adhd, anxiety, bipolar, bpd, "
    "depression, none, ocd, ptsd. "
    "Return only the category name. Text: "
)

MAX_INPUT = 128
MAX_TARGET = 16

DEFAULT_BATCH_SIZE = 2


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def metrics(y_true, y_pred):

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError(
            "Invalid prediction/label array lengths"
        )

    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        average="macro",
        zero_division=0,
    )

    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        average="weighted",
        zero_division=0,
    )

    invalid = int(
        np.sum(np.asarray(y_pred) == -1)
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
        "invalid_generated_labels": invalid,
        "invalid_rate": invalid / len(y_true),
    }


def report(y_true, y_pred):

    return pd.DataFrame(
        classification_report(
            y_true,
            y_pred,
            labels=LABEL_IDS,
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
    ).T


# ============================================================
# ALIGN ORIGINAL BASELINE PREDICTIONS
# ============================================================

def align_saved_predictions(test_df, saved):

    needed = {
        "source_row_id",
        "true_label_id",
        "predicted_label_id",
    }

    if not needed.issubset(saved.columns):
        raise ValueError(
            f"Missing baseline columns: "
            f"{needed - set(saved.columns)}"
        )

    if len(saved) != len(test_df):
        raise ValueError(
            "Baseline and test row counts differ"
        )

    if (
        test_df.source_row_id.isna().any()
        or saved.source_row_id.isna().any()
    ):
        raise ValueError("Missing source_row_id")

    if (
        test_df.source_row_id.is_unique
        and saved.source_row_id.is_unique
    ):

        saved = (
            saved
            .set_index("source_row_id")
            .reindex(test_df.source_row_id)
            .reset_index()
        )

        if saved.predicted_label_id.isna().any():
            raise ValueError(
                "Not all test rows matched saved predictions"
            )

    else:

        if not np.array_equal(
            test_df.source_row_id.to_numpy(),
            saved.source_row_id.to_numpy(),
        ):
            raise ValueError(
                "Duplicate source_row_id with different ordering"
            )

        warnings.warn(
            "Duplicate source IDs: matched by verified row order"
        )

        saved = saved.reset_index(drop=True)

    for col in (
        "true_label_id",
        "predicted_label_id",
    ):

        saved[col] = (
            pd.to_numeric(
                saved[col],
                errors="raise",
            ).astype(int)
        )

    if not np.array_equal(
        saved.true_label_id.to_numpy(),
        test_df.label.to_numpy(),
    ):
        raise ValueError(
            "Baseline true labels differ from the test dataset"
        )

    if not saved.predicted_label_id.isin(
        LABEL_IDS + [-1]
    ).all():
        raise ValueError(
            "Baseline has unrecognized prediction IDs"
        )

    return saved


# ============================================================
# TOKEN INPUT CHANGE CHECK
# ============================================================

def token_input_changed(
    tokenizer,
    clean_text,
    masked_text,
):
    """
    Return True if the original and masked prompts
    produce different token IDs after truncation.
    """

    if clean_text == masked_text:
        return False

    clean_ids = tokenizer(
        PROMPT + clean_text,
        max_length=MAX_INPUT,
        truncation=True,
    )["input_ids"]

    masked_ids = tokenizer(
        PROMPT + masked_text,
        max_length=MAX_INPUT,
        truncation=True,
    )["input_ids"]

    return clean_ids != masked_ids


# ============================================================
# F1 COMPARISON PLOT
# ============================================================

def draw_f1(original, masked, path, title):

    x = np.arange(len(LABELS))

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.bar(
        x - 0.2,
        original.loc[LABELS, "f1-score"],
        width=0.4,
        label="Original",
    )

    ax.bar(
        x + 0.2,
        masked.loc[LABELS, "f1-score"],
        width=0.4,
        label="Masked",
    )

    ax.set_xticks(
        x,
        LABELS,
        rotation=30,
        ha="right",
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# CONFUSION MATRIX WITH INVALID OUTPUT COLUMN
# ============================================================

def draw_confusion(y_true, y_pred, path):

    # Preserve invalid generated labels (-1).
    # Ninth column is for invalid predictions.

    columns = LABELS + ["invalid"]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABEL_IDS + [-1],
    )[:len(LABELS), :]

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    heat = ax.imshow(
        matrix,
        cmap="Blues",
    )

    fig.colorbar(heat, ax=ax)

    ax.set_xticks(
        range(len(columns)),
        columns,
        rotation=40,
        ha="right",
    )

    ax.set_yticks(
        LABEL_IDS,
        LABELS,
    )

    ax.set(
        xlabel="Predicted",
        ylabel="True",
        title="FLAN-T5 Masked Confusion Matrix",
    )

    threshold = (
        matrix.max() / 2
        if matrix.size
        else 0
    )

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if matrix[i, j] > threshold
                    else "black"
                ),
            )

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

    return pd.DataFrame(
        matrix,
        index=LABELS,
        columns=columns,
    )


# ============================================================
# SAVE JSON
# ============================================================

def save_json(path, data):

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
        )


# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate(
    model_dir,
    test_path,
    baseline_dir,
    output_dir,
    batch_size,
):

    if batch_size < 1:
        raise ValueError(
            "--batch-size must be >= 1"
        )

    metrics_path = (
        baseline_dir / "test_metrics.json"
    )

    baseline_path = (
        baseline_dir
        / "predictions"
        / "test_predictions.csv"
    )

    # --------------------------------------------------------
    # 1. VERIFY FILES
    # --------------------------------------------------------

    for path in (
        model_dir,
        test_path,
        metrics_path,
        baseline_path,
    ):

        if not path.exists():
            raise FileNotFoundError(
                f"Missing required path: {path}"
            )

    # --------------------------------------------------------
    # 2. LOAD TEST DATA
    # --------------------------------------------------------

    df = pd.read_parquet(
        test_path
    ).reset_index(drop=True)

    needed = {
        "source_row_id",
        "label",
        "text_clean",
        "text_masked",
    }

    if not needed.issubset(df.columns):
        raise ValueError(
            f"Missing test columns: "
            f"{needed - set(df.columns)}"
        )

    if len(df) != 5250:
        raise ValueError(
            f"Expected 5,250 test samples; "
            f"found {len(df):,}"
        )

    for col in (
        "text_clean",
        "text_masked",
    ):

        valid = df[col].map(
            lambda v: (
                isinstance(v, str)
                and bool(v.strip())
            )
        )

        if not valid.all():
            raise ValueError(
                f"Empty or non-string values in {col}"
            )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    if not df.label.isin(LABEL_IDS).all():
        raise ValueError(
            "Invalid target label"
        )

    df["source_row_id"] = (
        df.source_row_id.astype("string")
    )

    # Determine which records were actually masked.

    modified = (
        df.text_clean
        .ne(df.text_masked)
        .to_numpy(dtype=bool)
    )

    if not modified.any():
        raise ValueError(
            "No text was masked"
        )

    # --------------------------------------------------------
    # 3. LOAD SAVED BASELINE PREDICTIONS
    # --------------------------------------------------------

    saved = pd.read_csv(
        baseline_path,
        dtype={
            "source_row_id": "string"
        },
    )

    saved = align_saved_predictions(
        df,
        saved,
    )

    y = df.label.to_numpy(
        dtype=int
    )

    original_preds = (
        saved.predicted_label_id
        .to_numpy(dtype=int)
    )

    full_original = metrics(
        y,
        original_preds,
    )

    # --------------------------------------------------------
    # 4. VERIFY BASELINE METRICS
    # --------------------------------------------------------

    with metrics_path.open(
        encoding="utf-8"
    ) as f:

        baseline_metrics = json.load(f)

    for metric in (
        "accuracy",
        "macro_f1",
    ):

        expected = baseline_metrics.get(
            f"eval_{metric}",
            baseline_metrics.get(metric),
        )

        if (
            expected is None
            or abs(
                float(expected)
                - full_original[metric]
            ) > 0.001
        ):
            raise ValueError(
                f"Saved baseline {metric} "
                "doesn't match predictions"
            )

    print("=" * 64)
    print("FLAN-T5 SMALL: KEYWORD MASKING EVALUATION")

    print(
        f"Total examples: {len(df):,}"
    )

    print(
        f"Actually modified: {modified.sum():,} "
        f"({modified.mean()*100:.2f}%)"
    )

    print(
        f"Original Macro-F1: "
        f"{full_original['macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # 5. LOAD TOKENIZER
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir)
    )

    # --------------------------------------------------------
    # 6. CHECK TOKENIZATION IMPACT
    # --------------------------------------------------------

    print(
        "Checking which masks affect the "
        "tokenized 128-token input..."
    )

    effective = np.array(
        [
            token_input_changed(
                tokenizer,
                a,
                b,
            )
            for a, b in tqdm(
                zip(
                    df.text_clean,
                    df.text_masked,
                ),
                total=len(df),
                desc="Token check",
            )
        ],
        dtype=bool,
    )

    if np.any(effective & ~modified):
        raise RuntimeError(
            "Unmodified samples changed after tokenization"
        )

    print(
        f"Modified examples affecting model input: "
        f"{effective.sum():,}"
    )

    print(
        f"Modified examples beyond token window: "
        f"{(modified & ~effective).sum():,}"
    )

    # --------------------------------------------------------
    # 7. DEVICE CONFIGURATION
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    use_bf16 = bool(
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    print(
        "Device:",
        (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else "CPU"
        ),
    )

    print(
        f"BF16 autocast: {use_bf16}"
    )

    # --------------------------------------------------------
    # 8. LOAD FINE-TUNED FLAN-T5
    # --------------------------------------------------------

    model = (
        AutoModelForSeq2SeqLM
        .from_pretrained(str(model_dir))
        .to(device)
    )

    model.eval()
    model.config.use_cache = True

    # --------------------------------------------------------
    # 9. MASKED INFERENCE
    # --------------------------------------------------------

    new_preds = []
    generated = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    iterator = tqdm(
        range(0, len(df), batch_size),
        desc="Masked inference",
        unit="batch",
    )

    for offset in iterator:

        text_batch = (
            df.text_masked
            .iloc[offset:offset + batch_size]
            .tolist()
        )

        prompted_text = [
            PROMPT + text
            for text in text_batch
        ]

        inputs = tokenizer(
            prompted_text,
            padding=True,
            truncation=True,
            max_length=MAX_INPUT,
            return_tensors="pt",
        ).to(device)

        try:

            with torch.inference_mode():

                ctx = (
                    torch.autocast(
                        "cuda",
                        dtype=torch.bfloat16,
                    )
                    if use_bf16
                    else contextlib.nullcontext()
                )

                with ctx:

                    ids = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        max_new_tokens=MAX_TARGET,
                        num_beams=1,
                        do_sample=False,
                    )

            strings = [
                s.strip().lower()
                for s in tokenizer.batch_decode(
                    ids,
                    skip_special_tokens=True,
                )
            ]

            generated.extend(strings)

            new_preds.extend(
                LABEL_TO_ID.get(s, -1)
                for s in strings
            )

        except torch.cuda.OutOfMemoryError as exc:

            raise RuntimeError(
                "CUDA out of memory: "
                "rerun with --batch-size 1"
            ) from exc

        del inputs, ids

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    masked_preds = np.asarray(
        new_preds,
        dtype=int,
    )

    if masked_preds.shape != y.shape:
        raise RuntimeError(
            "Masked prediction count does not match test set"
        )

    # --------------------------------------------------------
    # 10. FULL TEST AND MODIFIED SUBSET METRICS
    # --------------------------------------------------------

    full_masked = metrics(
        y,
        masked_preds,
    )

    sub_original = metrics(
        y[modified],
        original_preds[modified],
    )

    sub_masked = metrics(
        y[modified],
        masked_preds[modified],
    )

    # --------------------------------------------------------
    # 11. CLASSIFICATION REPORTS
    # --------------------------------------------------------

    original_report = report(
        y,
        original_preds,
    )

    masked_report = report(
        y,
        masked_preds,
    )

    sub_original_report = report(
        y[modified],
        original_preds[modified],
    )

    sub_masked_report = report(
        y[modified],
        masked_preds[modified],
    )

    # --------------------------------------------------------
    # 12. PREDICTION TRANSITIONS
    # --------------------------------------------------------

    changed = (
        original_preds != masked_preds
    )

    before_correct = (
        original_preds == y
    )

    after_correct = (
        masked_preds == y
    )

    transitions = np.select(
        [
            before_correct & after_correct,
            before_correct & ~after_correct,
            ~before_correct & after_correct,
        ],
        [
            "stayed_correct",
            "correct_to_incorrect",
            "incorrect_to_correct",
        ],
        default="stayed_incorrect",
    )

    # --------------------------------------------------------
    # 13. CREATE OUTPUT DIRECTORIES
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plots = output_dir / "plots"

    plots.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 14. SAVE CLASSIFICATION REPORT
    # --------------------------------------------------------

    masked_report.to_csv(
        output_dir
        / "masked_classification_report.csv"
    )

    # --------------------------------------------------------
    # 15. CONFUSION MATRIX
    # --------------------------------------------------------

    cm = draw_confusion(
        y,
        masked_preds,
        plots / "masked_confusion_matrix.png",
    )

    cm.to_csv(
        output_dir / "masked_confusion_matrix.csv"
    )

    # --------------------------------------------------------
    # 16. F1 COMPARISON PLOTS
    # --------------------------------------------------------

    draw_f1(
        original_report,
        masked_report,
        plots / "full_test_per_class_f1.png",
        "FLAN-T5: All 5,250 Test Examples",
    )

    draw_f1(
        sub_original_report,
        sub_masked_report,
        plots / "modified_subset_per_class_f1.png",
        "FLAN-T5: Same Keyword-Modified Examples",
    )

    # --------------------------------------------------------
    # 17. BASELINE VS MASKED COMPARISON CSV
    # --------------------------------------------------------

    comparison = []

    for group, orig, masked, n in (

        (
            "full_test",
            full_original,
            full_masked,
            len(y),
        ),

        (
            "modified_subset",
            sub_original,
            sub_masked,
            int(modified.sum()),
        ),

    ):

        for key in orig:

            comparison.append({
                "scope": group,
                "n": n,
                "metric": key,
                "original": orig[key],
                "masked": masked[key],
                "drop_original_minus_masked":
                    orig[key] - masked[key],
            })

    pd.DataFrame(
        comparison
    ).to_csv(
        output_dir / "baseline_vs_masked_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 18. MODIFIED SUBSET PER-CLASS COMPARISON
    # --------------------------------------------------------

    sub_class = pd.DataFrame(
        index=LABELS
    )

    sub_class.index.name = "class"

    sub_class["support"] = (
        sub_original_report.loc[
            LABELS,
            "support",
        ].astype(int)
    )

    for key in (
        "precision",
        "recall",
        "f1-score",
    ):

        name = (
            "f1"
            if key == "f1-score"
            else key
        )

        sub_class[f"original_{name}"] = (
            sub_original_report.loc[
                LABELS,
                key,
            ]
        )

        sub_class[f"masked_{name}"] = (
            sub_masked_report.loc[
                LABELS,
                key,
            ]
        )

        sub_class[f"{name}_drop"] = (
            sub_class[f"original_{name}"]
            - sub_class[f"masked_{name}"]
        )

    sub_class.to_csv(
        output_dir
        / "masking_subset_per_class_comparison.csv"
    )

    # --------------------------------------------------------
    # 19. SAVE ROW-LEVEL PREDICTIONS
    # --------------------------------------------------------

    rows = pd.DataFrame({

        "source_row_id":
            df.source_row_id,

        "true_label_id":
            y,

        "true_label_name":
            [LABELS[i] for i in y],

        "baseline_predicted_label_id":
            original_preds,

        "baseline_predicted_label_name":
            [
                LABELS[i] if i >= 0 else "invalid"
                for i in original_preds
            ],

        "baseline_generated_text":
            (
                saved["generated_text"].tolist()
                if "generated_text" in saved
                else [""] * len(df)
            ),

        "masked_predicted_label_id":
            masked_preds,

        "masked_predicted_label_name":
            [
                LABELS[i] if i >= 0 else "invalid"
                for i in masked_preds
            ],

        "masked_generated_text":
            generated,

        "is_modified_by_masking":
            modified,

        "tokenized_input_changed":
            effective,

        "prediction_changed":
            changed,

        "baseline_correct":
            before_correct,

        "masked_correct":
            after_correct,

        "transition_type":
            transitions,

        "text_clean":
            df.text_clean,

        "text_masked":
            df.text_masked,
    })

    rows.to_csv(
        output_dir / "masked_test_predictions.csv",
        index=False,
    )

    rows.loc[modified].to_csv(
        output_dir / "prediction_changes.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 20. UNMODIFIED PREDICTION VERIFICATION
    # --------------------------------------------------------

    unmodified_disagreements = int(
        (changed & ~modified).sum()
    )

    if unmodified_disagreements:

        warnings.warn(
            f"{unmodified_disagreements} unchanged "
            "sentences yielded different predictions. "
            "Verify prompt, checkpoint and "
            "generation settings."
        )

    # --------------------------------------------------------
    # 21. SAVE FULL TEST METRICS
    # --------------------------------------------------------

    save_json(
        output_dir / "masked_test_metrics.json",
        {

            **full_masked,

            "baseline_accuracy":
                full_original["accuracy"],

            "baseline_macro_f1":
                full_original["macro_f1"],

            "accuracy_drop":
                full_original["accuracy"]
                - full_masked["accuracy"],

            "macro_f1_drop":
                full_original["macro_f1"]
                - full_masked["macro_f1"],

            "total_samples":
                len(df),

            "modified_samples":
                int(modified.sum()),

            "modified_percentage":
                float(modified.mean() * 100),

            "tokenized_input_changed":
                int(effective.sum()),

            "unmodified_prediction_disagreements":
                unmodified_disagreements,

            "runtime_seconds":
                elapsed,

            "inference_ms_per_sample":
                elapsed / len(df) * 1000,
        },
    )

    # --------------------------------------------------------
    # 22. SAVE MODIFIED SUBSET METRICS
    # --------------------------------------------------------

    save_json(
        output_dir / "masking_subset_metrics.json",
        {

            "n":
                int(modified.sum()),

            "original":
                sub_original,

            "masked":
                sub_masked,

            "accuracy_drop":
                sub_original["accuracy"]
                - sub_masked["accuracy"],

            "macro_f1_drop":
                sub_original["macro_f1"]
                - sub_masked["macro_f1"],

            "tokenized_input_changed":
                int(effective.sum()),

            "modified_but_truncated_away":
                int((modified & ~effective).sum()),

            "predictions_changed":
                int(changed[modified].sum()),

            "predictions_changed_percentage":
                float(
                    changed[modified].mean() * 100
                ),

            "correct_to_incorrect":
                int((
                    before_correct
                    & ~after_correct
                    & modified
                ).sum()),

            "incorrect_to_correct":
                int((
                    ~before_correct
                    & after_correct
                    & modified
                ).sum()),

            "stayed_correct":
                int((
                    before_correct
                    & after_correct
                    & modified
                ).sum()),

            "stayed_incorrect":
                int((
                    ~before_correct
                    & ~after_correct
                    & modified
                ).sum()),

            "invalid_generated_labels":
                sub_masked["invalid_generated_labels"],
        },
    )

    # --------------------------------------------------------
    # 23. FINAL CONSOLE REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 64)
    print("FLAN-T5 KEYWORD-MASKING RESULTS")
    print("=" * 64)

    for name, original, masked, n in (

        (
            "FULL TEST",
            full_original,
            full_masked,
            len(df),
        ),

        (
            "MODIFIED SUBSET",
            sub_original,
            sub_masked,
            int(modified.sum()),
        ),

    ):

        print(
            f"\n{name} ({n:,} examples)"
        )

        print(
            f"Original Macro-F1: "
            f"{original['macro_f1']:.4f}"
        )

        print(
            f"Masked Macro-F1:   "
            f"{masked['macro_f1']:.4f}"
        )

        print(
            f"Macro-F1 drop:     "
            f"{original['macro_f1'] - masked['macro_f1']:+.4f}"
        )

        print(
            f"Original accuracy: "
            f"{original['accuracy']:.4f}"
        )

        print(
            f"Masked accuracy:   "
            f"{masked['accuracy']:.4f}"
        )

        print(
            f"Invalid labels:    "
            f"{masked['invalid_generated_labels']}"
        )

    print(
        "\nModified-input prediction changes:",
        int(changed[modified].sum()),
    )

    print(
        "Correct -> incorrect:",
        int((
            before_correct
            & ~after_correct
            & modified
        ).sum()),
    )

    print(
        "Incorrect -> correct:",
        int((
            ~before_correct
            & after_correct
            & modified
        ).sum()),
    )

    print(
        "Unmodified-input disagreements:",
        unmodified_disagreements,
    )

    print(
        f"Inference runtime: {elapsed:.2f} s"
    )

    print(
        f"Results saved to: {output_dir}"
    )


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
    )

    p.add_argument(
        "--test-path",
        type=Path,
        default=TEST_PATH,
    )

    p.add_argument(
        "--baseline-dir",
        type=Path,
        default=BASELINE_DIR,
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    p.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    args = p.parse_args()

    evaluate(
        args.model_dir,
        args.test_path,
        args.baseline_dir,
        args.output_dir,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
