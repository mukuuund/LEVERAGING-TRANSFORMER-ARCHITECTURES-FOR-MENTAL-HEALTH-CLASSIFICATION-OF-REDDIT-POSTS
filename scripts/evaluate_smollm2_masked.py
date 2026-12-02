
r"""Keyword-masking evaluation for the trained SmolLM2-135M model.

Run manually from the project root:
    .\.venv\Scripts\python.exe scripts\evaluate_smollm2_masked.py

Inference only. Does not retrain the model.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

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
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/smollm2_135m_baseline/final"
TEST_PATH = ROOT / "processed/test_clean.parquet"
BASELINE_DIR = ROOT / "results/smollm2_135m_baseline"
OUTPUT_DIR = ROOT / "results/smollm2_keyword_masking"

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
MAX_LENGTH = 512
BATCH_SIZE = 2


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def scores(y_true, y_pred):

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABEL_IDS,
            average="macro",
            zero_division=0,
        )
    )

    weighted_p, weighted_r, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABEL_IDS,
            average="weighted",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
    }


def class_report(y_true, y_pred):

    report = classification_report(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    return pd.DataFrame(report).T


# ============================================================
# PLOTTING
# ============================================================

def plot_f1(original_report, masked_report, path, title):

    x = np.arange(len(LABELS))

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        x - 0.2,
        original_report.loc[LABELS, "f1-score"],
        0.4,
        label="Original",
    )

    ax.bar(
        x + 0.2,
        masked_report.loc[LABELS, "f1-score"],
        0.4,
        label="Masked",
    )

    ax.set_xticks(x, LABELS, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Score")
    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(y_true, y_pred, path):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABEL_IDS,
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(
        LABEL_IDS,
        LABELS,
        rotation=40,
        ha="right",
    )

    ax.set_yticks(LABEL_IDS, LABELS)

    ax.set(
        xlabel="Predicted Label",
        ylabel="True Label",
        title="SmolLM2 Keyword-Masked Confusion Matrix",
    )

    threshold = matrix.max() / 2

    for i in LABEL_IDS:
        for j in LABEL_IDS:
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
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

    return matrix


# ============================================================
# BASELINE PREDICTION MATCHING
# ============================================================

def align_baseline(test, baseline):

    required = {
        "source_row_id",
        "true_label_id",
        "predicted_label_id",
        "confidence",
    }

    missing = required - set(baseline.columns)

    if missing:
        raise ValueError(
            f"Missing baseline columns: {missing}"
        )

    if (
        test["source_row_id"].isna().any()
        or baseline["source_row_id"].isna().any()
    ):
        raise ValueError("Missing source_row_id values")

    if len(baseline) != len(test):
        raise ValueError(
            "Baseline and test row counts differ"
        )

    # Prefer matching using unique row identifiers.
    if (
        test["source_row_id"].is_unique
        and baseline["source_row_id"].is_unique
    ):

        aligned = (
            baseline
            .set_index("source_row_id")
            .reindex(test["source_row_id"])
            .reset_index()
        )

        if aligned["predicted_label_id"].isna().any():
            raise ValueError(
                "Some test IDs are missing from baseline"
            )

    else:
        # The baseline script saves predictions in test
        # dataset order. For duplicate IDs, allow matching
        # only when that original ordering is preserved.

        if not np.array_equal(
            test["source_row_id"].to_numpy(),
            baseline["source_row_id"].to_numpy(),
        ):
            raise ValueError(
                "Duplicate IDs with different row ordering"
            )

        warnings.warn(
            "Duplicate IDs found. Using verified row order."
        )

        aligned = baseline.reset_index(drop=True)

    for col in (
        "true_label_id",
        "predicted_label_id",
    ):
        aligned[col] = (
            pd.to_numeric(aligned[col], errors="raise")
            .astype(int)
        )

    if not np.array_equal(
        aligned["true_label_id"].to_numpy(),
        test["label"].to_numpy(),
    ):
        raise ValueError(
            "Baseline labels do not match test labels"
        )

    if not aligned["predicted_label_id"].isin(
        LABEL_IDS
    ).all():
        raise ValueError(
            "Unexpected baseline prediction labels"
        )

    return aligned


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
        raise ValueError("Batch size must be positive")

    print("=" * 65)
    print("SMOLLM2-135M KEYWORD MASKING EXPERIMENT")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. CHECK REQUIRED FILES
    # --------------------------------------------------------

    baseline_metrics_path = (
        baseline_dir / "test_metrics.json"
    )

    baseline_predictions_path = (
        baseline_dir
        / "predictions"
        / "test_predictions.csv"
    )

    for path in (
        model_dir,
        test_path,
        baseline_metrics_path,
        baseline_predictions_path,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required path missing: {path}"
            )

    # --------------------------------------------------------
    # 2. LOAD TEST DATASET
    # --------------------------------------------------------

    df = pd.read_parquet(
        test_path
    ).reset_index(drop=True)

    required_columns = {
        "source_row_id",
        "label",
        "text_clean",
        "text_masked",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing test columns: {missing}"
        )

    if len(df) != 5250:
        raise ValueError(
            f"Expected 5,250 samples, got {len(df)}"
        )

    for column in ("text_clean", "text_masked"):

        valid = df[column].map(
            lambda x: (
                isinstance(x, str)
                and bool(x.strip())
            )
        )

        if not valid.all():
            raise ValueError(
                f"Invalid text in {column}"
            )

    if df["label"].isna().any():
        raise ValueError("Missing labels")

    df["label"] = df["label"].astype(int)

    if not df["label"].isin(LABEL_IDS).all():
        raise ValueError("Invalid label IDs")

    df["source_row_id"] = (
        df["source_row_id"].astype("string")
    )

    # Identify sentences actually changed by masking.
    modified = (
        df["text_clean"]
        .ne(df["text_masked"])
        .to_numpy(dtype=bool)
    )

    if not modified.any():
        raise ValueError(
            "No sentences were modified by masking"
        )

    print(f"Total samples: {len(df):,}")
    print(f"Masked samples: {modified.sum():,}")
    print(
        f"Masked percentage: {modified.mean() * 100:.2f}%"
    )

    # --------------------------------------------------------
    # 3. LOAD EXISTING BASELINE PREDICTIONS
    # --------------------------------------------------------

    baseline = pd.read_csv(
        baseline_predictions_path,
        dtype={"source_row_id": "string"},
    )

    baseline = align_baseline(df, baseline)

    gold = df["label"].to_numpy(dtype=int)

    original_pred = (
        baseline["predicted_label_id"]
        .to_numpy(dtype=int)
    )

    original_conf = (
        baseline["confidence"]
        .to_numpy(dtype=float)
    )

    original_scores = scores(gold, original_pred)

    with baseline_metrics_path.open(
        encoding="utf-8"
    ) as file:
        saved_metrics = json.load(file)

    # Verify existing saved baseline metrics.
    for metric in ("accuracy", "macro_f1"):

        saved_value = saved_metrics.get(
            "eval_" + metric,
            saved_metrics.get(metric),
        )

        if (
            saved_value is None
            or abs(
                float(saved_value)
                - original_scores[metric]
            ) > 1e-3
        ):
            raise ValueError(
                f"Inconsistent baseline metric: {metric}"
            )

    print(
        f"Baseline Macro-F1: "
        f"{original_scores['macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # 4. LOAD FINE-TUNED MODEL
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )
    else:
        print("Device: CPU")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir)
    )

    if tokenizer.pad_token_id is None:

        if tokenizer.eos_token_id is None:
            raise ValueError(
                "Tokenizer has no PAD or EOS token"
            )

        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(model_dir),
            dtype=torch.float32,
        )
        .to(device)
    )

    model.config.use_cache = False
    model.eval()

    if model.config.num_labels != len(LABELS):
        raise ValueError(
            "Saved model has incorrect number of labels"
        )

    for i, expected in enumerate(LABELS):

        actual = model.config.id2label.get(
            i,
            model.config.id2label.get(str(i)),
        )

        if str(actual).lower() != expected:
            raise ValueError(
                f"Class {i}: expected {expected}, "
                f"got {actual}"
            )

    if (
        model.config.pad_token_id
        != tokenizer.pad_token_id
    ):
        raise ValueError(
            "Model and tokenizer PAD IDs disagree"
        )

    # --------------------------------------------------------
    # 5. INFERENCE ON MASKED TEXT ONLY
    # --------------------------------------------------------

    predictions = []
    confidences = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    iterator = tqdm(
        range(0, len(df), batch_size),
        desc="Masked Test Evaluation",
        unit="batch",
    )

    for start in iterator:

        texts = (
            df["text_masked"]
            .iloc[start:start + batch_size]
            .tolist()
        )

        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        try:

            with torch.inference_mode():

                if device.type == "cuda":

                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                    ):
                        logits = model(**tokens).logits

                else:
                    logits = model(**tokens).logits

                probabilities = torch.softmax(
                    logits.float(),
                    dim=-1,
                )

            predictions.extend(
                probabilities.argmax(
                    dim=-1
                ).cpu().tolist()
            )

            confidences.extend(
                probabilities.max(
                    dim=-1
                ).values.cpu().tolist()
            )

        except torch.cuda.OutOfMemoryError as exc:

            raise RuntimeError(
                "CUDA out of memory. "
                "Run again with --batch-size 1"
            ) from exc

        del tokens, logits, probabilities

    if device.type == "cuda":
        torch.cuda.synchronize()

    duration = time.perf_counter() - start_time

    masked_pred = np.asarray(
        predictions,
        dtype=int,
    )

    masked_conf = np.asarray(
        confidences,
        dtype=float,
    )

    if len(masked_pred) != len(df):
        raise RuntimeError(
            "Prediction count mismatch"
        )

    print(
        f"Inference completed in {duration:.2f} seconds"
    )

    # --------------------------------------------------------
    # 6. CALCULATE FULL TEST METRICS
    # --------------------------------------------------------

    full_original = scores(
        gold,
        original_pred,
    )

    full_masked = scores(
        gold,
        masked_pred,
    )

    # --------------------------------------------------------
    # 7. CALCULATE MASKED SUBSET METRICS
    # --------------------------------------------------------

    subset_original = scores(
        gold[modified],
        original_pred[modified],
    )

    subset_masked = scores(
        gold[modified],
        masked_pred[modified],
    )

    # --------------------------------------------------------
    # 8. PREPARE RESULT DIRECTORIES
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plots_dir = output_dir / "plots"

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 9. CLASSIFICATION REPORTS
    # --------------------------------------------------------

    original_report = class_report(
        gold,
        original_pred,
    )

    masked_report = class_report(
        gold,
        masked_pred,
    )

    subset_original_report = class_report(
        gold[modified],
        original_pred[modified],
    )

    subset_masked_report = class_report(
        gold[modified],
        masked_pred[modified],
    )

    masked_report.to_csv(
        output_dir / "masked_classification_report.csv"
    )

    # --------------------------------------------------------
    # 10. CONFUSION MATRIX
    # --------------------------------------------------------

    matrix = plot_confusion(
        gold,
        masked_pred,
        plots_dir / "masked_confusion_matrix.png",
    )

    pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    ).to_csv(
        output_dir / "masked_confusion_matrix.csv"
    )

    # --------------------------------------------------------
    # 11. SEPARATE COMPARISON GRAPHS
    # --------------------------------------------------------

    plot_f1(
        original_report,
        masked_report,
        plots_dir / "full_test_per_class_f1.png",
        "Original vs Masked: Full Test Set",
    )

    plot_f1(
        subset_original_report,
        subset_masked_report,
        plots_dir / "modified_subset_per_class_f1.png",
        "Original vs Masked: Modified Subset",
    )

    # --------------------------------------------------------
    # 12. ANALYZE PREDICTION CHANGES
    # --------------------------------------------------------

    changed = original_pred != masked_pred

    before_correct = original_pred == gold
    after_correct = masked_pred == gold

    transition = np.select(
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

    prediction_rows = pd.DataFrame({

        "source_row_id":
            df["source_row_id"],

        "true_label_id":
            gold,

        "true_label_name":
            [LABELS[i] for i in gold],

        "baseline_predicted_label_id":
            original_pred,

        "baseline_predicted_label_name":
            [LABELS[i] for i in original_pred],

        "masked_predicted_label_id":
            masked_pred,

        "masked_predicted_label_name":
            [LABELS[i] for i in masked_pred],

        "baseline_confidence":
            original_conf,

        "masked_confidence":
            masked_conf,

        "is_modified_by_masking":
            modified,

        "prediction_changed":
            changed,

        "baseline_correct":
            before_correct,

        "masked_correct":
            after_correct,

        "transition_type":
            transition,

        "text_clean":
            df["text_clean"],

        "text_masked":
            df["text_masked"],
    })

    prediction_rows.to_csv(
        output_dir / "masked_test_predictions.csv",
        index=False,
    )

    prediction_rows.loc[modified].to_csv(
        output_dir / "prediction_changes.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 13. PER-CLASS SUBSET COMPARISON
    # --------------------------------------------------------

    subset_per_class = pd.DataFrame({

        "support":
            subset_original_report.loc[
                LABELS, "support"
            ].astype(int),

        "original_precision":
            subset_original_report.loc[
                LABELS, "precision"
            ],

        "masked_precision":
            subset_masked_report.loc[
                LABELS, "precision"
            ],

        "original_recall":
            subset_original_report.loc[
                LABELS, "recall"
            ],

        "masked_recall":
            subset_masked_report.loc[
                LABELS, "recall"
            ],

        "original_f1":
            subset_original_report.loc[
                LABELS, "f1-score"
            ],

        "masked_f1":
            subset_masked_report.loc[
                LABELS, "f1-score"
            ],
    })

    subset_per_class["f1_drop"] = (
        subset_per_class["original_f1"]
        - subset_per_class["masked_f1"]
    )

    subset_per_class.to_csv(
        output_dir
        / "masking_subset_per_class_comparison.csv"
    )

    # --------------------------------------------------------
    # 14. BASELINE VS MASKED COMPARISON
    # --------------------------------------------------------

    comparison = []

    for scope, count, original, masked in (

        (
            "full_test",
            len(df),
            full_original,
            full_masked,
        ),

        (
            "modified_subset",
            int(modified.sum()),
            subset_original,
            subset_masked,
        ),
    ):

        for metric in original:

            comparison.append({

                "scope": scope,
                "n": count,
                "metric": metric,

                "original":
                    original[metric],

                "masked":
                    masked[metric],

                "drop_original_minus_masked":
                    original[metric] - masked[metric],
            })

    pd.DataFrame(comparison).to_csv(
        output_dir / "baseline_vs_masked_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 15. VERIFY UNMODIFIED PREDICTIONS
    # --------------------------------------------------------

    unmodified_differences = int(
        (changed & ~modified).sum()
    )

    if unmodified_differences:

        warnings.warn(
            f"{unmodified_differences} unmodified inputs "
            "have different predictions from the baseline. "
            "Check model checkpoint, precision, and "
            "preprocessing consistency before interpreting "
            "the performance drop."
        )

    # --------------------------------------------------------
    # 16. SAVE FULL TEST METRICS
    # --------------------------------------------------------

    full_results = {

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

        "unmodified_prediction_disagreements":
            unmodified_differences,

        "runtime_seconds":
            duration,
    }

    with (
        output_dir / "masked_test_metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            full_results,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # 17. SAVE MODIFIED SUBSET METRICS
    # --------------------------------------------------------

    subset_results = {

        "n":
            int(modified.sum()),

        "original":
            subset_original,

        "masked":
            subset_masked,

        "accuracy_drop":
            subset_original["accuracy"]
            - subset_masked["accuracy"],

        "macro_f1_drop":
            subset_original["macro_f1"]
            - subset_masked["macro_f1"],

        "prediction_changes":
            int(changed[modified].sum()),

        "prediction_changes_percentage":
            float(changed[modified].mean() * 100),

        "correct_to_incorrect":
            int(np.sum(
                before_correct[modified]
                & ~after_correct[modified]
            )),

        "incorrect_to_correct":
            int(np.sum(
                ~before_correct[modified]
                & after_correct[modified]
            )),

        "stayed_correct":
            int(np.sum(
                before_correct[modified]
                & after_correct[modified]
            )),

        "stayed_incorrect":
            int(np.sum(
                ~before_correct[modified]
                & ~after_correct[modified]
            )),
    }

    with (
        output_dir / "masking_subset_metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            subset_results,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # 18. FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("SMOLLM2 KEYWORD MASKING RESULTS")
    print("=" * 65)

    print("\nFULL TEST SET")

    print(
        "Original Macro-F1:",
        f"{full_original['macro_f1']:.4f}",
    )

    print(
        "Masked Macro-F1:",
        f"{full_masked['macro_f1']:.4f}",
    )

    print(
        "Macro-F1 Drop:",
        f"{full_original['macro_f1'] - full_masked['macro_f1']:+.4f}",
    )

    print(
        "Original Accuracy:",
        f"{full_original['accuracy']:.4f}",
    )

    print(
        "Masked Accuracy:",
        f"{full_masked['accuracy']:.4f}",
    )

    print("\nMODIFIED SUBSET")

    print(
        "Subset Size:",
        int(modified.sum()),
    )

    print(
        "Original Macro-F1:",
        f"{subset_original['macro_f1']:.4f}",
    )

    print(
        "Masked Macro-F1:",
        f"{subset_masked['macro_f1']:.4f}",
    )

    print(
        "Macro-F1 Drop:",
        f"{subset_original['macro_f1'] - subset_masked['macro_f1']:+.4f}",
    )

    print(
        "Predictions Changed:",
        subset_results["prediction_changes"],
    )

    print(
        "Correct -> Incorrect:",
        subset_results["correct_to_incorrect"],
    )

    print(
        "Incorrect -> Correct:",
        subset_results["incorrect_to_correct"],
    )

    print("\nResults saved to:")
    print(output_dir)

    print("=" * 65)


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
    )

    parser.add_argument(
        "--test-path",
        type=Path,
        default=TEST_PATH,
    )

    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=BASELINE_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    args = parser.parse_args()

    evaluate(
        args.model_dir,
        args.test_path,
        args.baseline_dir,
        args.output_dir,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
