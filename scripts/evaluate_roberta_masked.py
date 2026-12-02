
r"""Evaluate the saved RoBERTa-base classifier on keyword-masked test text.

Run manually from the project root:
    .\.venv\Scripts\python.exe scripts\evaluate_roberta_masked.py

No training is performed. Existing baseline files are read, never overwritten.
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/roberta_baseline/final"
TEST_PATH = ROOT / "processed/test_clean.parquet"
BASELINE_DIR = ROOT / "results/roberta_baseline"
OUTPUT_DIR = ROOT / "results/roberta_keyword_masking"

LABELS = [
    "adhd", "anxiety", "bipolar", "bpd",
    "depression", "none", "ocd", "ptsd",
]

CLASS_IDS = list(range(len(LABELS)))
MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 2


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    """Use all eight classes for macro and weighted metrics."""

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Empty or mismatched truth/prediction arrays")

    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )

    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
    }


def classification_df(y_true, y_pred):

    return pd.DataFrame(
        classification_report(
            y_true,
            y_pred,
            labels=CLASS_IDS,
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
    ).T


# ============================================================
# MATCH ORIGINAL BASELINE PREDICTIONS
# ============================================================

def align_baseline(test_df, saved_df):
    """Align by unique IDs; otherwise require original row order."""

    required = {
        "source_row_id",
        "true_label_id",
        "predicted_label_id",
        "confidence",
    }

    missing = required - set(saved_df.columns)

    if missing:
        raise ValueError(
            f"Baseline predictions missing columns: {sorted(missing)}"
        )

    if len(test_df) != len(saved_df):
        raise ValueError(
            "Baseline predictions and test dataset have different sizes"
        )

    if (
        test_df.source_row_id.isna().any()
        or saved_df.source_row_id.isna().any()
    ):
        raise ValueError("Missing source_row_id in test or baseline")

    if (
        test_df.source_row_id.is_unique
        and saved_df.source_row_id.is_unique
    ):

        saved_df = (
            saved_df
            .set_index("source_row_id")
            .reindex(test_df.source_row_id)
            .reset_index()
        )

        if saved_df.predicted_label_id.isna().any():
            raise ValueError(
                "Some test IDs were not found in the baseline predictions"
            )

    else:

        if not np.array_equal(
            test_df.source_row_id.to_numpy(),
            saved_df.source_row_id.to_numpy(),
        ):
            raise ValueError(
                "Duplicate source IDs cannot be matched in a different order"
            )

        warnings.warn(
            "Duplicate source IDs: using verified original row order"
        )

        saved_df = saved_df.reset_index(drop=True)

    for col in ("true_label_id", "predicted_label_id"):
        saved_df[col] = pd.to_numeric(
            saved_df[col],
            errors="raise",
        ).astype(int)

    saved_df["confidence"] = pd.to_numeric(
        saved_df["confidence"],
        errors="raise",
    )

    if not np.array_equal(
        saved_df.true_label_id.to_numpy(),
        test_df.label.to_numpy(),
    ):
        raise ValueError(
            "Baseline true labels do not match the test dataset"
        )

    if not saved_df.predicted_label_id.isin(CLASS_IDS).all():
        raise ValueError(
            "Baseline contains invalid class IDs"
        )

    return saved_df


# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_f1(clean_report, masked_report, out_path, title):

    x = np.arange(len(LABELS))

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        x - 0.2,
        clean_report.loc[LABELS, "f1-score"].to_numpy(),
        width=0.4,
        label="Original",
    )

    ax.bar(
        x + 0.2,
        masked_report.loc[LABELS, "f1-score"].to_numpy(),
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
    ax.set_ylabel("F1-score")
    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion(y_true, y_pred, out_path):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_IDS,
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(
        CLASS_IDS,
        LABELS,
        rotation=40,
        ha="right",
    )

    ax.set_yticks(CLASS_IDS, LABELS)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("RoBERTa: Keyword-masked test confusion matrix")

    threshold = cm.max() / 2

    for i in CLASS_IDS:
        for j in CLASS_IDS:
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS,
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
        raise ValueError("--batch-size must be at least 1")

    metrics_path = baseline_dir / "test_metrics.json"

    predictions_path = (
        baseline_dir / "predictions/test_predictions.csv"
    )

    # --------------------------------------------------------
    # 1. CHECK REQUIRED FILES
    # --------------------------------------------------------

    for path in (
        model_dir,
        test_path,
        metrics_path,
        predictions_path,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required path: {path}"
            )

    if output_dir.resolve() == baseline_dir.resolve():
        raise ValueError(
            "Output directory cannot be the baseline directory"
        )

    # --------------------------------------------------------
    # 2. LOAD TEST DATA
    # --------------------------------------------------------

    df = pd.read_parquet(
        test_path
    ).reset_index(drop=True)

    required = {
        "source_row_id",
        "label",
        "text_clean",
        "text_masked",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing test columns: "
            f"{sorted(required - set(df.columns))}"
        )

    if len(df) != 5250:
        raise ValueError(
            f"Expected 5,250 test records, found {len(df):,}"
        )

    for col in ("text_clean", "text_masked"):

        valid = df[col].map(
            lambda s: (
                isinstance(s, str)
                and bool(s.strip())
            )
        )

        if not valid.all():
            raise ValueError(
                f"Empty or non-string entries in {col}"
            )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    if not df.label.isin(CLASS_IDS).all():
        raise ValueError(
            "Invalid ground-truth labels"
        )

    df["source_row_id"] = (
        df.source_row_id.astype("string")
    )

    # Determine which sentences were actually masked.

    modified = (
        df.text_clean
        .ne(df.text_masked)
        .to_numpy(dtype=bool)
    )

    if not modified.any():
        raise ValueError(
            "No actual keyword-masked sentences found"
        )

    # --------------------------------------------------------
    # 3. REUSE ORIGINAL BASELINE PREDICTIONS
    # --------------------------------------------------------

    baseline = pd.read_csv(
        predictions_path,
        dtype={"source_row_id": "string"},
    )

    baseline = align_baseline(
        df,
        baseline,
    )

    y_true = df.label.to_numpy(dtype=int)

    original_pred = (
        baseline.predicted_label_id
        .to_numpy(dtype=int)
    )

    original_conf = (
        baseline.confidence
        .to_numpy(dtype=float)
    )

    full_original = calculate_metrics(
        y_true,
        original_pred,
    )

    # --------------------------------------------------------
    # 4. VERIFY BASELINE METRICS
    # --------------------------------------------------------

    with metrics_path.open(encoding="utf-8") as f:
        saved_metrics = json.load(f)

    for metric in ("accuracy", "macro_f1"):

        expected = saved_metrics.get(
            f"eval_{metric}",
            saved_metrics.get(metric),
        )

        if expected is None or not np.isfinite(float(expected)):
            raise ValueError(
                f"Baseline {metric} missing or invalid"
            )

        if abs(
            float(expected) - full_original[metric]
        ) > 1e-3:

            raise ValueError(
                f"Baseline {metric} does not match saved predictions"
            )

    print("=" * 65)
    print("ROBERTA-BASE KEYWORD MASKING EVALUATION")

    print(f"Test examples: {len(df):,}")

    print(
        f"Actually masked: {modified.sum():,} "
        f"({modified.mean() * 100:.2f}%)"
    )

    print(
        f"Original Macro-F1: "
        f"{full_original['macro_f1']:.4f}"
    )

    # --------------------------------------------------------
    # 5. LOAD SAVED TOKENIZER AND MODEL
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        use_fast=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else "CPU"
        ),
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(model_dir),
            dtype=torch.float32,
        )
        .to(device)
    )

    model.eval()

    if model.config.num_labels != len(LABELS):
        raise ValueError(
            "Saved classifier does not have eight labels"
        )

    # Validate configured label names, if available.

    for i, expected in enumerate(LABELS):

        actual = str(
            model.config.id2label.get(
                i,
                model.config.id2label.get(str(i), ""),
            )
        ).lower()

        if (
            actual
            and actual != f"label_{i}"
            and actual != expected
        ):
            raise ValueError(
                f"Model class {i} is {actual!r}; "
                f"expected {expected!r}"
            )

    # --------------------------------------------------------
    # 6. CHECK TOKENIZATION IMPACT
    # --------------------------------------------------------

    effective = []

    for original, masked in tqdm(
        zip(df.text_clean, df.text_masked),
        total=len(df),
        desc="Token input check",
    ):

        if original == masked:
            effective.append(False)
            continue

        ids_clean = tokenizer(
            original,
            truncation=True,
            max_length=MAX_LENGTH,
        )["input_ids"]

        ids_masked = tokenizer(
            masked,
            truncation=True,
            max_length=MAX_LENGTH,
        )["input_ids"]

        effective.append(
            ids_clean != ids_masked
        )

    effective = np.asarray(
        effective,
        dtype=bool,
    )

    excluded_by_truncation = (
        modified & ~effective
    )

    print(
        f"Tokenized input changed: "
        f"{effective.sum():,}"
    )

    print(
        "Modified text but tokenized input unchanged: "
        f"{excluded_by_truncation.sum():,}"
    )

    # --------------------------------------------------------
    # 7. INFERENCE ON MASKED TEXT ONLY
    # --------------------------------------------------------

    predicted = []
    confidence = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    iterator = tqdm(
        range(0, len(df), batch_size),
        desc="Masked inference",
        unit="batch",
    )

    for offset in iterator:

        batch_texts = (
            df.text_masked
            .iloc[offset:offset + batch_size]
            .tolist()
        )

        tokens = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        try:

            with torch.inference_mode():

                if device.type == "cuda":

                    with torch.autocast(
                        "cuda",
                        dtype=torch.float16,
                    ):
                        logits = model(**tokens).logits

                else:
                    logits = model(**tokens).logits

                if not torch.isfinite(logits).all():
                    raise RuntimeError(
                        "Non-finite logits"
                    )

                probs = torch.softmax(
                    logits.float(),
                    dim=-1,
                )

                if not torch.isfinite(probs).all():
                    raise RuntimeError(
                        "Non-finite probabilities"
                    )

                predicted.extend(
                    probs.argmax(
                        dim=-1
                    ).cpu().tolist()
                )

                confidence.extend(
                    probs.max(
                        dim=-1
                    ).values.cpu().tolist()
                )

        except torch.cuda.OutOfMemoryError as exc:

            raise RuntimeError(
                "CUDA OOM; try --batch-size 1"
            ) from exc

        del tokens, logits, probs

    if device.type == "cuda":
        torch.cuda.synchronize()

    duration = time.perf_counter() - start

    masked_pred = np.asarray(
        predicted,
        dtype=int,
    )

    masked_conf = np.asarray(
        confidence,
        dtype=float,
    )

    if len(masked_pred) != len(df):
        raise RuntimeError(
            "Prediction count does not match test size"
        )

    # --------------------------------------------------------
    # 8. CALCULATE FULL TEST AND SUBSET METRICS
    # --------------------------------------------------------

    full_masked = calculate_metrics(
        y_true,
        masked_pred,
    )

    subset_original = calculate_metrics(
        y_true[modified],
        original_pred[modified],
    )

    subset_masked = calculate_metrics(
        y_true[modified],
        masked_pred[modified],
    )

    # --------------------------------------------------------
    # 9. CLASSIFICATION REPORTS
    # --------------------------------------------------------

    orig_report = classification_df(
        y_true,
        original_pred,
    )

    masked_report = classification_df(
        y_true,
        masked_pred,
    )

    orig_subset_report = classification_df(
        y_true[modified],
        original_pred[modified],
    )

    masked_subset_report = classification_df(
        y_true[modified],
        masked_pred[modified],
    )

    # --------------------------------------------------------
    # 10. ANALYZE PREDICTION CHANGES
    # --------------------------------------------------------

    changed = original_pred != masked_pred

    before_correct = original_pred == y_true
    after_correct = masked_pred == y_true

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

    unmodified_disagreements = int(
        (changed & ~modified).sum()
    )

    if unmodified_disagreements:

        warnings.warn(
            f"{unmodified_disagreements} unchanged sentences "
            "changed predictions; check checkpoint, tokenizer, "
            "batch behavior and FP16 settings."
        )

    # --------------------------------------------------------
    # 11. CREATE OUTPUT DIRECTORIES
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # --------------------------------------------------------
    # 12. SAVE CLASSIFICATION REPORTS AND PLOTS
    # --------------------------------------------------------

    masked_report.to_csv(
        output_dir / "masked_classification_report.csv"
    )

    plot_confusion(
        y_true,
        masked_pred,
        plots_dir / "masked_confusion_matrix.png",
    ).to_csv(
        output_dir / "masked_confusion_matrix.csv"
    )

    plot_f1(
        orig_report,
        masked_report,
        plots_dir / "full_test_per_class_f1.png",
        "RoBERTa: Full test (5,250 samples)",
    )

    plot_f1(
        orig_subset_report,
        masked_subset_report,
        plots_dir / "modified_subset_per_class_f1.png",
        "RoBERTa: Actually modified subset",
    )

    # --------------------------------------------------------
    # 13. PER-CLASS MODIFIED-SUBSET COMPARISON
    # --------------------------------------------------------

    subset_comparison = pd.DataFrame(
        index=LABELS
    )

    subset_comparison.index.name = "class"

    subset_comparison["support"] = (
        orig_subset_report.loc[
            LABELS, "support"
        ].astype(int)
    )

    for src, dst in (
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1-score", "f1"),
    ):

        subset_comparison[f"original_{dst}"] = (
            orig_subset_report.loc[LABELS, src]
        )

        subset_comparison[f"masked_{dst}"] = (
            masked_subset_report.loc[LABELS, src]
        )

        subset_comparison[f"{dst}_drop"] = (
            subset_comparison[f"original_{dst}"]
            - subset_comparison[f"masked_{dst}"]
        )

    subset_comparison.to_csv(
        output_dir / "masking_subset_per_class_comparison.csv"
    )

    # --------------------------------------------------------
    # 14. ORIGINAL VS MASKED METRIC COMPARISON
    # --------------------------------------------------------

    compare_rows = []

    for scope, orig, msk, n in (
        ("full_test", full_original, full_masked, len(df)),
        (
            "modified_subset",
            subset_original,
            subset_masked,
            int(modified.sum()),
        ),
    ):

        for metric in orig:

            compare_rows.append({
                "scope": scope,
                "n": n,
                "metric": metric,
                "original": orig[metric],
                "masked": msk[metric],
                "drop_original_minus_masked": (
                    orig[metric] - msk[metric]
                ),
            })

    pd.DataFrame(compare_rows).to_csv(
        output_dir / "baseline_vs_masked_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 15. SAVE INDIVIDUAL PREDICTIONS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({

        "source_row_id":
            df.source_row_id,

        "true_label_id":
            y_true,

        "true_label_name":
            [LABELS[i] for i in y_true],

        "baseline_predicted_label_id":
            original_pred,

        "baseline_predicted_label_name":
            [LABELS[i] for i in original_pred],

        "baseline_confidence":
            original_conf,

        "masked_predicted_label_id":
            masked_pred,

        "masked_predicted_label_name":
            [LABELS[i] for i in masked_pred],

        "masked_confidence":
            masked_conf,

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

    predictions_df.to_csv(
        output_dir / "masked_test_predictions.csv",
        index=False,
    )

    predictions_df.loc[modified].to_csv(
        output_dir / "prediction_changes.csv",
        index=False,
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
            full_original["accuracy"] - full_masked["accuracy"],

        "macro_f1_drop":
            full_original["macro_f1"] - full_masked["macro_f1"],

        "total_samples":
            len(df),

        "modified_samples":
            int(modified.sum()),

        "modified_percentage":
            float(modified.mean() * 100),

        "tokenized_input_changed_samples":
            int(effective.sum()),

        "modified_but_tokenized_input_unchanged":
            int(excluded_by_truncation.sum()),

        "unmodified_prediction_disagreements":
            unmodified_disagreements,

        "runtime_seconds":
            duration,

        "avg_inference_ms_per_sample":
            duration * 1000 / len(df),
    }

    (
        output_dir / "masked_test_metrics.json"
    ).write_text(
        json.dumps(full_results, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 17. SAVE MODIFIED SUBSET METRICS
    # --------------------------------------------------------

    mask = modified

    subset_results = {

        "n":
            int(mask.sum()),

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

        "tokenized_input_changed_count":
            int(effective.sum()),

        "modified_but_tokenized_input_unchanged":
            int(excluded_by_truncation.sum()),

        "prediction_changes":
            int(changed[mask].sum()),

        "prediction_changes_percentage":
            float(changed[mask].mean() * 100),

        "correct_to_incorrect":
            int(
                (mask & before_correct & ~after_correct).sum()
            ),

        "incorrect_to_correct":
            int(
                (mask & ~before_correct & after_correct).sum()
            ),

        "stayed_correct":
            int(
                (mask & before_correct & after_correct).sum()
            ),

        "stayed_incorrect":
            int(
                (mask & ~before_correct & ~after_correct).sum()
            ),
    }

    (
        output_dir / "masking_subset_metrics.json"
    ).write_text(
        json.dumps(subset_results, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 18. FINAL CONSOLE RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("ROBERTA-BASE KEYWORD MASKING RESULTS")

    for title, n, orig, masked in (
        (
            "FULL TEST",
            len(df),
            full_original,
            full_masked,
        ),
        (
            "MODIFIED SUBSET",
            int(modified.sum()),
            subset_original,
            subset_masked,
        ),
    ):

        print(
            f"\n{title} ({n:,} sentences)"
        )

        print(
            f"Original Macro-F1: {orig['macro_f1']:.4f}"
        )

        print(
            f"Masked Macro-F1:   {masked['macro_f1']:.4f}"
        )

        print(
            f"Macro-F1 drop:     "
            f"{orig['macro_f1'] - masked['macro_f1']:+.4f}"
        )

        print(
            f"Original Accuracy: {orig['accuracy']:.4f}"
        )

        print(
            f"Masked Accuracy:   {masked['accuracy']:.4f}"
        )

    print(
        "\nPredictions changed in modified subset:",
        subset_results["prediction_changes"],
    )

    print(
        "Correct -> incorrect:",
        subset_results["correct_to_incorrect"],
    )

    print(
        "Incorrect -> correct:",
        subset_results["incorrect_to_correct"],
    )

    print(
        "Unmodified-input disagreements:",
        unmodified_disagreements,
    )

    print(
        f"Runtime: {duration:.2f} seconds"
    )

    print(
        f"Saved results to: {output_dir}"
    )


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
        default=DEFAULT_BATCH_SIZE,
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
