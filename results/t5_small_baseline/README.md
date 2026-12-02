# T5-v1.1-Small Baseline for Eight-Class Mental Health Text Classification

## Experiment Overview

This experiment implements **T5-v1.1-Small** (`google/t5-v1_1-small`), an encoder-decoder Transformer, as part of the university major research project comparing Transformer architectures (encoder-only, decoder-only, and encoder-decoder) for eight-class mental-health-related text classification.

- **Model Checkpoint:** `google/t5-v1_1-small`
- **Architecture:** Encoder-Decoder Transformer
- **Parameter Count:** 76,961,152 parameters (~77M)
- **Task Formulation:** Text-to-text conditional generation
  - **Input Template:** `classify mental health: <text_clean>`
  - **Target Template:** `<label_name>` (e.g., `depression`, `anxiety`)
- **Target Classes (8 categories):**
  `adhd` (0), `anxiety` (1), `bipolar` (2), `bpd` (3), `depression` (4), `none` (5), `ocd` (6), `ptsd` (7)

---

## Dataset Configuration

The experiment strictly preserves the unified, leak-free benchmark splits:

| Split | Records | Format |
|---|---|---|
| Train | 41,875 | `processed/train_clean.parquet` |
| Validation | 5,243 | `processed/validation_clean.parquet` |
| Test | 5,250 | `processed/test_clean.parquet` |

---

## Hardware & Training Hyperparameters

Designed and verified for local execution on NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM):

| Parameter | Value | Rationale |
|---|---|---|
| **Per-Device Train Batch Size** | 1 | Fits comfortably within 4 GB VRAM |
| **Gradient Accumulation Steps** | 8 | Effective batch size = 8 |
| **Per-Device Eval Batch Size** | 2 | Accelerates generation evaluation |
| **Max Input Length** | 128 | Encompasses input text and prefix |
| **Max Target Length** | 16 | Sufficient for class label tokens (2–6 tokens) |
| **Learning Rate** | 3e-4 | Standard fine-tuning rate for T5 architectures |
| **Optimizer** | AdamW (`adamw_torch`) | Weight decay = 0.01 |
| **Warmup Ratio** | 0.06 | Linear schedule with warmup |
| **Precision** | **BFloat16 (BF16)** | Critical: T5 produces `NaN` in standard FP16; BF16 is fully stable on Ampere architecture |
| **Gradient Checkpointing** | Enabled | Minimizes peak activation VRAM |
| **Peak VRAM Consumption** | ~1.6 GB reserved | Safely below 4.0 GB VRAM boundary |
| **Best Model Metric** | Validation Macro-F1 | Selected strictly on validation split |

---

## Project Structure & Artifacts

```
Major - 1/
├── scripts/
│   ├── train_t5_small.py            # Complete training, validation, and evaluation pipeline
│   └── evaluate_t5_small.py         # Standalone test/validation evaluation script
├── models/
│   └── t5_small_baseline/
│       ├── checkpoints/             # Saved recovery checkpoints (checkpoint-*)
│       └── final/                   # Best checkpoint with tokenizer and configuration
└── results/
    ├── five_model_comparison.csv    # Cross-architecture comparison (BERT, RoBERTa, OPT, SmolLM2, T5)
    └── t5_small_baseline/
        ├── README.md                # This reproduction and documentation guide
        ├── experiment_config.json   # Full hyperparameter, environment, and run metadata
        ├── training_history.csv     # Step-by-step loss and evaluation history
        ├── validation_metrics.json  # Best validation performance metrics
        ├── test_metrics.json        # Test set performance metrics
        ├── test_classification_report.csv
        ├── test_confusion_matrix.csv
        ├── predictions/
        │   └── test_predictions.csv # Test predictions with confidence scores and validity flags
        └── plots/
            ├── training_loss.png
            ├── validation_loss.png
            ├── validation_accuracy.png
            ├── validation_macro_f1.png
            ├── test_confusion_matrix.png
            └── per_class_metrics.png
```

---

## Instructions to Run

### 1. Verify Pipeline (Smoke Test)
To execute the comprehensive 11-step diagnostic check without full training:
```powershell
.\.venv\Scripts\python.exe scripts\train_t5_small.py --smoke-test-only
```

### 2. Full Model Training & Evaluation
To launch full 3-epoch fine-tuning, best-checkpoint selection, and test evaluation:
```powershell
.\.venv\Scripts\python.exe scripts\train_t5_small.py
```

### 3. Standalone Model Evaluation
To evaluate any trained model checkpoint on the test set with confidence scoring:
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_t5_small.py --split test --model-dir models/t5_small_baseline/final
```

---

## Output Validation & Reproducibility Guarantees

- **No Overwriting:** All existing baseline scripts (`train_bert_baseline.py`, `train_roberta_baseline.py`, `train_opt125m.py`, `train_smollm2_135m.py`) and previous comparison tables remain unmodified.
- **Evaluation Strictness:** Validation macro-F1 plots strictly show validation metrics at epoch boundaries (1, 2, 3) without test leakage.
- **Invalid Label Tracking:** Generated labels not belonging to the 8 defined classes are mapped to `-1` and tracked via `invalid_generated_labels` and `invalid_rate`.

