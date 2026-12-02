# Comparative Analysis of Transformer Architectures for Eight-Class Mental Health Text Classification

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-green)
![Models](https://img.shields.io/badge/Models-6-blue)
![Classes](https://img.shields.io/badge/Classes-8-purple)
![Status](https://img.shields.io/badge/Status-Completed-success)

University Major-1 Research Project

A comparative study of Encoder-Only, Decoder-Only and Encoder-Decoder transformer architectures for mental health text classification, computational efficiency and robustness under keyword masking.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Implemented Models](#implemented-models)
- [System Workflow](#system-workflow)
- [Technologies Used](#technologies-used)
- [Experimental Setup](#experimental-setup)
- [Training Configuration](#training-configuration)
- [Model Evaluation](#model-evaluation)
- [Experimental Results](#experimental-results)
- [Computational Performance](#computational-performance)
- [Keyword Masking Experiment](#keyword-masking-experiment)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Installation and Setup](#installation-and-setup)
- [Model Training](#model-training)
- [Running the Keyword Masking Experiment](#running-the-keyword-masking-experiment)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)

---

## Project Overview

Social media platforms contain large amounts of textual data through which individuals express their emotions, experiences and mental health-related concerns.

However, identifying mental health-related categories from social media text is challenging due to informal language, overlapping linguistic patterns, class imbalance and context-dependent expressions.

This project presents an experimental Natural Language Processing (NLP) framework for classifying mental health-related social media text into eight categories.

Six pretrained transformer models representing three major architectural families are fine-tuned and evaluated using consistent dataset partitions.

The project additionally investigates whether these models depend heavily on explicit mental health condition-related keywords by conducting a keyword-masking ablation study.

The study focuses on three primary aspects:

- Classification performance
- Computational efficiency
- Robustness to keyword masking

All six models were trained and evaluated locally using an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB VRAM.

> **Disclaimer:** This project is intended for academic research and experimental text classification. It is not a clinical diagnostic system.

---

## Research Objectives

- Prepare and preprocess labelled mental health-related social media data.
- Develop an eight-class mental health text classification framework.
- Implement six pretrained transformer models across three architectural families.
- Compare Encoder-Only, Decoder-Only and Encoder-Decoder architectures.
- Evaluate classification performance using standard machine learning metrics.
- Analyze training duration, inference latency and computational requirements.
- Investigate model sensitivity to explicit condition-related keywords.
- Compare model performance before and after keyword masking.
- Identify the strengths, limitations and trade-offs of the implemented models.

### Research Question

How effectively can different transformer architectures classify mental health-related social media text, and how does removing explicit condition-related keywords affect their classification performance?

---

## Dataset

The project uses labelled mental health-related social media text, primarily obtained from Reddit.

The dataset was cleaned and divided into training, validation and testing partitions. Cross-partition overlaps were removed to reduce the risk of data leakage.

### Dataset Distribution

| Dataset Split | Number of Samples | Approximate Percentage |
|---|---:|---:|
| Training | 41,875 | 80% |
| Validation | 5,243 | 10% |
| Testing | 5,250 | 10% |
| **Total** | **52,368** | **100%** |

### Target Classes

The classification task consists of eight mutually exclusive categories.

| Class Label | Description |
|---|---|
| `adhd` | Attention-Deficit/Hyperactivity Disorder |
| `anxiety` | Anxiety-related discourse |
| `bipolar` | Bipolar Disorder-related discourse |
| `bpd` | Borderline Personality Disorder |
| `depression` | Depression-related discourse |
| `none` | General or non-condition-related text |
| `ocd` | Obsessive-Compulsive Disorder |
| `ptsd` | Post-Traumatic Stress Disorder |

The labels describe categories of textual content and do not establish clinical diagnoses.

### Test Set Class Distribution

| Class | Number of Samples |
|---|---:|
| ADHD | 785 |
| Anxiety | 697 |
| Bipolar | 443 |
| BPD | 708 |
| Depression | 613 |
| None | 867 |
| OCD | 509 |
| PTSD | 628 |
| **Total** | **5,250** |

### Data Preprocessing

The preprocessing pipeline includes:

- Text cleaning and preparation
- Removal of overlapping records across dataset partitions
- Label standardization
- Stratified dataset partitioning
- Model-specific tokenization
- Input padding and truncation
- Storage of processed datasets in Apache Parquet format

### Processed Dataset Files

| File | Description |
|---|---|
| `processed/train_clean.parquet` | Training dataset |
| `processed/validation_clean.parquet` | Validation dataset |
| `processed/test_clean.parquet` | Held-out testing dataset |

---

## Implemented Models

Six transformer models were selected to represent three major architectural families.

| Model | Architecture | Parameters | Maximum Sequence Length |
|---|---|---:|---:|
| BERT-base | Encoder-Only | 110M | 512 |
| RoBERTa-base | Encoder-Only | 125M | 512 |
| OPT-125M | Decoder-Only | 125.2M | 512 |
| SmolLM2-135M | Decoder-Only | 134.5M | 512 |
| T5-v1.1-Small | Encoder-Decoder | 76.9M | 128 |
| FLAN-T5-Small | Encoder-Decoder | 76.9M | 128 |

### Encoder-Only Models

- BERT-base
- RoBERTa-base

These models use bidirectional self-attention to generate contextual text representations. A sequence classification head produces predictions across the eight target categories.

### Decoder-Only Models

- OPT-125M
- SmolLM2-135M

These models use causal self-attention and are adapted for sequence classification using a classification head over the final non-padding token representation.

### Encoder-Decoder Models

- T5-v1.1-Small
- FLAN-T5-Small

These models implement classification as a text-to-text generation task, where the model generates the predicted class label.

T5 uses a concise task prefix, while FLAN-T5 uses an instruction-based prompt.

---

## System Workflow

```mermaid
flowchart TD
    A[Social Media Dataset] --> B[Data Cleaning and Preprocessing]
    B --> C[Training, Validation and Test Split]

    C --> D[Encoder-Only Models]
    C --> E[Decoder-Only Models]
    C --> F[Encoder-Decoder Models]

    D --> D1[BERT-base]
    D --> D2[RoBERTa-base]

    E --> E1[OPT-125M]
    E --> E2[SmolLM2-135M]

    F --> F1[T5-v1.1-Small]
    F --> F2[FLAN-T5-Small]

    D1 --> G[Model Fine-Tuning]
    D2 --> G
    E1 --> G
    E2 --> G
    F1 --> G
    F2 --> G

    G --> H[Baseline Evaluation]
    H --> I[Six-Model Performance Comparison]

    H --> J[Select Three Representative Models]
    J --> K[Keyword Masking Experiment]
    K --> L[Masked Text Evaluation]
    L --> M[Robustness Analysis]

    I --> N[Final Results and Conclusions]
    M --> N
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep learning and model fine-tuning |
| Hugging Face Transformers | Pretrained transformer models and tokenizers |
| Scikit-learn | Classification metrics and evaluation |
| Pandas | Dataset preparation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Experimental result visualization |
| Apache Parquet | Processed dataset storage |
| NVIDIA CUDA | GPU-accelerated computation |
| Jupyter Notebook | Exploratory data analysis |
| Git and GitHub | Version control and repository management |

---

## Experimental Setup

All experiments were conducted locally using consumer-grade computing hardware.

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Programming Language | Python 3.12 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU Memory | 4 GB VRAM |
| GPU Architecture | NVIDIA Ampere |
| GPU Acceleration | CUDA |
| Deep Learning Framework | PyTorch |
| Transformer Library | Hugging Face Transformers |
| Optimizer | AdamW |
| Training Method | Full Supervised Fine-Tuning |
| Evaluation Strategy | Fixed Train/Validation/Test Split |
| Primary Evaluation Metric | Macro-F1 |
| Random Seed | 42 |

Mixed-precision training, gradient accumulation and gradient checkpointing were utilized where required to manage limited GPU memory.

---

## Training Configuration

All six models were fine-tuned for three epochs using their respective pretrained weights.

| Configuration | Encoder-Only | Decoder-Only | Encoder-Decoder |
|---|---|---|---|
| Epochs | 3 | 3 | 3 |
| Optimizer | AdamW | AdamW | AdamW |
| Physical Batch Size | 2 | 2 | 1 |
| Gradient Accumulation | 8 | 8 | 8 |
| Effective Batch Size | 16 | 16 | 8 |
| Mixed Precision | FP16 | FP16 | BF16 |
| Maximum Sequence Length | 512 | 512 | 128 |
| Checkpoint Selection | Validation Macro-F1 | Validation Macro-F1 | Validation Macro-F1 |
| Random Seed | 42 | 42 | 42 |

### Training Features

- Full supervised fine-tuning
- Mixed-precision training
- Gradient accumulation
- Gradient checkpointing where required
- Learning-rate scheduling with warmup
- Periodic checkpoint saving
- Checkpoint-based training resumption
- Validation-based model selection

---

## Model Evaluation

All six transformer models were evaluated on the same held-out test dataset containing 5,250 samples.

The following metrics were used:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Macro Precision | Average precision across all classes |
| Macro Recall | Average recall across all classes |
| Macro-F1 | Equal-weighted average F1 across all classes |
| Weighted-F1 | F1-score weighted by class frequency |
| Per-Class F1 | Classification performance for individual categories |
| Confusion Matrix | Identification of inter-class classification errors |
| Training Duration | Computational cost of fine-tuning |
| Inference Latency | Average prediction time per sample |
| Invalid Prediction Rate | Validation of generated class labels |

Macro-F1 was selected as the primary metric because it assigns equal importance to all eight categories regardless of class frequency.

---

## Experimental Results

### Overall Six-Model Performance

| Model | Validation Macro-F1 | Test Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| BERT-base | 0.8551 | 84.97% | 0.8422 | 0.8406 | 0.8411 | 0.8500 |
| RoBERTa-base | **0.8618** | 85.24% | 0.8447 | 0.8430 | 0.8436 | 0.8526 |
| OPT-125M | 0.8552 | 85.14% | 0.8435 | 0.8414 | 0.8423 | 0.8512 |
| SmolLM2-135M | 0.8531 | **85.37%** | **0.8450** | **0.8450** | **0.8445** | **0.8535** |
| T5-v1.1-Small | 0.8016 | 81.03% | 0.8116 | 0.7970 | 0.8011 | 0.8118 |
| FLAN-T5-Small | 0.7966 | 80.08% | 0.7992 | 0.7874 | 0.7906 | 0.8014 |

### Performance Ranking

| Rank | Model | Test Macro-F1 |
|---:|---|---:|
| 1 | SmolLM2-135M | 0.8445 |
| 2 | RoBERTa-base | 0.8436 |
| 3 | OPT-125M | 0.8423 |
| 4 | BERT-base | 0.8411 |
| 5 | T5-v1.1-Small | 0.8011 |
| 6 | FLAN-T5-Small | 0.7906 |

SmolLM2-135M achieved the highest test accuracy and Macro-F1, while RoBERTa-base achieved the highest validation Macro-F1.

The small performance differences between the four encoder-only and decoder-only models should not be interpreted as statistically significant without further analysis.

### Per-Class F1-Score

| Class | BERT | RoBERTa | OPT | SmolLM2 | T5 | FLAN-T5 |
|---|---:|---:|---:|---:|---:|---:|
| ADHD | 0.8956 | **0.9066** | 0.8932 | 0.9043 | 0.8620 | 0.8416 |
| Anxiety | 0.7935 | 0.8081 | 0.8091 | **0.8128** | 0.7643 | 0.7473 |
| Bipolar | 0.7723 | 0.7767 | 0.7683 | **0.7813** | 0.7124 | 0.7089 |
| BPD | 0.7834 | 0.7811 | **0.7892** | 0.7861 | 0.7210 | 0.7061 |
| Depression | 0.7581 | **0.7678** | 0.7644 | 0.7662 | 0.7009 | 0.7009 |
| None | **0.9942** | 0.9914 | 0.9925 | 0.9925 | 0.9874 | 0.9880 |
| OCD | 0.8811 | 0.8809 | **0.8865** | 0.8724 | 0.8574 | 0.8350 |
| PTSD | **0.8509** | 0.8365 | 0.8351 | 0.8402 | 0.8034 | 0.7973 |

### Confusion Matrix Analysis

Confusion matrices were generated for all six models to examine classification errors.

Common misclassification patterns were observed between:

- Depression and Anxiety
- BPD and Depression
- Bipolar Disorder and Depression
- BPD and Anxiety

These errors may arise from overlapping linguistic patterns and similar descriptions of emotional experiences.

The `none` category achieved consistently high F1-scores across all six models.

Both encoder-decoder models generated valid class labels for all 5,250 test samples, resulting in a 0% invalid prediction rate.

---

## Computational Performance

Training duration and inference latency were evaluated alongside classification performance.

| Model | Training Duration | Inference Latency |
|---|---:|---:|
| BERT-base | 1 h 44 min | 12.4 ms/sample |
| RoBERTa-base | **1 h 42 min** | **12.1 ms/sample** |
| OPT-125M | 2 h 56 min | 27.7 ms/sample |
| SmolLM2-135M | 5 h 29 min | 27.7 ms/sample |
| T5-v1.1-Small | 6 h 32 min | 90.3 ms/sample |
| FLAN-T5-Small | 6 h 42 min | 85.8 ms/sample |

### Computational Observations

- RoBERTa-base achieved the shortest training duration and lowest inference latency.
- SmolLM2-135M achieved the highest classification performance but required longer training.
- Decoder-only models demonstrated competitive classification performance.
- Encoder-decoder models contained fewer parameters but required longer inference times.
- Autoregressive label generation contributed to the increased inference latency of T5 and FLAN-T5.
- All six models were successfully trained using a 4 GB laptop GPU.

These results demonstrate that parameter count alone does not determine computational efficiency.

---

## Keyword Masking Experiment

An additional ablation study was conducted to investigate the influence of explicit mental health condition-related keywords on model predictions.

### Selected Models

One representative model was selected from each architectural family.

| Architecture | Selected Model |
|---|---|
| Encoder-Only | RoBERTa-base |
| Decoder-Only | SmolLM2-135M |
| Encoder-Decoder | FLAN-T5-Small |

### Experimental Methodology

1. Prepare a list of explicit mental health condition-related keywords.
2. Identify test samples containing the selected keywords.
3. Mask the identified keywords in the test dataset.
4. Preserve the original ground-truth labels.
5. Evaluate the previously trained models without additional fine-tuning.
6. Compare original and masked classification performance.
7. Analyze changes in individual predictions.

### Illustrative Example

**Original Text:**

> My anxiety makes it difficult for me to attend social gatherings.

**Masked Text:**

> My [MASK] makes it difficult for me to attend social gatherings.

This example illustrates the masking concept. The experimental implementation is defined in the corresponding masking scripts.

### Masking Statistics

| Description | Number of Samples |
|---|---:|
| Total Test Samples | 5,250 |
| Modified Samples | 2,385 |
| Unmodified Samples | 2,865 |
| Percentage Modified | 45.43% |

Two evaluation settings were considered:

- **Full Test Set:** All 5,250 test samples.
- **Modified Subset:** Only the 2,385 samples affected by keyword masking.

### Full Test Set Results

| Model | Original Macro-F1 | Masked Macro-F1 | Macro-F1 Drop |
|---|---:|---:|---:|
| SmolLM2-135M | 0.8445 | **0.7241** | **0.1204** |
| RoBERTa-base | 0.8436 | 0.7059 | 0.1377 |
| FLAN-T5-Small | 0.7906 | 0.6467 | 0.1439 |

All three models demonstrated lower classification performance after keyword masking.

### Modified Subset Results

| Model | Original Macro-F1 | Masked Macro-F1 | Macro-F1 Drop |
|---|---:|---:|---:|
| SmolLM2-135M | 0.9335 | **0.6587** | **0.2749** |
| RoBERTa-base | 0.9157 | 0.6218 | 0.2939 |
| FLAN-T5-Small | 0.8265 | 0.5189 | 0.3076 |

The modified subset provides a more focused evaluation of masking effects because it excludes unchanged text samples.

Macro-F1 reductions are reported using the recorded experimental values. Minor differences may occur when subtracting rounded scores.

### Prediction Changes

| Model | Total Changed Predictions | Correct to Incorrect | Incorrect to Correct |
|---|---:|---:|---:|
| SmolLM2-135M | 730 | 649 | 46 |
| RoBERTa-base | 824 | 730 | 44 |
| FLAN-T5-Small | 813 | 738 | 34 |

For all three models, the number of correct predictions becoming incorrect was substantially higher than the number of incorrect predictions becoming correct.

Total changed predictions also include transitions between different incorrect class labels.

### Observed Robustness Ranking

| Rank | Model | Robustness to Keyword Masking |
|---:|---|---|
| 1 | SmolLM2-135M | Highest |
| 2 | RoBERTa-base | Intermediate |
| 3 | FLAN-T5-Small | Lowest |

SmolLM2-135M retained the highest masked Macro-F1 and experienced the smallest performance reduction in both evaluation settings.

### Input Length and Tokenization Analysis

| Model | Maximum Input Length | Modified Samples Affecting Tokenized Input |
|---|---:|---:|
| SmolLM2-135M | 512 | Not measured |
| RoBERTa-base | 512 | 2,372 / 2,385 |
| FLAN-T5-Small | 128 | 1,863 / 2,385 |

For FLAN-T5-Small, 522 modified samples produced identical tokenized inputs before and after keyword masking.

This indicates that masking some keywords did not alter the actual input visible to the model, highlighting the importance of sequence-length limitations.

---

## Key Findings

### 1. SmolLM2-135M Achieved the Highest Test Performance

SmolLM2-135M achieved:

- Test Accuracy: 85.37%
- Test Macro-F1: 0.8445
- Weighted-F1: 0.8535

It also demonstrated the highest observed robustness to keyword masking among the three selected models.

### 2. RoBERTa-base Offered the Best Computational Efficiency

RoBERTa-base achieved competitive classification performance while providing:

- Training Duration: Approximately 1 hour and 42 minutes
- Inference Latency: Approximately 12.1 ms/sample
- Validation Macro-F1: 0.8618

It provided a favorable balance between computational efficiency and classification performance.

### 3. Encoder-Decoder Models Demonstrated Computational Trade-Offs

T5 and FLAN-T5 contained fewer parameters than the encoder-only and decoder-only models but required longer inference times.

Both models generated valid output labels for every test sample.

### 4. Instruction Tuning Did Not Improve Classification Performance

T5-v1.1-Small achieved a Macro-F1 of 0.8011, while FLAN-T5-Small achieved 0.7906.

FLAN-T5's longer instruction prompt consumed approximately 49 tokens of its 128-token input budget, potentially reducing the amount of original text available for classification.

Prompt length, pretraining differences and input truncation may have contributed to the observed performance difference.

### 5. Explicit Condition Keywords Strongly Influence Predictions

All three models experienced substantial performance degradation after keyword masking.

On the modified subset, Macro-F1 decreased by approximately 0.27–0.31 points.

### 6. Classification Accuracy Does Not Guarantee Robustness

High performance on the original dataset does not necessarily imply reliable classification when explicit diagnostic terminology is unavailable.

The masking experiment demonstrates keyword sensitivity rather than directly measuring contextual understanding.

---

## Repository Structure

```text
Major - 1/
│
├── processed/
│   ├── train_clean.parquet
│   ├── validation_clean.parquet
│   └── test_clean.parquet
│
├── notebooks/
│   └── Exploratory data analysis notebooks
│
├── scripts/
│   ├── train_bert_baseline.py
│   ├── train_roberta_baseline.py
│   ├── train_opt125m.py
│   ├── train_smollm2_135m.py
│   ├── train_t5_small.py
│   ├── train_flan_t5_small.py
│   ├── evaluate_t5_small.py
│   ├── evaluate_roberta_masked.py
│   ├── evaluate_smollm2_masked.py
│   └── evaluate_flant5_masked.py
│
├── models/
│   ├── bert_baseline/
│   ├── roberta_baseline/
│   ├── opt_125m_baseline/
│   ├── smollm2_135m_baseline/
│   ├── t5_small_baseline/
│   └── flan_t5_small_baseline/
│
├── results/
│   ├── eda/
│   ├── bert_baseline/
│   ├── roberta_baseline/
│   ├── opt_125m_baseline/
│   ├── smollm2_135m_baseline/
│   ├── t5_small_baseline/
│   ├── flan_t5_small_baseline/
│   ├── Keyword masking evaluation results
│   ├── three_model_comparison.csv
│   ├── four_model_comparison.csv
│   ├── five_model_comparison.csv
│   └── six_model_comparison.csv
│
├── generate_notebook.py
├── generate_notebook_stage2.py
├── requirements.txt
├── .gitignore
└── README.md
```

The repository is organized into independent components for dataset preparation, model training, evaluation, checkpoint storage and comparative analysis.

Large model weights, training checkpoints and virtual environment files are maintained locally and excluded from version control where applicable.

---

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- CUDA-compatible NVIDIA GPU recommended
- Compatible NVIDIA GPU drivers
- Sufficient disk space for pretrained models and checkpoints

### 1. Clone the Repository

```bash
git clone <repository-url>
```

Navigate to the cloned project directory.

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ensure that the installed PyTorch build supports the CUDA version required by your GPU environment.

### 5. Verify GPU Availability

```python
import torch

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### 6. Prepare the Dataset

Ensure the following processed dataset files are available before starting training:

```text
processed/train_clean.parquet
processed/validation_clean.parquet
processed/test_clean.parquet
```

Dataset availability and redistribution depend on the original dataset usage permissions.

---

## Model Training

Each transformer model has an independent training script.

### BERT-base

```bash
python scripts/train_bert_baseline.py
```

### RoBERTa-base

```bash
python scripts/train_roberta_baseline.py
```

### OPT-125M

```bash
python scripts/train_opt125m.py
```

### SmolLM2-135M

```bash
python scripts/train_smollm2_135m.py
```

### T5-v1.1-Small

```bash
python scripts/train_t5_small.py
```

### FLAN-T5-Small

```bash
python scripts/train_flan_t5_small.py
```

### Smoke Testing

Smoke tests can be used to verify model loading, forward and backward passes, and GPU compatibility before full training.

```bash
python scripts/train_bert_baseline.py --smoke-test-only
python scripts/train_roberta_baseline.py --smoke-test-only
python scripts/train_opt125m.py --smoke-test-only
python scripts/train_smollm2_135m.py --smoke-test-only
python scripts/train_t5_small.py --smoke-test-only
python scripts/train_flan_t5_small.py --smoke-test-only
```

### Resume Interrupted Training

For example, FLAN-T5-Small training can be resumed from an existing checkpoint using:

```bash
python scripts/train_flan_t5_small.py --resume
```

### Evaluate Existing Checkpoints

T5-v1.1-Small:

```bash
python scripts/evaluate_t5_small.py --split test --model-dir models/t5_small_baseline/final
```

FLAN-T5-Small:

```bash
python scripts/train_flan_t5_small.py --mode test
```

Saved model checkpoints must be available locally for checkpoint-based evaluation.

---

## Running the Keyword Masking Experiment

The keyword-masking scripts evaluate previously trained models on modified test samples without additional fine-tuning.

### RoBERTa-base

```bash
python scripts/evaluate_roberta_masked.py
```

### SmolLM2-135M

```bash
python scripts/evaluate_smollm2_masked.py
```

### FLAN-T5-Small

```bash
python scripts/evaluate_flant5_masked.py
```

The masking evaluation produces comparative results for:

- Original test performance
- Masked test performance
- Modified subset performance
- Macro-F1 reduction
- Prediction changes
- Classification reports and confusion matrices

The recorded results are maintained in the corresponding evaluation directories.

---

## Experimental Outputs

The experimental framework produces and maintains outputs such as:

- Dataset distribution visualizations
- Model training loss graphs
- Validation performance graphs
- Classification reports
- Confusion matrices
- Model comparison tables
- Training duration comparisons
- Inference latency comparisons
- Original versus masked performance comparisons
- Macro-F1 reduction graphs
- Prediction transition analysis

The consolidated six-model comparison is available at:

```text
results/six_model_comparison.csv
```

---

## Limitations

- The project uses social media text rather than clinically verified patient records.
- Dataset labels may not reflect an individual's actual mental health condition.
- Informal language and overlapping emotional expressions can cause classification errors.
- Class imbalance may influence model performance.
- Maximum input lengths vary across the implemented architectures.
- Longer posts may lose important information due to truncation.
- Keyword masking removes potentially meaningful textual information.
- Keyword masking does not directly establish contextual understanding.
- Only one representative model from each architecture was evaluated under keyword masking.
- Differences in model size, pretraining and prediction mechanisms limit architecture-level generalizations.
- Evaluation was performed using a fixed held-out dataset rather than K-Fold Cross-Validation.
- Statistical significance and external dataset generalization require further investigation.

---

## Future Scope

Potential extensions of the project include:

- Evaluating larger and more diverse transformer models.
- Performing K-Fold Cross-Validation.
- Evaluating robustness across all six implemented models.
- Exploring semantic filtering and contextual feature extraction.
- Investigating per-class performance degradation after keyword masking.
- Evaluating paraphrasing, spelling variations and indirect condition-related expressions.
- Comparing models using consistent maximum input lengths.
- Exploring longer-context transformer architectures.
- Applying paired bootstrap confidence intervals and statistical significance tests.
- Evaluating multilingual mental health-related datasets.
- Exploring explainable AI techniques for model interpretation.
- Investigating parameter-efficient fine-tuning techniques such as LoRA and QLoRA.

---

## Ethical Considerations

Mental health-related textual information is sensitive and must be handled responsibly.

The following considerations apply to the project:

- The system is intended for academic research and experimental classification.
- Predictions represent textual categories rather than confirmed psychiatric conditions.
- Model outputs should not be used to label or discriminate against individuals.
- Dataset privacy, usage permissions and applicable data-protection requirements must be respected.
- Classification errors and potential dataset biases must be considered.
- Experimental findings should not be generalized beyond the evaluated models and datasets.

The system must not be used as a substitute for professional mental health assessment, clinical diagnosis or medical advice.

---

## Conclusion

This project presents a comparative evaluation of six transformer models across Encoder-Only, Decoder-Only and Encoder-Decoder architectures for eight-class mental health text classification.

SmolLM2-135M achieved the highest observed classification performance, while RoBERTa-base provided a favorable balance between accuracy and computational efficiency.

The keyword-masking experiment demonstrated that explicit mental health condition-related terminology strongly influences model predictions. SmolLM2-135M exhibited the highest observed robustness, followed by RoBERTa-base and FLAN-T5-Small.

The findings highlight the importance of evaluating language models beyond conventional classification metrics by considering computational efficiency, keyword sensitivity and robustness.

The central contribution of this research is demonstrating that high classification accuracy does not necessarily guarantee robustness to the removal of explicit diagnostic keywords.

---

## References

1. Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.

2. Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach.

3. Zhang et al. (2022). OPT: Open Pre-trained Transformer Language Models.

4. Allal et al. (2025). SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model.

5. Raffel et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.

6. Chung et al. Scaling Instruction-Finetuned Language Models.

7. Hugging Face Transformers Documentation:
   https://huggingface.co/docs/transformers/

8. PyTorch Documentation:
   https://pytorch.org/docs/stable/

9. Scikit-learn Documentation:
   https://scikit-learn.org/

---

## Contributors

University Major-1 Research Project

Department of Computer Science and Engineering

Academic Year: 2026–2027

---

## Project Status

**Completed and Experimentally Evaluated**

- Dataset preparation completed
- Six transformer models implemented
- Full supervised fine-tuning completed
- Held-out test evaluation completed
- Computational performance analysis completed
- Keyword masking experiment completed
- Comparative result analysis completed
- Research documentation completed

---

Developed as part of an academic research project on Natural Language Processing, Transformer Architectures and Mental Health Text Classification.
