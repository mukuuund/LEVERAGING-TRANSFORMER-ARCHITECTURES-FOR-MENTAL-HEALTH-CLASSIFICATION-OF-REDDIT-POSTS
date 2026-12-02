# Comparative Analysis of Transformer Architectures for Eight-Class Mental Health Text Classification

**University Major Research Project**  
*Benchmarking Encoder-Only, Decoder-Only, and Encoder-Decoder Deep Transformer Architectures on Multiclass Mental-Health-Related Social Media Discourse*

---

## 1. Executive Summary

This repository contains the complete experimental framework and empirical evaluation for an eight-class mental health text classification benchmark. The study investigates how architectural inductive biases—specifically comparing **Encoder-Only** (BERT, RoBERTa), **Decoder-Only** (OPT, SmolLM2), and **Encoder-Decoder** (T5-v1.1-Small, FLAN-T5-Small) Transformers—affect multi-class classification accuracy, per-condition discrimination, computational latency, and hardware feasibility when constrained to consumer-grade local hardware (NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM).

### Key Empirical Findings

1. **Top Overall Performance:** **SmolLM2-135M** (Decoder-only) achieved the highest overall test accuracy (**85.37%**) and test Macro-F1 (**0.8445**), demonstrating that modern decoder architectural refinements (Grouped-Query Attention, high-quality pretraining data) translate effectively into sequence classification tasks.
2. **Encoder Competitiveness:** **RoBERTa-base** (Encoder-only) followed closely with **85.24%** test accuracy and **0.8436** Macro-F1, while offering the lowest inference latency (**12.1 ms/sample**) and the fastest training convergence (**1.70 hours**).
3. **Generative Text-to-Text Tradeoffs:** Both encoder-decoder models (**T5-v1.1-Small** at **81.03%** accuracy / **0.8011** Macro-F1; **FLAN-T5-Small** at **80.08%** accuracy / **0.7906** Macro-F1) maintained a **0.0% invalid label rate** (100% adherence to allowed label grammar across all 5,250 test samples). However, their generative text-to-text formulation exhibited higher inference latency (~85–90 ms/sample) and lower boundary margin separation compared to discriminative classification heads.
4. **Instruction-Tuning Dynamics (T5-Small vs. FLAN-T5-Small):** Pretrained instruction fine-tuning in FLAN-T5-Small did not outperform standard T5-v1.1-Small under full in-domain fine-tuning ($\Delta = -1.05\%$ Macro-F1). This difference is primarily attributed to the **Instruction Token Tax**: formatting the prompt with explicit task instructions consumed 49 tokens out of the 128-token budget, leaving only 79 tokens for user text (compared to 123 tokens in T5-Small) and truncating clinically informative narrative content.
5. **Clinical Comorbidity Reflection:** Across all six architectures, misclassifications systematically mirrored clinical psychiatric comorbidity axes (Depression $\leftrightarrow$ Anxiety, BPD $\leftrightarrow$ Depression, Bipolar $\leftrightarrow$ Depression), whereas the healthy control class (`none`) achieved near-perfect discrimination (>0.987–0.994 F1).

---

## 2. Experimental Setup & Dataset Specification

### 2.1 Dataset Partitioning & Integrity
The benchmark utilizes a cleaned, strictly leak-free stratified split of mental health social media posts. All models were evaluated on the identical test split:

| Dataset Split | File Path | Record Count | Percentage | Integrity Verification |
|---|---|---|---|---|
| **Training** | `processed/train_clean.parquet` | 41,875 | 80.0% | Stratified; Cross-split overlaps removed |
| **Validation** | `processed/validation_clean.parquet` | 5,243 | 10.0% | Leak-free tuning set |
| **Test** | `processed/test_clean.parquet` | 5,250 | 10.0% | Strictly held-out test split |
| **Total** | | **52,368** | **100.0%** | Preprocessing hashes locked |

### 2.2 Target Taxonomy (8 Classes)
The task comprises eight mutually exclusive target categories derived from community discourse:
1. `adhd` (Attention-Deficit/Hyperactivity Disorder)
2. `anxiety` (Generalized Anxiety Disorder / Panic)
3. `bipolar` (Bipolar Disorder - depressive and manic cycles)
4. `bpd` (Borderline Personality Disorder / Emotion Dysregulation)
5. `depression` (Major Depressive Disorder)
6. `none` (Healthy control / everyday non-clinical discourse)
7. `ocd` (Obsessive-Compulsive Disorder)
8. `ptsd` (Post-Traumatic Stress Disorder)

*Important Disclaimer:* Predictions represent linguistic text classification labels from online self-reports, not formal clinical psychiatric diagnoses.

---

## 3. Essential Metrics for Model Comparison

Evaluation strictly prioritizes metrics that reflect both balanced per-class discrimination and practical deployability:

| Metric | Evaluation Priority | Research Significance |
|---|---|---|
| **Macro-F1** | Very High | Primary benchmark metric; computes unweighted average of F1 across all 8 classes to penalize models that sacrifice minority classes. |
| **Test Accuracy** | Very High | Overall percentage of correctly assigned samples across the entire 5,250 test cohort. |
| **Per-Class F1-Score** | Very High | Reveals model-specific strengths and blind spots across individual psychiatric conditions. |
| **Per-Class Recall** | Very High | Critical clinical sensitivity indicator: measures the percentage of true condition instances detected. |
| **Per-Class Precision** | Very High | Reliability indicator: measures how often a predicted condition is actually correct. |
| **Confusion Matrix** | Very High | Uncovers systematic inter-class boundary confusion and symptomatic overlaps. |
| **Weighted-F1** | High | Overall F1 score weighted by class prevalence in the test cohort. |
| **Macro Precision / Recall** | High | Macro-averaged indicators of overall precision-recall balance. |
| **Validation Loss** | Medium | Measures generalizability and convergence stability during training. |
| **Inference Latency** | Medium | Per-sample latency determining feasibility for real-time triage systems. |
| **Model Parameters** | Medium | Parameter count determining memory footprint and efficiency. |
| **GPU Memory Usage** | Medium | Peak VRAM consumption ensuring reproducibility on entry-level hardware (4GB limit). |
| **Training Duration** | Medium | Total wall-clock time required for 3 full fine-tuning epochs. |
| **Invalid Output Rate** | High (Generative) | For text-to-text models (T5, FLAN-T5), measures rate of generated text outside permitted label grammar. |

---

## 4. Multi-Model Experimental Results

### 4.1 Global Performance Comparison (6 Models)

All models were fine-tuned for 3 epochs with AdamW, linear learning-rate warmup schedules, and best-checkpoint selection based on Validation Macro-F1:

| Model | Architecture Family | Total Params | Max Seq Len | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Test Macro-P | Test Macro-R | Training Time | Inference Latency | Peak VRAM | Invalid Rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BERT-base** | Encoder-only | 110.0M | 512 | 0.8551 | 84.97% | 0.8411 | 0.8500 | 0.8422 | 0.8406 | 1h 44m (6,236s) | ~12.4 ms/sample | ~2.1 GB | 0.0% |
| **RoBERTa-base** | Encoder-only | 125.0M | 512 | **0.8618** | 85.24% | 0.8436 | 0.8526 | 0.8447 | 0.8430 | **1h 42m (6,109s)** | **~12.1 ms/sample** | ~2.2 GB | 0.0% |
| **OPT-125M** | Decoder-only | 125.2M | 512 | 0.8552 | 85.14% | 0.8423 | 0.8512 | 0.8435 | 0.8414 | 2h 56m (10,563s) | ~27.7 ms/sample | ~2.0 GB | 0.0% |
| **SmolLM2-135M** | Decoder-only | 134.5M | 512 | 0.8531 | **85.37%** | **0.8445** | **0.8535** | **0.8450** | **0.8450** | 5h 29m (19,754s) | ~27.7 ms/sample | ~2.0 GB | 0.0% |
| **T5-v1.1-Small** | Encoder-Decoder | **76.9M** | 128 | 0.8016 | 81.03% | 0.8011 | 0.8118 | 0.8116 | 0.7970 | 6h 32m (23,523s) | ~90.3 ms/sample | **~1.5 GB** | **0.0% (0/5,250)** |
| **FLAN-T5-Small** | Encoder-Decoder (Instruction) | **76.9M** | 128 | 0.7966 | 80.08% | 0.7906 | 0.8014 | 0.7992 | 0.7874 | 6h 42m (24,129s) | ~85.8 ms/sample | **~1.5 GB** | **0.0% (0/5,250)** |

---

### 4.2 Head-to-Head Analysis: T5-Small vs. FLAN-T5-Small

To test whether instruction pretraining improves in-domain psychiatric text classification, **FLAN-T5-Small** (`google/flan-t5-small`) was trained under identical hyperparameters (3 epochs, lr=3e-4, batch=1, grad_accum=8, BF16, RTX 3050):

| Metric | T5-v1.1-Small | FLAN-T5-Small | Difference ($\Delta = \text{FLAN} - \text{T5}$) | Percentage Change |
|---|---|---|---|---|
| **Parameters** | 76,961,152 | 76,961,152 | 0 | 0.0% |
| **Test Accuracy** | **81.03%** (0.810286) | 80.08% (0.800762) | -0.009524 | -0.95% |
| **Macro Precision** | **0.8116** (0.811590) | 0.7992 (0.799162) | -0.012428 | -1.24% |
| **Macro Recall** | **0.7970** (0.797007) | 0.7874 (0.787353) | -0.009654 | -0.97% |
| **Macro-F1** | **0.8011** (0.801098) | 0.7906 (0.790626) | -0.010472 | -1.05% |
| **Weighted-F1** | **0.8118** (0.811830) | 0.8014 (0.801407) | -0.010423 | -1.04% |
| **Test Loss** | **0.1879** | 0.2031 | +0.015186 | +8.08% |
| **Invalid Prediction Rate** | **0.0% (0/5,250)** | **0.0% (0/5,250)** | 0.000000 | 0.0% |
| **Inference Time / Sample** | 90.26 ms | **85.75 ms** | -4.51 ms | **-5.00% (Faster)** |
| **Total Training Runtime** | **6h 32m** (23,523s) | 6h 42m (24,129s) | +606s | +2.58% |

#### Key Insights from the T5 vs. FLAN-T5 Comparison:
1. **The Instruction Token Tax:** FLAN-T5 utilizes an instruction-style input prompt (`Classify the following mental health text into exactly one category: adhd, anxiety, bipolar, bpd, depression, none, ocd, ptsd. Return only the category name. Text: `), which consumes **49 tokens**. Under a fixed budget of `MAX_INPUT = 128`, only **79 tokens** remain for the user's narrative. T5-Small used the concise prefix `classify mental health: ` (5 tokens), leaving **123 tokens** (55% more context) for narrative evidence. For complex psychiatric posts, truncating 44 tokens of narrative directly degraded classification accuracy.
2. **Instruction Pretraining vs. Full Fine-Tuning:** While instruction tuning provides dramatic benefits for zero-shot and few-shot generalization, its advantage diminishes when performing **full supervised fine-tuning across 41,875 domain-specific examples**. The standard base architecture (T5-v1.1) adapts directly to the domain's loss landscape without prior bias toward general-purpose instruction templates.
3. **Inference Latency Advantage:** FLAN-T5-Small achieved a slightly faster inference latency (85.75 ms vs. 90.26 ms), likely because instruction-tuning encouraged sharper initial token probabilities on target label names, reducing decoder exploration entropy.
4. **Perfect Structural Compliance:** Both generative models achieved a **0.0% invalid rate** (0 out of 5,250 test samples produced words outside the 8 permitted classes), demonstrating that seq2seq fine-tuning provides 100% reliable closed-vocabulary output.

---

### 4.3 Per-Class Breakdown (All 6 Models)

#### Per-Class F1-Score
| Class | Support | BERT-base | RoBERTa-base | OPT-125M | SmolLM2-135M | T5-v1.1-Small | FLAN-T5-Small |
|---|---|---|---|---|---|---|---|
| **ADHD** | 785 | 0.8956 | **0.9066** | 0.8932 | 0.9043 | 0.8620 | 0.8416 |
| **Anxiety** | 697 | 0.7935 | 0.8081 | 0.8091 | **0.8128** | 0.7643 | 0.7473 |
| **Bipolar** | 443 | 0.7723 | 0.7767 | 0.7683 | **0.7813** | 0.7124 | 0.7089 |
| **BPD** | 708 | 0.7834 | 0.7811 | **0.7892** | 0.7861 | 0.7210 | 0.7061 |
| **Depression** | 613 | 0.7581 | **0.7678** | 0.7644 | 0.7662 | 0.7009 | 0.7009 |
| **Control (`none`)** | 867 | **0.9942** | 0.9914 | 0.9925 | 0.9925 | 0.9874 | 0.9880 |
| **OCD** | 509 | 0.8811 | 0.8809 | **0.8865** | 0.8724 | 0.8574 | 0.8350 |
| **PTSD** | 628 | **0.8509** | 0.8365 | 0.8351 | 0.8402 | 0.8034 | 0.7973 |

#### Per-Class Recall (Sensitivity)
| Class | Support | BERT-base | RoBERTa-base | OPT-125M | SmolLM2-135M | T5-v1.1-Small | FLAN-T5-Small |
|---|---|---|---|---|---|---|---|
| **ADHD** | 785 | 0.8854 | 0.8968 | **0.9006** | 0.8904 | 0.8471 | 0.8395 |
| **Anxiety** | 697 | 0.8106 | 0.8063 | 0.8207 | **0.8379** | 0.7862 | 0.7848 |
| **Bipolar** | 443 | 0.7540 | 0.7540 | 0.7449 | **0.7540** | 0.6569 | 0.6569 |
| **BPD** | 708 | 0.7712 | 0.7839 | **0.7853** | 0.7684 | 0.7119 | 0.6751 |
| **Depression** | 613 | 0.7847 | 0.7928 | 0.7700 | 0.7700 | **0.8124** | 0.7912 |
| **Control (`none`)** | 867 | **0.9954** | 0.9931 | 0.9931 | 0.9931 | 0.9919 | 0.9942 |
| **OCD** | 509 | 0.8880 | 0.8861 | 0.8900 | **0.9136** | 0.8212 | 0.8055 |
| **PTSD** | 628 | **0.8360** | 0.8312 | 0.8264 | 0.8328 | 0.7484 | 0.7516 |

#### Per-Class Precision (Positive Predictive Value)
| Class | Support | BERT-base | RoBERTa-base | OPT-125M | SmolLM2-135M | T5-v1.1-Small | FLAN-T5-Small |
|---|---|---|---|---|---|---|---|
| **ADHD** | 785 | 0.9061 | 0.9167 | 0.8860 | **0.9185** | 0.8773 | 0.8438 |
| **Anxiety** | 697 | 0.7772 | **0.8098** | 0.7978 | 0.7892 | 0.7436 | 0.7132 |
| **Bipolar** | 443 | 0.7915 | 0.8010 | 0.7933 | **0.8107** | 0.7781 | 0.7698 |
| **BPD** | 708 | 0.7959 | 0.7784 | 0.7932 | **0.8047** | 0.7304 | 0.7399 |
| **Depression** | 613 | 0.7332 | 0.7443 | 0.7588 | **0.7625** | 0.6163 | 0.6291 |
| **Control (`none`)** | 867 | **0.9931** | 0.9897 | 0.9919 | 0.9919 | 0.9829 | 0.9818 |
| **OCD** | 509 | 0.8743 | 0.8757 | 0.8830 | 0.8348 | **0.8970** | 0.8668 |
| **PTSD** | 628 | 0.8663 | 0.8419 | 0.8439 | 0.8476 | **0.8672** | 0.8489 |

---

## 5. Confusion Matrix & Diagnostic Error Analysis

Detailed analysis of the test confusion matrices reveals remarkable consistency across deep learning architectures:

```
Test Confusion Matrix Summary (True Rows vs Predicted Columns)

--- SmolLM2-135M (Top Overall Architecture) ---
            adhd  anxiety  bipolar  bpd  depression  none  ocd  ptsd
adhd         699       20       11   16          12     1   17     9
anxiety       17      584       11   14          31     0   18    22
bipolar       15       21      334   26          25     2    9    11
bpd            9       38       24  544          48     1   22    22
depression    14       31       18   43         472     2   11    22
none           1        0        0    0           2   861    3     0
ocd            5       17        4    4           6     0  465     8
ptsd           1       29       10   29          23     1   12   523

--- RoBERTa-base (Top Encoder Architecture) ---
            adhd  anxiety  bipolar  bpd  depression  none  ocd  ptsd
adhd         704       14       14   19          17     1    8     8
anxiety       16      562       10   26          35     0   21    27
bipolar       18       20      334   24          31     2    4    10
bpd           10       25       26  555          57     2   13    20
depression    11       24       16   46         486     3    7    20
none           1        0        0    0           2   861    2     1
ocd            4       23        6    7           6     0  451    12
ptsd           4       26       11   36          19     1    9   522

--- T5-v1.1-Small (Encoder-Decoder Baseline) ---
            adhd  anxiety  bipolar  bpd  depression  none  ocd  ptsd  invalid
adhd         665       30       11   24          36     4    8     7        0
anxiety       22      548       12   26          59     1   11    18        0
bipolar       27       26      291   29          55     3    6     6        0
bpd           17       33       24  504          95     3   11    21        0
depression    13       29       13   40         498     3    4    13        0
none           1        3        1    0           0   860    1     1        0
ocd            9       39        7   17          13     0  418     6        0
ptsd           4       29       15   50          52     1    7   470        0

--- FLAN-T5-Small (Instruction-Tuned Encoder-Decoder) ---
            adhd  anxiety  bipolar  bpd  depression  none  ocd  ptsd  invalid
adhd         659       31       14   26          37     5    8     5        0
anxiety       32      547       11   27          46     2   19    13        0
bipolar       26       31      291   27          50     3    5    10        0
bpd           23       43       25  478          97     2   13    27        0
depression    19       35       13   33         485     2    8    18        0
none           2        3        0    0           0   862    0     0        0
ocd           12       40        5   15          16     0  410    11        0
ptsd           8       37       19   40          40     2   10   472        0
```

### Critical Clinical Confusions

1. **BPD vs. Depression / Anxiety:** Borderline Personality Disorder produced the widest spread of misclassifications across all models. BPD posts share vocabulary reflecting severe affective instability, chronic emptiness, and crisis episodes, leading models to predict `depression` (48–61 cases in discriminative models; 95 in T5; 97 in FLAN-T5) or `anxiety` (25–38 cases in discriminative models; 33 in T5; 43 in FLAN-T5).
2. **Anxiety vs. Depression Axis:** An established psychiatric comorbidity, anxiety and depression frequently co-occur in self-reports. All models exhibited bidirectional confusion (~31–35 anxiety instances misclassified as depression; ~24–35 depression instances misclassified as anxiety).
3. **Bipolar vs. Depression:** Posts from individuals experiencing the depressive pole of bipolar disorder are frequently misclassified as unipolar depression (25–31 cases in discriminative models; 55 in T5; 50 in FLAN-T5) due to identical depressive symptom reporting without explicit mania markers.
4. **Generative Over-Prediction of Depression:** Both T5-v1.1-Small and FLAN-T5-Small exhibited elevated recall for depression (~79–81%) but diminished precision (~61–63%). In seq2seq text generation without fixed logit competition margins, "depression" functions as a semantic attractor for ambiguous emotional distress language.
5. **Control (`none`) Robustness:** The healthy control group exhibited exceptional isolation: models achieved >98.7%–99.4% F1, proving that models are not merely reacting to informal internet slang or general negativity, but specific psychiatric symptom clusters.
6. **Zero Invalid Outputs:** Neither T5-v1.1 nor FLAN-T5 generated a single invalid token (0 out of 5,250 test samples), proving that generative seq2seq models reliably learn closed-set label constraints under fine-tuning.

---

## 6. Architectural Insights & Discussion

```
              ┌───────────────────────────────────────────────────────────┐
              │                 Transformer Architectures                 │
              └───────┬───────────────────┬───────────────────┬───────────┘
                      │                   │                   │
            Encoder-Only            Decoder-Only         Encoder-Decoder
            [BERT, RoBERTa]        [OPT, SmolLM2]      [T5-v1.1, FLAN-T5]
                   │                      │                   │
           Bidirectional            Causal Token        Autoregressive
            CLS Pooling              End-Pooling         Text-to-Text
```

### 1. Encoder-Only Models (BERT & RoBERTa)
- **Strengths:** Bidirectional self-attention enables every token to attend to preceding and following context simultaneously. This yields sharp decision boundaries with a linear classification head over the pooled representation.
- **Efficiency:** The direct linear head requires only one forward pass without autoregressive loop overhead, delivering the lowest inference latency (~12 ms/sample).
- **RoBERTa vs. BERT:** RoBERTa's dynamic masking, larger mini-batches, byte-level BPE, and removal of Next Sentence Prediction (NSP) yielded a +0.25% gain in accuracy and +0.25% gain in Macro-F1 over standard BERT.

### 2. Decoder-Only Models (OPT & SmolLM2)
- **Strengths:** Causal left-to-right attention models are typically used for text generation, but when fine-tuned as sequence classifiers using the final non-padded token representation, they demonstrated remarkable representation power.
- **SmolLM2 Breakthrough:** Despite its compact footprint (134.5M parameters), SmolLM2-135M surpassed all baselines. Its 30-layer deep architecture, Grouped-Query Attention (GQA), and pretraining on curated high-quality synthetic and educational corpora (SmolLM dataset) provided superior semantic representations.
- **Latency Tradeoff:** Decoder models required ~27.7 ms/sample for inference, approximately 2.3× slower than RoBERTa, but remained comfortably within real-time limits.

### 3. Standard Encoder-Decoder (T5-v1.1-Small)
- **Strengths:** Extremely parameter-efficient (76.9M parameters; ~40% fewer parameters than BERT/RoBERTa). Reformulating classification into text-to-text generation (`classify mental health: <text>` $\rightarrow$ `<label>`) provides open-ended flexibility.
- **Generative Reliability:** T5 produced **zero invalid classifications** across 5,250 test evaluations (100% adherence to the valid label vocabulary).
- **Limitations:** Autoregressive token-by-token generation is computationally demanding (~90.3 ms/sample, ~7.5× slower than RoBERTa). Without explicit discriminative cross-entropy margins between fixed logits, the model suffered on subtle boundaries, resulting in an ~0.04 drop in Macro-F1 compared to RoBERTa.

### 4. Instruction-Tuned Encoder-Decoder (FLAN-T5-Small)
- **Design Philosophy:** FLAN-T5 incorporates multi-task instruction pretraining across hundreds of datasets. For classification, it responds naturally to structured prompts containing explicit task directives and candidate classes.
- **Empirical Findings:** FLAN-T5-Small achieved **80.08%** accuracy and **0.7906** Macro-F1. While slightly below T5-v1.1-Small (-1.05% Macro-F1), it achieved a 5% faster inference latency (85.75 ms/sample) and maintained a perfect 0.0% invalid rate.
- **Token Budget Tradeoff:** The instructional prompt adds 49 tokens to the sequence, leaving 79 tokens for user narrative under `MAX_INPUT = 128`. In contrast, T5-Small's 5-token prefix preserved 123 tokens. This demonstrates that in length-constrained settings, verbose instruction templates can incur an **information truncation penalty** on long narrative classification tasks.

---

## 7. Computational Cost & Hardware Feasibility

All experiments were executed locally on an entry-level laptop workstation:
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6 VRAM, Ampere Architecture, Compute Capability 8.6)
- **Host System:** Windows 11, Python 3.12, PyTorch 2.14.0+cu130, Hugging Face Transformers 5.17.0

| Model | Batch Size (Physical / Effective) | Precision | Peak Allocated VRAM | Peak Reserved VRAM | Training Time (3 Epochs) | Inference Throughput |
|---|---|---|---|---|---|---|
| **BERT-base** | 2 / 16 | FP16 AMP | 1,840 MB | 2,150 MB | 1.73 hours | ~80.9 samples/sec |
| **RoBERTa-base** | 2 / 16 | FP16 AMP | 1,910 MB | 2,210 MB | **1.70 hours** | **~82.5 samples/sec** |
| **OPT-125M** | 2 / 16 | FP16 AMP | 1,780 MB | 2,050 MB | 2.93 hours | ~36.0 samples/sec |
| **SmolLM2-135M** | 2 / 16 | FP16 AMP + GC | 1,750 MB | 2,020 MB | 5.49 hours | ~36.0 samples/sec |
| **T5-v1.1-Small** | 1 / 8 | **BF16 + GC** | **1,484 MB** | **1,634 MB** | 6.53 hours | ~11.1 samples/sec |
| **FLAN-T5-Small** | 1 / 8 | **BF16 + GC** | **1,484 MB** | **1,626 MB** | 6.70 hours | ~11.7 samples/sec |

*Optimization Takeaways:*
- **BF16 vs. FP16 for T5 Architectures:** Standard FP16 mixed precision causes catastrophic numerical overflow (`NaN` loss) in T5 due to RMSNorm scaling without additive biases. BFloat16 (`torch.bfloat16`) provided completely stable training on the RTX 3050.
- **VRAM Envelope:** Gradient accumulation (accumulating 8 steps) combined with memory-efficient gradient checkpointing (`use_cache = False`) allowed training all models within 2.2 GB of VRAM, well within the 4 GB hardware ceiling.

---

## 8. Repository Structure

```
Major - 1/
├── README.md                            # Comprehensive multi-model benchmark report
├── requirements.txt                     # Pinned project dependencies
│
├── processed/                           # Canonical, leak-free parquet datasets
│   ├── train_clean.parquet              # 41,875 training examples
│   ├── validation_clean.parquet         # 5,243 validation examples
│   └── test_clean.parquet               # 5,250 test examples
│
├── scripts/                             # Independent, reproducible training pipelines
│   ├── train_bert_baseline.py           # BERT-base training & evaluation
│   ├── train_roberta_baseline.py        # RoBERTa-base training & evaluation
│   ├── train_opt125m.py                 # OPT-125M decoder training & evaluation
│   ├── train_smollm2_135m.py            # SmolLM2-135M decoder training & evaluation
│   ├── train_t5_small.py                # T5-v1.1-Small text-to-text pipeline
│   ├── evaluate_t5_small.py             # Standalone T5 checkpoint evaluation script
│   └── train_flan_t5_small.py           # FLAN-T5-Small instruction-tuned pipeline
│
├── results/                             # Consolidated empirical metrics and artifacts
│   ├── three_model_comparison.csv       # BERT, RoBERTa, OPT comparison
│   ├── four_model_comparison.csv        # BERT, RoBERTa, OPT, SmolLM2 comparison
│   ├── five_model_comparison.csv        # BERT, RoBERTa, OPT, SmolLM2, T5 comparison
│   ├── six_model_comparison.csv         # Complete 6-model comparison table
│   │
│   ├── bert_baseline/                   # BERT metrics, classification reports, plots
│   ├── roberta_baseline/                # RoBERTa metrics, classification reports, plots
│   ├── opt_125m_baseline/               # OPT metrics, classification reports, plots
│   ├── smollm2_135m_baseline/           # SmolLM2 metrics, classification reports, plots
│   ├── t5_small_baseline/               # T5-Small metrics, predictions, and all 6 plots
│   └── flan_t5_small_baseline/          # FLAN-T5 metrics, comparison charts, and all 6 plots
│
└── models/                              # Best model weights and checkpoints (git-ignored)
    ├── bert_baseline/final/
    ├── roberta_baseline/final/
    ├── opt_125m_baseline/final/
    ├── smollm2_135m_baseline/final/
    ├── t5_small_baseline/final/
    └── flan_t5_small_baseline/final/
```

---

## 9. Replication Instructions

### Environment Setup
Activate the Python virtual environment with CUDA 13.0 support:
```powershell
.\.venv\Scripts\activate
```

### Running Verification Smoke Tests (Without Full Training)
Each script contains a comprehensive verification mode to test forward passes, backward passes, GPU memory checks, and reload consistency in seconds:
```powershell
.\.venv\Scripts\python.exe scripts\train_bert_baseline.py --smoke-test-only
.\.venv\Scripts\python.exe scripts\train_roberta_baseline.py --smoke-test-only
.\.venv\Scripts\python.exe scripts\train_opt125m.py --smoke-test-only
.\.venv\Scripts\python.exe scripts\train_smollm2_135m.py --smoke-test-only
.\.venv\Scripts\python.exe scripts\train_t5_small.py --smoke-test-only
.\.venv\Scripts\python.exe scripts\train_flan_t5_small.py --smoke-test-only
```

### Executing Full Model Training
To train any of the models from scratch using official Hugging Face checkpoints:
```powershell
# 1. BERT-base (Encoder-only)
.\.venv\Scripts\python.exe scripts\train_bert_baseline.py

# 2. RoBERTa-base (Encoder-only)
.\.venv\Scripts\python.exe scripts\train_roberta_baseline.py

# 3. OPT-125M (Decoder-only)
.\.venv\Scripts\python.exe scripts\train_opt125m.py

# 4. SmolLM2-135M (Decoder-only)
.\.venv\Scripts\python.exe scripts\train_smollm2_135m.py

# 5. T5-v1.1-Small (Encoder-Decoder)
.\.venv\Scripts\python.exe scripts\train_t5_small.py

# 6. FLAN-T5-Small (Instruction-tuned Encoder-Decoder)
.\.venv\Scripts\python.exe scripts\train_flan_t5_small.py
```

### Evaluating Existing Checkpoints
To evaluate a saved model checkpoint against the test dataset:
```powershell
# Evaluate T5-Small
.\.venv\Scripts\python.exe scripts\evaluate_t5_small.py --split test --model-dir models/t5_small_baseline/final

# Evaluate FLAN-T5-Small
.\.venv\Scripts\python.exe scripts\train_flan_t5_small.py --mode test
```

---

## 10. Summary Conclusions & Academic Contribution

1. **Architecture Recommendation:**
   - For **latency-critical deployment** (e.g., real-time crisis triage or community moderation), **RoBERTa-base** is optimal, providing **85.24%** accuracy at **12.1 ms/sample**.
   - For **maximum classification accuracy** where batch latency is acceptable, **SmolLM2-135M** is superior, delivering **85.37%** accuracy and **0.8445** Macro-F1.
2. **Generative vs. Discriminative Paradigm:**
   - While Encoder-Decoder architectures (T5, FLAN-T5) offer the conceptual elegance of unified text-to-text generation and achieved a **0.0% invalid prediction rate**, discriminative classification heads remain distinctly superior in both inference throughput (7.5× faster) and boundary discrimination on closed-set psychiatric text classification.
3. **Instruction Tuning in Supervised In-Domain Fine-Tuning:**
   - Pretrained instruction fine-tuning does not inherently surpass base pretraining when ample in-domain data (41,875 examples) is available for full fine-tuning.
   - Long instructional prompts impose an **Instruction Token Tax**, consuming valuable input length tokens and truncating narrative evidence in length-constrained settings.
4. **Reproducibility Guarantee:**
   - All results, random seeds (42), loss trajectories, confusion matrices, and saved model weights are preserved and systematically verifiable through the enclosed scripts.
#   L E V E R A G I N G - T R A N S F O R M E R - A R C H I T E C T U R E S - F O R - M E N T A L - H E A L T H - C L A S S I F I C A T I O N - O F - R E D D I T - P O S T S  
 