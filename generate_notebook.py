import json
from pathlib import Path

cells = []

def add_markdown(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.split("\n")]
    })

def add_code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.split("\n")]
    })

add_markdown("# Dataset Analysis\n\nThis notebook handles dataset loading, verification, and exploratory data analysis.")

add_markdown("## Setup & Imports")
add_code("""
from pathlib import Path
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

RANDOM_STATE = 42

# Ensure robust project root detection
cwd = Path.cwd()

if (cwd / "Dataset").exists():
    PROJECT_ROOT = cwd
elif (cwd.parent / "Dataset").exists():
    PROJECT_ROOT = cwd.parent
else:
    raise FileNotFoundError("Could not find 'Dataset' directory in cwd or parent.")

DATA_DIR = PROJECT_ROOT / "Dataset"
RESULTS_DIR = PROJECT_ROOT / "results" / "eda"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Project Root: {PROJECT_ROOT}")
print(f"Data Directory: {DATA_DIR}")
""")

add_markdown("## Discover the Dataset Files")
add_code("""
print(f"{'Filename':<40} {'Ext':<10} {'Size (MB)':<10}")
print("-" * 65)

dataset_files = list(DATA_DIR.iterdir())
for f in dataset_files:
    if f.is_file():
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"{f.name:<40} {f.suffix:<10} {size_mb:.2f}")

def find_split_file(split_name):
    matches = [f for f in dataset_files if f.is_file() and split_name.lower() in f.name.lower()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 file for split '{split_name}', but found {len(matches)}: {[f.name for f in matches]}")
    return matches[0]

train_file = find_split_file("train")
val_file = find_split_file("validation")
test_file = find_split_file("test")

print("\\nResolved Files:")
print(f"Train file: {train_file.name}")
print(f"Validation file: {val_file.name}")
print(f"Test file: {test_file.name}")
""")

add_markdown("## Load Data Automatically")
add_code("""
def load_dataframe(path):
    if path.suffix.lower() == '.parquet':
        return pd.read_parquet(path)
    elif path.suffix.lower() == '.csv':
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported extension: {path.suffix}")

train_df = load_dataframe(train_file)
val_df = load_dataframe(val_file)
test_df = load_dataframe(test_file)
""")

add_markdown("## Basic Dataset Verification")
add_code("""
print(f"Train shape: {train_df.shape}")
print(f"Validation shape: {val_df.shape}")
print(f"Test shape: {test_df.shape}")
""")
add_code("""
print("Train Columns:")
print(train_df.columns)
print("Train Dtypes:")
print(train_df.dtypes)

if not set(["text", "label"]).issubset(train_df.columns):
    raise ValueError(f"Missing required columns! Found columns: {train_df.columns}")

display(train_df.head())
""")
add_code("""
for idx, row in train_df.head(5).iterrows():
    print("=" * 80)
    print(f"INDEX: {idx}")
    print(f"LABEL: {row['label']}")
    print("TEXT:")
    print(row['text'])
print("=" * 80)
""")

add_markdown("## Label Analysis")
add_code("""
print("Train Label Unique:")
print(train_df["label"].unique())
print("Train Label Counts:")
print(train_df["label"].value_counts().sort_index())

print("Validation Label Counts:")
print(val_df["label"].value_counts().sort_index())

print("Test Label Counts:")
print(test_df["label"].value_counts().sort_index())

LABEL_NAMES = [
    "adhd",
    "anxiety",
    "bipolar",
    "bpd",
    "depression",
    "none",
    "ocd",
    "ptsd"
]
label_map = {i: name for i, name in enumerate(LABEL_NAMES)}

def apply_label_name(df):
    unique_labels = df["label"].unique()
    if all(isinstance(x, (int, np.integer)) and 0 <= x <= 7 for x in unique_labels):
        df["label_name"] = df["label"].map(label_map)
    else:
        df["label_name"] = df["label"]
    return df

train_df = apply_label_name(train_df)
val_df = apply_label_name(val_df)
test_df = apply_label_name(test_df)

display(train_df[["text", "label", "label_name"]].head())

print("Readable class counts (Train):")
print(train_df["label_name"].value_counts().sort_index())
""")

add_markdown("## Missing / Empty Data Checks")
add_code("""
def check_missing(df, name):
    rows = len(df)
    missing_text = df["text"].isna().sum()
    missing_labels = df["label"].isna().sum()
    empty_text = df["text"].astype(str).str.strip().eq("").sum()
    print(name)
    print(f"Rows: {rows}")
    print(f"Missing text: {missing_text}")
    print(f"Missing labels: {missing_labels}")
    print(f"Empty/whitespace text: {empty_text}\\n")
    return {
        "missing_text": int(missing_text),
        "empty_text": int(empty_text),
        "missing_labels": int(missing_labels)
    }

train_missing = check_missing(train_df, "TRAIN")
val_missing = check_missing(val_df, "VALIDATION")
test_missing = check_missing(test_df, "TEST")
""")

add_markdown("## Duplicate Checks")
add_code("""
train_dups = train_df["text"].duplicated().sum()
val_dups = val_df["text"].duplicated().sum()
test_dups = test_df["text"].duplicated().sum()

print(f"Train exact text duplicates: {train_dups}")
print(f"Validation exact text duplicates: {val_dups}")
print(f"Test exact text duplicates: {test_dups}")
""")

add_markdown("## Cross-Split Leakage Checks")
add_code("""
train_texts = set(train_df["text"])
val_texts = set(val_df["text"])
test_texts = set(test_df["text"])

train_val_overlap = train_texts.intersection(val_texts)
train_test_overlap = train_texts.intersection(test_texts)
val_test_overlap = val_texts.intersection(test_texts)

print(f"Train vs Validation overlap: {len(train_val_overlap)} ({(len(train_val_overlap)/min(len(train_texts), len(val_texts))*100):.2f}% of smaller)")
print(f"Train vs Test overlap: {len(train_test_overlap)} ({(len(train_test_overlap)/min(len(train_texts), len(test_texts))*100):.2f}% of smaller)")
print(f"Validation vs Test overlap: {len(val_test_overlap)} ({(len(val_test_overlap)/min(len(val_texts), len(test_texts))*100):.2f}% of smaller)")

def check_conflicting_labels(df1, df2, overlap_texts, name1, name2):
    if not overlap_texts:
        return 0
    overlap_list = list(overlap_texts)
    df1_sub = df1[df1['text'].isin(overlap_list)][['text', 'label_name']].drop_duplicates()
    df2_sub = df2[df2['text'].isin(overlap_list)][['text', 'label_name']].drop_duplicates()
    
    merged = pd.merge(df1_sub, df2_sub, on='text', suffixes=(f'_{name1}', f'_{name2}'))
    conflicts = merged[merged[f'label_name_{name1}'] != merged[f'label_name_{name2}']]
    return len(conflicts)

train_test_conflicts = check_conflicting_labels(train_df, test_df, train_test_overlap, "train", "test")
print(f"Conflicting-label train/test overlaps: {train_test_conflicts}")

if train_test_overlap:
    print("\\nSample of Train/Test overlaps:")
    sample = list(train_test_overlap)[:5]
    for s in sample:
        print("TEXT:", s[:100], "...")
        print("Train label:", train_df[train_df['text'] == s]['label_name'].iloc[0])
        print("Test label:", test_df[test_df['text'] == s]['label_name'].iloc[0])
        print("-")
""")

add_markdown("## Class Imbalance Analysis")
add_code("""
train_counts = train_df["label_name"].value_counts()
val_counts = val_df["label_name"].value_counts()
test_counts = test_df["label_name"].value_counts()

class_dist = pd.DataFrame({
    'label': LABEL_NAMES,
    'train_count': [train_counts.get(l, 0) for l in LABEL_NAMES],
    'train_percent': [(train_counts.get(l, 0) / len(train_df)) * 100 for l in LABEL_NAMES],
    'validation_count': [val_counts.get(l, 0) for l in LABEL_NAMES],
    'validation_percent': [(val_counts.get(l, 0) / len(val_df)) * 100 for l in LABEL_NAMES],
    'test_count': [test_counts.get(l, 0) for l in LABEL_NAMES],
    'test_percent': [(test_counts.get(l, 0) / len(test_df)) * 100 for l in LABEL_NAMES]
})

class_dist = class_dist.sort_values("label").reset_index(drop=True)
display(class_dist)
class_dist.to_csv(RESULTS_DIR / "class_distribution.csv", index=False)

plt.figure(figsize=(10, 5))
plt.bar(class_dist["label"], class_dist["train_count"])
plt.title("Training Dataset Class Distribution")
plt.xlabel("Mental Health Class")
plt.ylabel("Number of Reddit Posts")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "train_class_distribution.png", dpi=150)
plt.show()
""")

add_markdown("## Post Length Analysis")
add_code("""
for df in [train_df, val_df, test_df]:
    df["word_count"] = df["text"].astype(str).str.split().str.len()
    df["char_count"] = df["text"].astype(str).str.len()

display(train_df[["word_count", "char_count"]].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]))
print("Validation word stats:")
display(val_df[["word_count", "char_count"]].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]))
print("Test word stats:")
display(test_df[["word_count", "char_count"]].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]))

train_word_stats = train_df["word_count"].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99])
train_char_stats = train_df["char_count"].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99])

print(f"Training median word count: {train_word_stats['50%']}")
print(f"Training 75th percentile: {train_word_stats['75%']}")
print(f"Training 90th percentile: {train_word_stats['90%']}")
print(f"Training 95th percentile: {train_word_stats['95%']}")
print(f"Training 99th percentile: {train_word_stats['99%']}")
print(f"Training maximum: {train_word_stats['max']}")

p99_words = train_word_stats["99%"]

plt.figure(figsize=(10, 5))
plt.hist(train_df["word_count"], bins=100, range=(0, p99_words))
plt.title("Reddit Post Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Number of Posts")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "train_post_length_distribution.png", dpi=150)
plt.show()
""")

add_markdown("## Explicit Condition-Name / Label Leakage Check")
add_code("""
condition_terms = {
    "adhd": r"\\badhd\\b|attention[- ]deficit(?: hyperactivity)? disorder",
    "anxiety": r"\\banxiety\\b|\\banxious\\b",
    "bipolar": r"\\bbipolar\\b",
    "bpd": r"\\bbpd\\b|borderline personality",
    "depression": r"\\bdepress(?:ion|ed|ive)\\b",
    "ocd": r"\\bocd\\b|obsessive[- ]compulsive",
    "ptsd": r"\\bptsd\\b|post[- ]traumatic"
}

term_stats = []
for cond, pat in condition_terms.items():
    matches = train_df["text"].str.contains(pat, flags=re.IGNORECASE, regex=True).sum()
    term_stats.append({
        "condition": cond,
        "mentions": matches,
        "percentage": (matches / len(train_df)) * 100
    })

print("Term mentions across entire training set:")
for stat in term_stats:
    print(f"{stat['condition']}: {stat['mentions']} posts ({stat['percentage']:.2f}%)")

class_leakage = []
for label in LABEL_NAMES:
    class_df = train_df[train_df["label_name"] == label]
    class_total = len(class_df)
    
    if label == "none" or class_total == 0:
        mentions = 0
    else:
        pat = condition_terms[label]
        mentions = class_df["text"].str.contains(pat, flags=re.IGNORECASE, regex=True).sum()
    
    percentage = (mentions / class_total * 100) if class_total > 0 else 0
    class_leakage.append({
        "label": label,
        "class_total": class_total,
        "explicit_name_mentions": mentions,
        "percentage_of_class_with_explicit_name": percentage
    })

leakage_df = pd.DataFrame(class_leakage)
display(leakage_df)
leakage_df.to_csv(RESULTS_DIR / "explicit_condition_mentions.csv", index=False)
""")

add_markdown("## Optional Useful Checks")
add_code("""
# 1. Unusually short posts
short_5 = (train_df["word_count"] < 5).sum()
short_10 = (train_df["word_count"] < 10).sum()
print(f"Training posts < 5 words: {short_5} ({(short_5 / len(train_df)) * 100:.2f}%)")
print(f"Training posts < 10 words: {short_10} ({(short_10 / len(train_df)) * 100:.2f}%)")

# 2. Extremely long posts
p95_val = train_word_stats['95%']
p99_val = train_word_stats['99%']
long_95 = (train_df["word_count"] > p95_val).sum()
long_99 = (train_df["word_count"] > p99_val).sum()
print(f"Training posts > 95th pct ({p95_val}): {long_95} ({(long_95 / len(train_df)) * 100:.2f}%)")
print(f"Training posts > 99th pct ({p99_val}): {long_99} ({(long_99 / len(train_df)) * 100:.2f}%)")

# 3. Label consistency
train_unique = set(train_df["label_name"].unique())
val_unique = set(val_df["label_name"].unique())
test_unique = set(test_df["label_name"].unique())

val_diff = val_unique - train_unique
test_diff = test_unique - train_unique
print(f"Labels in validation not in train: {val_diff if val_diff else 'None'}")
print(f"Labels in test not in train: {test_diff if test_diff else 'None'}")

# 4. Dataset split proportions
total_rows = len(train_df) + len(val_df) + len(test_df)
print(f"\\nTotal rows across splits: {total_rows}")
print(f"Train proportion: {(len(train_df) / total_rows) * 100:.2f}%")
print(f"Validation proportion: {(len(val_df) / total_rows) * 100:.2f}%")
print(f"Test proportion: {(len(test_df) / total_rows) * 100:.2f}%")
""")

add_markdown("## Save Summary")
add_code("""
summary = {
  "train_shape": list(train_df.shape),
  "validation_shape": list(val_df.shape),
  "test_shape": list(test_df.shape),
  "columns": list(train_df.columns),
  "label_counts": {k: int(v) for k, v in train_df["label_name"].value_counts().items()},
  "missing_values": {
      "train": train_missing,
      "validation": val_missing,
      "test": test_missing
  },
  "empty_text_counts": {
      "train": train_missing["empty_text"],
      "validation": val_missing["empty_text"],
      "test": test_missing["empty_text"]
  },
  "duplicate_counts": {
      "train": int(train_dups),
      "validation": int(val_dups),
      "test": int(test_dups)
  },
  "cross_split_overlap_counts": {
      "train_val": int(len(train_val_overlap)),
      "train_test": int(len(train_test_overlap)),
      "val_test": int(len(val_test_overlap))
  },
  "conflicting_label_overlap_counts": int(train_test_conflicts),
  "word_count_statistics": {k: float(v) for k, v in train_word_stats.items()},
  "char_count_statistics": {k: float(v) for k, v in train_char_stats.items()},
  "explicit_condition_mentions": class_leakage
}

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)

with open(RESULTS_DIR / "dataset_summary.json", "w") as f:
    json.dump(summary, f, indent=2, cls=NpEncoder)
""")

add_markdown("## Final Summary Cell")
add_code("""
print("=" * 60)
print("DATASET ANALYSIS SUMMARY")
print("=" * 60)
print(f"Train shape: {train_df.shape}")
print(f"Validation shape: {val_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"\\nColumns: {list(train_df.columns)}")
print("\\nTraining label counts:")
print(train_df["label_name"].value_counts().sort_index().to_string())

print(f"\\nMissing training text: {train_missing['missing_text']}")
print(f"Empty training posts: {train_missing['empty_text']}")
print(f"Duplicate training posts: {train_dups}")

print(f"\\nTrain/validation exact-text overlap: {len(train_val_overlap)}")
print(f"Train/test exact-text overlap: {len(train_test_overlap)}")
print(f"Validation/test exact-text overlap: {len(val_test_overlap)}")

print(f"\\nConflicting-label train/test overlaps: {train_test_conflicts}")

print("\\nTraining word-count statistics:")
print(f"50%: {train_word_stats['50%']}")
print(f"75%: {train_word_stats['75%']}")
print(f"90%: {train_word_stats['90%']}")
print(f"95%: {train_word_stats['95%']}")
print(f"99%: {train_word_stats['99%']}")
print(f"max: {train_word_stats['max']}")

print("\\nExplicit condition-name mention rates:")
for stat in class_leakage:
    print(f"{stat['label']}: {stat['percentage_of_class_with_explicit_name']:.2f}%")

print(f"\\nEDA outputs saved under:")
print(f"{RESULTS_DIR}")
print("=" * 60)

print(train_df.shape)
print(val_df.shape)
print(test_df.shape)
print(train_df.columns)
print(train_df["label"].value_counts().sort_index())
print(
    train_df[["word_count", "char_count"]]
    .describe(
        percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]
    )
)
""")

notebook = {
    "cells": cells,
    "metadata": {},
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("notebooks/01_dataset_analysis.ipynb", "w", encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Notebook generated.")
