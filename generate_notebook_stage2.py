import json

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

add_markdown("# Stage 2: Preprocessing and Token Analysis")

add_code("""
import sys
print("Python executable:", sys.executable)
if ".venv" not in sys.executable:
    raise RuntimeError("NOT RUNNING IN .VENV!")

from pathlib import Path
import re
import hashlib
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RANDOM_STATE = 42

cwd = Path.cwd()
if (cwd / "Dataset").exists():
    PROJECT_ROOT = cwd
elif (cwd.parent / "Dataset").exists():
    PROJECT_ROOT = cwd.parent
else:
    raise FileNotFoundError("Could not find 'Dataset' directory.")

# Import preprocessing
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing import normalize_for_duplicate_check, clean_reddit_text, mask_condition_names

DATA_DIR = PROJECT_ROOT / "Dataset"
PROCESSED_DIR = PROJECT_ROOT / "processed"
PREP_RESULTS_DIR = PROJECT_ROOT / "results" / "preprocessing"
TOKEN_RESULTS_DIR = PROJECT_ROOT / "results" / "token_analysis"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PREP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TOKEN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
""")

add_markdown("## Step 2 - Protect Original Dataset (Hashes)")
add_code("""
def hash_file(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

dataset_files = sorted(list(DATA_DIR.iterdir()))
hashes_before = {f.name: hash_file(f) for f in dataset_files if f.is_file()}

with open(PREP_RESULTS_DIR / "raw_dataset_hashes_before.json", "w") as f:
    json.dump(hashes_before, f, indent=2)

print("Dataset Hashes Before:")
for k, v in hashes_before.items():
    print(f"{k}: {v}")
""")

add_markdown("## Step 3 - Load Raw Splits")
add_code("""
def find_split_file(split_name):
    matches = [f for f in DATA_DIR.iterdir() if f.is_file() and split_name.lower() in f.name.lower()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 file for {split_name}.")
    return matches[0]

train_file = find_split_file("train")
val_file = find_split_file("validation")
test_file = find_split_file("test")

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

print(f"Train raw shape: {train_df.shape}")
print(f"Validation raw shape: {val_df.shape}")
print(f"Test raw shape: {test_df.shape}")

LABEL_NAMES = ["adhd", "anxiety", "bipolar", "bpd", "depression", "none", "ocd", "ptsd"]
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
""")

add_markdown("## Step 4 & 5 - Normalize and Exact/Normalized Duplicates")
add_code("""
for df in [train_df, val_df, test_df]:
    df["duplicate_key"] = df["text"].apply(normalize_for_duplicate_check)

def analyze_duplicates(df, name):
    exact_dups = df["text"].duplicated(keep=False).sum()
    norm_dups = df["duplicate_key"].duplicated(keep=False).sum()
    unique_exact = df["text"].nunique()
    unique_norm = df["duplicate_key"].nunique()
    
    # Conflicting label groups
    group_labels = df.groupby("duplicate_key")["label_name"].nunique()
    conflicting_keys = group_labels[group_labels > 1].index
    
    conflicts_list = []
    for key in conflicting_keys:
        subset = df[df["duplicate_key"] == key]
        conflicts_list.append({
            "split": name,
            "duplicate_key": key,
            "number_of_rows": len(subset),
            "labels_present": ", ".join(sorted(subset["label_name"].unique()))
        })
        
    print(name)
    print(f"Exact duplicates: {exact_dups}")
    print(f"Normalized duplicates: {norm_dups}")
    print(f"Unique exact: {unique_exact}")
    print(f"Unique normalized: {unique_norm}")
    print(f"Conflicting-label duplicate groups: {len(conflicting_keys)}\\n")
    return conflicts_list

train_conflicts = analyze_duplicates(train_df, "TRAIN")
val_conflicts = analyze_duplicates(val_df, "VALIDATION")
test_conflicts = analyze_duplicates(test_df, "TEST")

all_conflicts = train_conflicts + val_conflicts + test_conflicts
conflicts_df = pd.DataFrame(all_conflicts)
if conflicts_df.empty:
    conflicts_df = pd.DataFrame(columns=["split", "duplicate_key", "number_of_rows", "labels_present"])
conflicts_df.to_csv(PREP_RESULTS_DIR / "within_split_conflicting_duplicates.csv", index=False)
""")

add_markdown("## Step 6 - Add Provenance")
add_code("""
train_df["source_split"] = "train"
train_df["source_row_id"] = [f"train_{str(i).zfill(6)}" for i in range(len(train_df))]

val_df["source_split"] = "validation"
val_df["source_row_id"] = [f"validation_{str(i).zfill(6)}" for i in range(len(val_df))]

test_df["source_split"] = "test"
test_df["source_row_id"] = [f"test_{str(i).zfill(6)}" for i in range(len(test_df))]
""")

add_markdown("## Step 7 - Within-Split Deduplication")
add_code("""
removed_within = []

def deduplicate_within_split(df):
    global removed_within
    # Find all duplicates
    dup_mask = df.duplicated(subset=["duplicate_key"], keep=False)
    dups_df = df[dup_mask]
    non_dups_df = df[~dup_mask]
    
    kept_rows = []
    
    for key, group in dups_df.groupby("duplicate_key"):
        unique_labels = group["label_name"].unique()
        if len(unique_labels) == 1:
            # Same label: keep first, remove others
            kept_rows.append(group.iloc[0:1])
            for _, row in group.iloc[1:].iterrows():
                removed_within.append({
                    "source_split": row["source_split"],
                    "source_row_id": row["source_row_id"],
                    "label": row["label"],
                    "label_name": row["label_name"],
                    "reason": "duplicate_same_label"
                })
        else:
            # Conflicting label: remove all
            for _, row in group.iterrows():
                removed_within.append({
                    "source_split": row["source_split"],
                    "source_row_id": row["source_row_id"],
                    "label": row["label"],
                    "label_name": row["label_name"],
                    "reason": "duplicate_conflicting_label"
                })
                
    if kept_rows:
        return pd.concat([non_dups_df] + kept_rows).reset_index(drop=True)
    return non_dups_df.reset_index(drop=True)

train_dedup = deduplicate_within_split(train_df)
val_dedup = deduplicate_within_split(val_df)
test_dedup = deduplicate_within_split(test_df)

pd.DataFrame(removed_within).to_csv(PREP_RESULTS_DIR / "removed_within_split_duplicates.csv", index=False)
""")

add_markdown("## Step 8 - Cross-Split Leakage Removal")
add_code("""
removed_cross = []

test_keys = set(test_dedup["duplicate_key"])
val_keys = set(val_dedup["duplicate_key"])

# 1. TEST > VALIDATION
val_in_test = val_dedup["duplicate_key"].isin(test_keys)
for _, row in val_dedup[val_in_test].iterrows():
    test_match = test_dedup[test_dedup["duplicate_key"] == row["duplicate_key"]].iloc[0]
    conflict = "same label" if row["label_name"] == test_match["label_name"] else "conflicting label"
    removed_cross.append({
        "source_split": row["source_split"],
        "source_row_id": row["source_row_id"],
        "label": row["label"],
        "label_name": row["label_name"],
        "matched_split": "test",
        "reason": f"validation_test_overlap ({conflict})"
    })
val_final = val_dedup[~val_in_test].reset_index(drop=True)

# 2. TEST > TRAIN and VALIDATION > TRAIN
val_final_keys = set(val_final["duplicate_key"])

train_in_test = train_dedup["duplicate_key"].isin(test_keys)
train_in_val = train_dedup["duplicate_key"].isin(val_final_keys)

for _, row in train_dedup[train_in_test | train_in_val].iterrows():
    if row["duplicate_key"] in test_keys:
        matched_split = "test"
        test_match = test_dedup[test_dedup["duplicate_key"] == row["duplicate_key"]].iloc[0]
        conflict = "same label" if row["label_name"] == test_match["label_name"] else "conflicting label"
        reason = f"train_test_overlap ({conflict})"
    else:
        matched_split = "validation"
        val_match = val_final[val_final["duplicate_key"] == row["duplicate_key"]].iloc[0]
        conflict = "same label" if row["label_name"] == val_match["label_name"] else "conflicting label"
        reason = f"train_validation_overlap ({conflict})"
        
    removed_cross.append({
        "source_split": row["source_split"],
        "source_row_id": row["source_row_id"],
        "label": row["label"],
        "label_name": row["label_name"],
        "matched_split": matched_split,
        "reason": reason
    })

train_final = train_dedup[~(train_in_test | train_in_val)].reset_index(drop=True)
test_final = test_dedup.copy()

pd.DataFrame(removed_cross).to_csv(PREP_RESULTS_DIR / "removed_cross_split_overlaps.csv", index=False)
""")

add_markdown("## Step 9 - Verify Zero Leakage After Deduplication")
add_code("""
assert train_final["duplicate_key"].duplicated().sum() == 0, "Train has normalized duplicates!"
assert val_final["duplicate_key"].duplicated().sum() == 0, "Validation has normalized duplicates!"
assert test_final["duplicate_key"].duplicated().sum() == 0, "Test has normalized duplicates!"

train_k = set(train_final["duplicate_key"])
val_k = set(val_final["duplicate_key"])
test_k = set(test_final["duplicate_key"])

overlap_tv = train_k.intersection(val_k)
overlap_tt = train_k.intersection(test_k)
overlap_vt = val_k.intersection(test_k)

print(f"Normalized train/validation overlap: {len(overlap_tv)}")
print(f"Normalized train/test overlap: {len(overlap_tt)}")
print(f"Normalized validation/test overlap: {len(overlap_vt)}")

assert len(overlap_tv) == 0
assert len(overlap_tt) == 0
assert len(overlap_vt) == 0

print("Cross-split normalized-text leakage check: PASSED")
""")

add_markdown("## Step 10 & 11 - Light Reddit Text Cleaning & Check")
add_code("""
train_final["text_clean"] = train_final["text"].apply(clean_reddit_text)
val_final["text_clean"] = val_final["text"].apply(clean_reddit_text)
test_final["text_clean"] = test_final["text"].apply(clean_reddit_text)

assert train_final["text_clean"].isna().sum() == 0
assert (train_final["text_clean"] == "").sum() == 0
assert len(train_final) == len(train_dedup[~(train_in_test | train_in_val)])

print("Examples of cleaning:")
sample_indices = np.random.choice(len(train_final), 10, replace=False)
for idx in sample_indices:
    row = train_final.iloc[idx]
    print("ORIGINAL:")
    print(row["text"])
    print("CLEANED:")
    print(row["text_clean"])
    print("-" * 80)
""")

add_markdown("## Step 12 - Prepare Masked-Diagnosis Track")
add_code("""
train_final["text_masked"] = train_final["text_clean"].apply(mask_condition_names)
val_final["text_masked"] = val_final["text_clean"].apply(mask_condition_names)
test_final["text_masked"] = test_final["text_clean"].apply(mask_condition_names)
""")

add_markdown("## Step 13 - Save Processed Data")
add_code("""
cols_to_save = ["text", "text_clean", "text_masked", "label", "label_name", "source_split", "source_row_id"]
train_final[cols_to_save].to_parquet(PROCESSED_DIR / "train_clean.parquet", index=False)
val_final[cols_to_save].to_parquet(PROCESSED_DIR / "validation_clean.parquet", index=False)
test_final[cols_to_save].to_parquet(PROCESSED_DIR / "test_clean.parquet", index=False)
""")

add_markdown("## Step 14 - Preprocessing Summary")
add_code("""
summary_data = [
    {
        "split": "train",
        "raw_rows": len(train_df),
        "after_within_split_dedup": len(train_dedup),
        "after_cross_split_dedup": len(train_final),
        "final_rows": len(train_final),
        "rows_removed": len(train_df) - len(train_final),
        "percent_removed": ((len(train_df) - len(train_final)) / len(train_df)) * 100
    },
    {
        "split": "validation",
        "raw_rows": len(val_df),
        "after_within_split_dedup": len(val_dedup),
        "after_cross_split_dedup": len(val_final),
        "final_rows": len(val_final),
        "rows_removed": len(val_df) - len(val_final),
        "percent_removed": ((len(val_df) - len(val_final)) / len(val_df)) * 100
    },
    {
        "split": "test",
        "raw_rows": len(test_df),
        "after_within_split_dedup": len(test_dedup),
        "after_cross_split_dedup": len(test_final),
        "final_rows": len(test_final),
        "rows_removed": len(test_df) - len(test_final),
        "percent_removed": ((len(test_df) - len(test_final)) / len(test_df)) * 100
    }
]
summ_df = pd.DataFrame(summary_data)
display(summ_df)
summ_df.to_csv(PREP_RESULTS_DIR / "preprocessing_summary.csv", index=False)

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NpEncoder, self).default(obj)

with open(PREP_RESULTS_DIR / "preprocessing_summary.json", "w") as f:
    json.dump(summary_data, f, indent=2, cls=NpEncoder)
""")

add_markdown("## Step 15 & 16 - BERT Tokenizer Analysis")
add_code("""
from transformers import AutoTokenizer

TOKENIZER_NAME = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)

print(f"Tokenizer: {TOKENIZER_NAME}")
print(f"Tokenizer model max length: {tokenizer.model_max_length}")

def get_token_counts(texts, batch_size=512):
    counts = []
    texts = texts.astype(str).tolist()
    
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        
        encoded = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False
        )
        
        counts.extend(
            len(ids)
            for ids in encoded["input_ids"]
        )
        
    return counts

train_final["bert_token_count"] = get_token_counts(train_final["text_clean"])
val_final["bert_token_count"] = get_token_counts(val_final["text_clean"])
test_final["bert_token_count"] = get_token_counts(test_final["text_clean"])
""")

add_markdown("## Step 17 - Token Length Distribution")
add_code("""
desc = train_final["bert_token_count"].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99])
display(desc)

def print_coverage(df, name):
    print(f"--- {name.upper()} COVERAGE ---")
    total = len(df)
    for max_l in [128, 256, 384, 512]:
        fits = (df["bert_token_count"] <= max_l).sum()
        pct_fits = (fits / total) * 100
        print(f"Max length = {max_l}")
        print(f"Fits completely: {pct_fits:.2f}%")
        print(f"Would be truncated: {100 - pct_fits:.2f}%\\n")

print_coverage(train_final, "train")
print_coverage(val_final, "validation")
print_coverage(test_final, "test")
""")

add_markdown("## Step 18 - Token Length Analysis by Class")
add_code("""
class_stats = []
for label in LABEL_NAMES:
    sub = train_final[train_final["label_name"] == label]["bert_token_count"]
    if len(sub) == 0:
        continue
    total = len(sub)
    class_stats.append({
        "class": label,
        "count": total,
        "median": sub.median(),
        "90th_percentile": sub.quantile(0.90),
        "95th_percentile": sub.quantile(0.95),
        "percentage_fitting_128": (sub <= 128).sum() / total * 100,
        "percentage_fitting_256": (sub <= 256).sum() / total * 100,
        "percentage_fitting_384": (sub <= 384).sum() / total * 100,
        "percentage_fitting_512": (sub <= 512).sum() / total * 100
    })

class_stats_df = pd.DataFrame(class_stats)
display(class_stats_df)
class_stats_df.to_csv(TOKEN_RESULTS_DIR / "token_length_by_class.csv", index=False)
""")

add_markdown("## Step 19 - Token Length Plots")
add_code("""
p99 = train_final["bert_token_count"].quantile(0.99)
plt.figure(figsize=(10, 5))
plt.hist(train_final["bert_token_count"], bins=100, range=(0, p99))
for ml in [128, 256, 384, 512]:
    plt.axvline(ml, color='r', linestyle='--', alpha=0.5)
plt.title("BERT Token Length Distribution — Training Data")
plt.xlabel("BERT Token Count")
plt.ylabel("Number of Reddit Posts")
plt.tight_layout()
plt.savefig(TOKEN_RESULTS_DIR / "bert_token_length_distribution.png", dpi=150)
plt.show()

# Candidate coverage plot
cov_data = []
total = len(train_final)
for ml in [128, 256, 384, 512]:
    pct = (train_final["bert_token_count"] <= ml).sum() / total * 100
    cov_data.append({"max_length": ml, "coverage_percent": pct})

cov_df = pd.DataFrame(cov_data)
cov_df.to_csv(TOKEN_RESULTS_DIR / "max_length_coverage.csv", index=False)

plt.figure(figsize=(8, 4))
plt.plot(cov_df["max_length"], cov_df["coverage_percent"], marker='o')
plt.title("Max Length vs Coverage")
plt.xlabel("Max Length")
plt.ylabel("Percentage of Posts Fitting")
plt.grid(True)
plt.tight_layout()
plt.savefig(TOKEN_RESULTS_DIR / "max_length_coverage.png", dpi=150)
plt.show()
""")

add_markdown("## Step 20 - Recommendation")
add_code("""
recommendation = ""
for ml in [128, 256, 384, 512]:
    pct = (train_final["bert_token_count"] <= ml).sum() / len(train_final) * 100
    if pct >= 95: # Arbitrary threshold for large majority
        recommendation = ml
        break
if not recommendation:
    recommendation = 512

reason = f"Based on the analysis, {recommendation} is recommended because it covers the large majority without excessive computational cost."

with open(TOKEN_RESULTS_DIR / "max_length_recommendation.txt", "w") as f:
    f.write(f"Recommended MAX_LENGTH: {recommendation}\\n")
    f.write(reason)
    
print(f"Recommended MAX_LENGTH: {recommendation}")
""")

add_markdown("## Step 21 - Diagnosis Masking Stats")
add_code("""
mask_stats = []
for label in LABEL_NAMES:
    sub = train_final[train_final["label_name"] == label]
    if len(sub) == 0:
        continue
    changed = (sub["text_clean"] != sub["text_masked"]).sum()
    mask_stats.append({
        "class": label,
        "total_posts": len(sub),
        "posts_with_explicit_condition_masked": changed,
        "percentage": (changed / len(sub)) * 100
    })

mask_stats_df = pd.DataFrame(mask_stats)
mask_stats_df.to_csv(PREP_RESULTS_DIR / "diagnosis_masking_statistics.csv", index=False)
display(mask_stats_df)
""")

add_markdown("## Step 22 - Final Class Distributions")
add_code("""
dist_list = []
for split_name, df in zip(["train", "validation", "test"], [train_final, val_final, test_final]):
    counts = df["label_name"].value_counts()
    for l, c in counts.items():
        dist_list.append({
            "split": split_name,
            "label_name": l,
            "count": c,
            "percentage": (c / len(df)) * 100
        })

dist_df = pd.DataFrame(dist_list)
dist_df.to_csv(PREP_RESULTS_DIR / "final_class_distribution.csv", index=False)
display(dist_df)
""")

add_markdown("## Step 23 - Final Validation and Verification of Dataset Hashes")
add_code("""
hashes_after = {f.name: hash_file(f) for f in dataset_files if f.is_file()}

with open(PREP_RESULTS_DIR / "raw_dataset_hashes_after.json", "w") as f:
    json.dump(hashes_after, f, indent=2)

assert hashes_before == hashes_after, "Dataset hashes changed! The dataset was modified!"
print("Original Dataset integrity: PASSED")

for split_name, df in zip(["train", "validation", "test"], [train_final, val_final, test_final]):
    assert df["label"].isna().sum() == 0, f"{split_name} has null labels"
    assert df["text_clean"].isna().sum() == 0, f"{split_name} has null text_clean"
    assert (df["text_clean"].str.strip() == "").sum() == 0, f"{split_name} has empty text_clean"
    assert df["text_masked"].isna().sum() == 0, f"{split_name} has null text_masked"
    assert (df["text_masked"].str.strip() == "").sum() == 0, f"{split_name} has empty text_masked"
    assert df["label"].isin(range(8)).all(), f"{split_name} has invalid labels"
    assert df["label_name"].isin(LABEL_NAMES).all(), f"{split_name} has invalid label_names"
    assert "text" in df.columns, f"{split_name} missing raw text column"
    assert "source_split" in df.columns, f"{split_name} missing source_split"
    assert "source_row_id" in df.columns, f"{split_name} missing source_row_id"
    assert df["duplicate_key"].duplicated().sum() == 0, f"{split_name} has duplicate normalized keys"

assert len(overlap_tv) == 0, "Train/val overlap not zero"
assert len(overlap_tt) == 0, "Train/test overlap not zero"
assert len(overlap_vt) == 0, "Val/test overlap not zero"

print("\\nFINAL PROCESSED DATA VALIDATION: PASSED")
""")

add_markdown("## Step 24 - Final Summary")
add_code("""
print("=" * 60)
print("STAGE 2 SUMMARY")
print("=" * 60)
print(f"\\nVirtual environment:\\n{sys.executable}")

print(f"\\nRAW DATA")
print(f"Train: {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test: {len(test_df)}")

print(f"\\nWITHIN-SPLIT DUPLICATES")
print(f"Train: {train_df['duplicate_key'].duplicated(keep=False).sum()}")
print(f"Validation: {val_df['duplicate_key'].duplicated(keep=False).sum()}")
print(f"Test: {test_df['duplicate_key'].duplicated(keep=False).sum()}")

print(f"\\nCONFLICTING-LABEL DUPLICATES")
print(f"Train: {len(train_conflicts)}")
print(f"Validation: {len(val_conflicts)}")
print(f"Test: {len(test_conflicts)}")

print(f"\\nROWS REMOVED FOR WITHIN-SPLIT DEDUPLICATION")
train_rm_within = summary_data[0]['raw_rows'] - summary_data[0]['after_within_split_dedup']
val_rm_within = summary_data[1]['raw_rows'] - summary_data[1]['after_within_split_dedup']
test_rm_within = summary_data[2]['raw_rows'] - summary_data[2]['after_within_split_dedup']
print(f"Train: {train_rm_within}")
print(f"Validation: {val_rm_within}")
print(f"Test: {test_rm_within}")

print(f"\\nROWS REMOVED FOR CROSS-SPLIT LEAKAGE")
train_rm_cross = summary_data[0]['after_within_split_dedup'] - summary_data[0]['after_cross_split_dedup']
val_rm_cross = summary_data[1]['after_within_split_dedup'] - summary_data[1]['after_cross_split_dedup']
test_rm_cross = summary_data[2]['after_within_split_dedup'] - summary_data[2]['after_cross_split_dedup']
print(f"Train: {train_rm_cross}")
print(f"Validation: {val_rm_cross}")
print(f"Test: {test_rm_cross}")

print(f"\\nFINAL PROCESSED DATA")
print(f"Train: {len(train_final)}")
print(f"Validation: {len(val_final)}")
print(f"Test: {len(test_final)}")

print(f"\\nNORMALIZED CROSS-SPLIT OVERLAP")
print(f"Train/Validation: {len(overlap_tv)}")
print(f"Train/Test: {len(overlap_tt)}")
print(f"Validation/Test: {len(overlap_vt)}")

print(f"\\nBERT TOKEN STATISTICS")
print(f"Median: {desc['50%']}")
print(f"75%: {desc['75%']}")
print(f"90%: {desc['90%']}")
print(f"95%: {desc['95%']}")
print(f"99%: {desc['99%']}")
print(f"Max: {desc['max']}")

print(f"\\nMAX_LENGTH COVERAGE")
for row in cov_data:
    print(f"{row['max_length']}: {row['coverage_percent']:.2f}%")

print(f"\\nRECOMMENDED MAX_LENGTH:\\n{recommendation}")

print(f"\\nDIAGNOSIS MASKING")
for stat in mask_stats:
    print(f"{stat['class'].capitalize()}: {stat['percentage']:.2f}%")

print(f"\\nOriginal Dataset integrity:\\nPASSED")
print(f"\\nModel training performed:\\nNO")
print("=" * 60)
""")

notebook = {
    "cells": cells,
    "metadata": {},
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("notebooks/02_preprocessing_and_token_analysis.ipynb", "w", encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Stage 2 Notebook generated.")
