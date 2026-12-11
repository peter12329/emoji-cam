"""Load raw data, do basic cleaning, and split into train/val/test sets.
Usage:
    python src/data_prep.py --input data/raw/data.csv --target label --task classification
"""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path):
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def clean_data(df, target):
    df = df.drop_duplicates()
    df = df.dropna(subset=[target])                 # rows without a label are useless
    num_cols = df.select_dtypes("number").columns.drop(target, errors="ignore")
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    cat_cols = df.select_dtypes(exclude="number").columns.drop(target, errors="ignore")
    df[cat_cols] = df[cat_cols].fillna("missing")
    print(f"After cleaning: {df.shape[0]} rows")
    return df


def split_data(df, target, task, test_size=0.2, val_size=0.1, seed=42):
    stratify = df[target] if task == "classification" else None
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=stratify
    )
    stratify = train_val[target] if task == "classification" else None
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, random_state=seed, stratify=stratify
    )
    print(f"Train {len(train)} | Val {len(val)} | Test {len(test)}")
    return train, val, test

def save_splits(train, val, test, out_dir="data/processed"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    val.to_csv(out / "val.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"Saved splits to {out}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="path to raw CSV")
    parser.add_argument("--target", required=True, help="name of the label column")
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    args = parser.parse_args()

    df = clean_data(load_data(args.input), args.target)
    train, val, test = split_data(df, args.target, args.task)
    save_splits(train, val, test)