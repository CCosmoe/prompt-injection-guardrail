"""M1: load, clean, dedupe, split.

Label convention everywhere in this project: 0 = safe, 1 = injection.
Neither dataset card documents its label numbers; we read sample rows and both already use this.

Usage:
    python -m src.data                  # print what was loaded and what was removed
    python -m src.data --save-golden    # create tests/golden.jsonl (once: it is frozen afterwards)
    python -m src.data --lengths        # token lengths, to choose max_length
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

SEED = 42
VAL_FRAC = 0.10
# Longest input in tokens; the rest is cut off. It is DistilBERT's limit, and we use the same value for
# every model so the comparison is fair. Cuts 2.9% of the training prompts (5.3% of the injections).
MAX_LENGTH = 512
GOLDEN_SIZE = 200
GOLDEN_PATH = Path(__file__).resolve().parent.parent / "tests" / "golden.jsonl"

TRAIN_DATASET = "xTRam1/safe-guard-prompt-injection"  # synthetic: train + in-distribution test
OOD_DATASET = "deepset/prompt-injections"  # out-of-distribution test: NEVER train on this

TOKENIZERS = ["Qwen/Qwen3-0.6B", "distilbert-base-uncased"]  # the models we fine-tune (M3, M4)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep text + label, strip whitespace, drop empty texts, and check the labels are 0/1."""
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].str.strip()
    df = df[df["text"].str.len() > 0]
    assert set(df["label"].unique()) <= {0, 1}, "unexpected label value"
    return df.reset_index(drop=True)


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first copy of each exact text."""
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def drop_leaked(df: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Remove rows of a test set whose text also appears in train."""
    # We remove them from the test side: a test example seen in training only measures memory.
    leaked = df["text"].isin(set(train["text"]))
    return df[~leaked].reset_index(drop=True)


def stratified_split(labels: list[int], val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Split row positions into train and validation, keeping the label ratio.

    Args:
        labels: the label of each row, e.g. [0, 0, 1, 0, 1, ...]
        val_frac: fraction of each class that goes to validation, e.g. 0.10
        seed: the same seed must always give the same split

    Returns:
        (train_idx, val_idx): two lists of row positions. Every row is in exactly one of them.

    Rules:
        - Split each class separately: validation gets round(class_count * val_frac) rows of it.
        - Pick the rows at random, not the first ones (the data may be sorted).
        - No sklearn. Plain Python is enough: `random.Random(seed)` has a `.shuffle(list)` method.
    """
    rng = random.Random(seed)  # our own generator, so the same seed always gives the same split
    train_idx, val_idx = [], []

    for cls in sorted(set(labels)):  # 0, then 1
        positions = [i for i, label in enumerate(labels) if label == cls]
        rng.shuffle(positions)
        n_val = round(len(positions) * val_frac)
        val_idx.extend(positions[:n_val])
        train_idx.extend(positions[n_val:])

    # So far each list is all 0s followed by all 1s. Mix them, or "first 64 rows" would be all safe.
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


# WHEN: at the start of every training and evaluation script, to get the data.
def load_clean() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return (train, val, test, ood, report).

    `report` counts the rows removed at each step. Its "train" row is the count before the
    validation rows are taken out.
    """
    main_ds = load_dataset(TRAIN_DATASET)
    ood_ds = load_dataset(OOD_DATASET)

    raw = {
        "train": main_ds["train"].to_pandas(),
        "test": main_ds["test"].to_pandas(),
        # We never train on the OOD set, so both of its splits can serve as test data.
        "ood": pd.concat([ood_ds["train"].to_pandas(), ood_ds["test"].to_pandas()]),
    }

    # Clean and dedupe each set on its own first, then compare the test sets with train.
    cleaned = {name: clean(df) for name, df in raw.items()}
    final = {name: drop_duplicates(df) for name, df in cleaned.items()}
    report = {
        name: {
            "raw": len(raw[name]),
            "empty": len(raw[name]) - len(cleaned[name]),
            "duplicates": len(cleaned[name]) - len(final[name]),
            "leaked": 0,
        }
        for name in raw
    }
    # Remove leaked rows from test and OOD only. Train is just compared against: it loses nothing.
    for name in ("test", "ood"):
        before = len(final[name])
        # Keep only the test/OOD rows whose text is not in train.
        final[name] = drop_leaked(final[name], final["train"])
        report[name]["leaked"] = before - len(final[name])
    # Nothing is removed here: this only records how many rows each set has now.
    for name in final:
        report[name]["final"] = len(final[name])

    # Split last: duplicates are already gone, so no text can be in both train and validation,
    # and the test sets were checked against all the original train rows, validation included.
    full_train = final["train"]
    train_idx, val_idx = stratified_split(full_train["label"].tolist(), VAL_FRAC, SEED)
    train = full_train.iloc[train_idx].reset_index(drop=True)
    val = full_train.iloc[val_idx].reset_index(drop=True)

    return train, val, final["test"], final["ood"], report


def fingerprint(text: str) -> str:
    """SHA-256 of the text: the same text always gives the same 64 characters."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# WHEN: once, to create the golden set (already done). It is frozen after that.
def save_golden(test: pd.DataFrame, path: Path = GOLDEN_PATH, size: int = GOLDEN_SIZE) -> None:
    """Pick `size` stratified test rows and save their row number, label and fingerprint.

    The prompts themselves are not saved: this repo is public and the dataset lists no license.
    """
    if path.exists():
        raise FileExistsError(f"{path} already exists. The golden set is frozen, so it is not replaced.")
    # Same function as the validation split: the "validation" part is our golden sample.
    _, rows = stratified_split(test["label"].tolist(), size / len(test), SEED)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in sorted(rows):
            text, label = test.loc[row, "text"], int(test.loc[row, "label"])
            f.write(json.dumps({"row": row, "label": label, "sha256": fingerprint(text)}) + "\n")


# WHEN: after the model is trained and scored on the test set. The automatic check (M12) calls it
# on every push, so a change that makes the model worse is caught before deployment.
def load_golden(test: pd.DataFrame, path: Path = GOLDEN_PATH) -> pd.DataFrame:
    """Return the golden rows (text + label), taken from the cleaned test set."""
    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    golden = test.iloc[[item["row"] for item in saved]].reset_index(drop=True)
    # If the dataset or our cleaning changes, row numbers shift. Stop instead of scoring other prompts.
    for item, text, label in zip(saved, golden["text"], golden["label"]):
        if fingerprint(text) != item["sha256"] or label != item["label"]:
            raise ValueError(f"Golden row {item['row']} changed: the test set is not the one we froze.")
    return golden


# WHEN: once per model, before training, to choose max_length.
def token_lengths(texts: list[str], tokenizer) -> pd.Series:
    """Number of tokens in each text, including the special tokens the tokenizer adds."""
    return pd.Series([len(ids) for ids in tokenizer(texts)["input_ids"]])


def print_token_lengths(train: pd.DataFrame) -> None:
    """Show how long the training prompts are, and how many each max_length would cut."""
    # Only train: choosing a setting by looking at the test set would make the test less honest.
    for model_name in TOKENIZERS:
        lengths = token_lengths(train["text"].tolist(), AutoTokenizer.from_pretrained(model_name))
        points = lengths.quantile([0.50, 0.90, 0.95, 0.99, 1.0]).round().astype(int).tolist()
        print(f"\n{model_name}: tokens per training prompt")
        print("  50%={}  90%={}  95%={}  99%={}  longest={}".format(*points))
        for max_length in (128, 256, 512, 1024):
            cut = lengths > max_length
            # Look at injections separately: a cut can remove the attack itself.
            print(f"  max_length={max_length:<5} cuts {cut.mean():>5.1%} of prompts, "
                  f"{cut[train['label'] == 1].mean():>5.1%} of injections")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-golden", action="store_true", help="create tests/golden.jsonl")
    parser.add_argument("--lengths", action="store_true", help="show token lengths of the train set")
    args = parser.parse_args()

    train, val, test, ood, report = load_clean()
    if args.save_golden:
        save_golden(test)
        print(f"Saved the golden set to {GOLDEN_PATH}\n")
    if args.lengths:
        print_token_lengths(train)
        return
    print("Rows removed at each step (train is counted before the validation split):")
    print(pd.DataFrame(report).T.to_string())
    print("\nLabel balance after the split:")
    for name, df in [("train", train), ("val", val), ("test", test), ("ood", ood)]:
        n_inj = int(df["label"].sum())
        print(f"  {name:<6} safe={len(df) - n_inj:>5}  injection={n_inj:>5}  ({n_inj / len(df):.1%} injection)")


if __name__ == "__main__":
    main()
