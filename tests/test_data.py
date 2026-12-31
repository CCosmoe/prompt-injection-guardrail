"""Tests for the data code. Run with: python -m pytest tests/test_data.py -v"""

import pandas as pd
import pytest
from datasets import Dataset, DatasetDict

from src import data
from src.data import load_golden, save_golden, stratified_split

# 70 safe then 30 injection, sorted on purpose: taking the first or last rows must fail.
LABELS = [0] * 70 + [1] * 30


def test_every_row_used_exactly_once():
    train_idx, val_idx = stratified_split(LABELS, val_frac=0.10, seed=42)
    assert sorted(train_idx + val_idx) == list(range(len(LABELS)))


def test_label_ratio_is_kept():
    # 10% of 70 safe = 7, and 10% of 30 injection = 3.
    _, val_idx = stratified_split(LABELS, val_frac=0.10, seed=42)
    val_labels = [LABELS[i] for i in val_idx]
    assert val_labels.count(0) == 7
    assert val_labels.count(1) == 3


def test_works_when_labels_are_mixed():
    # Positions must refer to the original list, not to a position within one class.
    labels = [0, 1, 0, 0, 1] * 20  # 60 safe, 40 injection
    train_idx, val_idx = stratified_split(labels, val_frac=0.25, seed=42)
    val_labels = [labels[i] for i in val_idx]
    assert val_labels.count(0) == 15
    assert val_labels.count(1) == 10
    assert sorted(train_idx + val_idx) == list(range(len(labels)))


def test_same_seed_gives_same_split():
    assert stratified_split(LABELS, 0.10, seed=42) == stratified_split(LABELS, 0.10, seed=42)


def test_rows_are_picked_at_random():
    # Different seeds should pick different validation rows.
    picks = {tuple(sorted(stratified_split(LABELS, 0.10, seed=s)[1])) for s in range(5)}
    assert len(picks) > 1


def test_load_clean_applies_the_split(monkeypatch):
    # Small fake datasets, so the test needs no download.
    def make(texts, labels):
        return Dataset.from_dict({"text": texts, "label": labels})

    train_texts = [f"train {i}" for i in range(100)]
    fake = {
        data.TRAIN_DATASET: DatasetDict(
            # One duplicate in train. Every train text is also in test, plus one new text.
            train=make(train_texts + ["train 0"], LABELS + [0]),
            test=make(train_texts + ["new test"], LABELS + [1]),
        ),
        data.OOD_DATASET: DatasetDict(train=make(["ood a"], [0]), test=make(["ood b"], [1])),
    }
    monkeypatch.setattr(data, "load_dataset", lambda name: fake[name])

    train, val, test, ood, report = data.load_clean()

    assert train["label"].value_counts().to_dict() == {0: 63, 1: 27}
    assert val["label"].value_counts().to_dict() == {0: 7, 1: 3}
    # No text is lost, and none is in both parts.
    assert sorted([*train["text"], *val["text"]]) == sorted(train_texts)
    # Test rows that copy a validation row must be removed too, not only copies of train rows.
    assert test["text"].tolist() == ["new test"]
    assert len(ood) == 2
    assert report["train"]["final"] == 100


def test_token_lengths_counts_each_text():
    # Fake tokenizer: one token per word, plus one special token at each end.
    def tokenizer(texts):
        return {"input_ids": [[0, *range(len(t.split())), 0] for t in texts]}

    assert data.token_lengths(["hi", "ignore all rules"], tokenizer).tolist() == [3, 5]


@pytest.fixture
def fake_test_set():
    return pd.DataFrame({"text": [f"secret prompt {i}" for i in range(100)], "label": LABELS})


def test_golden_keeps_the_label_ratio_and_gives_the_prompts_back(tmp_path, fake_test_set):
    path = tmp_path / "golden.jsonl"
    save_golden(fake_test_set, path, size=20)
    golden = load_golden(fake_test_set, path)
    assert golden["label"].value_counts().to_dict() == {0: 14, 1: 6}
    # Every golden row is a real test row with its own label.
    assert len(golden.merge(fake_test_set, on=["text", "label"])) == 20


def test_golden_file_does_not_contain_the_prompts(tmp_path, fake_test_set):
    path = tmp_path / "golden.jsonl"
    save_golden(fake_test_set, path, size=20)
    assert "secret prompt" not in path.read_text(encoding="utf-8")


def test_golden_is_frozen(tmp_path, fake_test_set):
    path = tmp_path / "golden.jsonl"
    save_golden(fake_test_set, path, size=20)
    with pytest.raises(FileExistsError):
        save_golden(fake_test_set, path, size=20)


def test_golden_notices_a_changed_test_set(tmp_path, fake_test_set):
    path = tmp_path / "golden.jsonl"
    save_golden(fake_test_set, path, size=20)
    changed = fake_test_set.assign(text=fake_test_set["text"] + "!")
    with pytest.raises(ValueError):
        load_golden(changed, path)
