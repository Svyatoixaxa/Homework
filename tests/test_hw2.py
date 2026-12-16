"""Базовые проверки данных и воспроизводимости ноутбука задания 2."""

from pathlib import Path

import nbformat
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "HW2" / "Задание_2_Модели.ipynb"
DATA = ROOT / "auth_events.csv"


def test_data_structure():
    """Проверить обязательные признаки и наличие обоих классов."""
    data = pd.read_csv(DATA, encoding="utf-8-sig")
    required = {
        "event_id",
        "hour",
        "failed_attempts_24h",
        "new_device",
        "unusual_country",
        "vpn_used",
        "is_suspicious",
    }
    assert len(data) == 2400
    assert required.issubset(data.columns)
    assert set(data["is_suspicious"].unique()) == {0, 1}
    assert data["event_id"].is_unique


def test_stratified_split_is_repeatable():
    """Проверить повторяемость и непересечение двух выборок."""
    data = pd.read_csv(DATA, encoding="utf-8-sig")
    X = data.drop(columns=["is_suspicious", "event_id"])
    y = data["is_suspicious"]
    split_a = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    split_b = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_test, _, _ = split_a
    assert X_train.index.equals(split_b[0].index)
    assert X_test.index.equals(split_b[1].index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert len(X_test) == 480


def test_notebook_is_valid():
    """Убедиться, что ноутбук корректен и содержит код и пояснения."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    assert any(cell.cell_type == "code" for cell in notebook.cells)
    assert any(cell.cell_type == "markdown" for cell in notebook.cells)
