"""Where analysis results live and how they are written / read.

``analysis.*`` modules save their outputs with :func:`save_table` / :func:`save_object`;
the plotting notebook reads them back with :func:`load_table` / :func:`load_object`.
Results go to ``data_results/<section>/``: tables as CSV, networks and plain Python
objects as pickle.
"""

import pickle
import re
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_DIR.parent / "data_clean"
RESULTS_DIR = PROJECT_DIR / "data_results"

_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def _path(section, name, suffix):
    folder = RESULTS_DIR / section
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}{suffix}"


def _coerce_label(label):
    """Year / quantile column names come back from CSV as text: turn them into numbers again."""
    text = str(label)
    if not _NUMBER.match(text):
        return label
    return int(text) if "." not in text else float(text)


def save_table(table, section, name, index=False):
    """Write a DataFrame to ``data_results/<section>/<name>.csv``."""
    path = _path(section, name, ".csv")
    table.to_csv(path, index=index)
    return path


def load_table(section, name, index_col=None):
    """Read a table written by :func:`save_table` (numeric column labels are restored)."""
    table = pd.read_csv(_path(section, name, ".csv"), index_col=index_col)
    table.columns = [_coerce_label(column) for column in table.columns]
    return table


def save_object(obj, section, name):
    """Pickle any Python object (networks, dicts, lists) to ``data_results/<section>/<name>.pkl``."""
    path = _path(section, name, ".pkl")
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)
    return path


def load_object(section, name):
    """Read an object written by :func:`save_object`."""
    with open(_path(section, name, ".pkl"), "rb") as handle:
        return pickle.load(handle)
