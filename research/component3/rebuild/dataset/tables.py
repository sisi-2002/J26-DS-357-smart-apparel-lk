"""Read and write the dataset files (gzipped CSV with reproducible bytes)."""
from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import pandas as pd


def write_table(df: pd.DataFrame, path: Path) -> None:
    text = df.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.10g", lineterminator="\n")
    path.write_bytes(gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0))


def read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"machine_id": str, "machine_type": str}, parse_dates=["landmark"],
                     keep_default_na=False, na_values=[""])
    for col in df.columns:
        if col.startswith("y") and col.strip("y").split("_")[0].isdigit():
            df[col] = df[col].astype("Int8")
    return df


def read_meta(folder: Path) -> dict:
    return json.loads((Path(folder) / "dataset_meta.json").read_text(encoding="utf-8"))


def write_meta(meta: dict, folder: Path) -> None:
    (folder / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def new_folder(path: Path, overwrite: bool) -> Path:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
        if not (path / "dataset_meta.json").is_file():
            raise FileExistsError(f"{path} exists and is not a dataset folder; not replacing it")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path
