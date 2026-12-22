"""
Data ingestion + validation.

Accepts
  * the Kaggle `water_potability.csv` (9 parameters + Potability, no location/time)
  * the project's monitoring-network format (station, location, date + parameters)
  * any CSV/Excel whose columns match after alias mapping (pH, TDS, EC, NO3 ...)

Nothing is silently invented: missing lab results stay NaN for the analytics
(imputation happens only inside the ML pipeline), and physically impossible values
are nulled and reported in the data-quality report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .standards import ALL_PARAMETERS, COLUMN_ALIASES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data" / "raw" / "water_monitoring_india.csv"
KAGGLE_DATA = PROJECT_ROOT / "data" / "raw" / "water_potability.csv"

# Hard physical bounds - values outside are instrument/data-entry errors
PHYSICAL_BOUNDS = {
    "ph": (0, 14), "Hardness": (0, 5000), "Solids": (0, 100000), "Chloramines": (0, 50),
    "Sulfate": (0, 5000), "Conductivity": (0, 150000), "Organic_carbon": (0, 500),
    "Trihalomethanes": (0, 2000), "Turbidity": (0, 5000), "Nitrate": (0, 2000),
    "Fluoride": (0, 50), "Arsenic": (0, 5), "Lead": (0, 5), "E_coli": (0, 1e7),
    "Dissolved_oxygen": (0, 25),
}

LOCATION_COLS = ["station_id", "station_name", "city", "state", "latitude", "longitude", "source_type"]


@dataclass
class DataQualityReport:
    n_rows: int = 0
    n_duplicates_removed: int = 0
    parameters_found: List[str] = field(default_factory=list)
    parameters_missing: List[str] = field(default_factory=list)
    missing_pct: dict = field(default_factory=dict)
    impossible_values_nulled: dict = field(default_factory=dict)
    has_locations: bool = False
    has_time: bool = False
    has_label: bool = False
    dataset_kind: str = "custom"
    warnings: List[str] = field(default_factory=list)

    def as_dict(self):
        return self.__dict__.copy()


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        key = str(c).strip()
        rename[c] = COLUMN_ALIASES.get(key, key)
    df = df.rename(columns=rename)
    lower_map = {c.lower(): c for c in ["sample_date", "station_id", "station_name", "city",
                                         "state", "latitude", "longitude", "source_type"]}
    df = df.rename(columns={c: lower_map[c.lower()] for c in df.columns if c.lower() in lower_map})
    for alt in ("date", "Date", "sampling_date", "timestamp"):
        if alt in df.columns and "sample_date" not in df.columns:
            df = df.rename(columns={alt: "sample_date"})
    for alt in ("lat", "Lat"):
        if alt in df.columns and "latitude" not in df.columns:
            df = df.rename(columns={alt: "latitude"})
    for alt in ("lon", "lng", "Long", "Lon"):
        if alt in df.columns and "longitude" not in df.columns:
            df = df.rename(columns={alt: "longitude"})
    return df


def read_any(path_or_buffer) -> pd.DataFrame:
    name = getattr(path_or_buffer, "name", str(path_or_buffer)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(path_or_buffer)
    if name.endswith(".parquet"):
        return pd.read_parquet(path_or_buffer)
    return pd.read_csv(path_or_buffer)


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    rep = DataQualityReport()
    df = _normalise_columns(df.copy())

    params = [p for p in ALL_PARAMETERS if p in df.columns]
    rep.parameters_found = params
    rep.parameters_missing = [p for p in ALL_PARAMETERS if p not in df.columns]
    if not params:
        raise ValueError("No recognised water-quality parameters found. Expected columns such as "
                         "ph, Hardness, Solids, Turbidity ... (see README > Data format).")

    for p in params:
        df[p] = pd.to_numeric(df[p], errors="coerce")
        lo, hi = PHYSICAL_BOUNDS.get(p, (-np.inf, np.inf))
        bad = (df[p] < lo) | (df[p] > hi)
        if bad.any():
            rep.impossible_values_nulled[p] = int(bad.sum())
            df.loc[bad, p] = np.nan

    before = len(df)
    df = df.drop_duplicates()
    rep.n_duplicates_removed = before - len(df)

    rep.has_time = "sample_date" in df.columns
    if rep.has_time:
        df["sample_date"] = pd.to_datetime(df["sample_date"], errors="coerce")
        if df["sample_date"].isna().all():
            rep.has_time = False
    rep.has_locations = {"station_id", "latitude", "longitude"}.issubset(df.columns)
    if "station_id" not in df.columns and "station_name" in df.columns:
        df["station_id"] = df["station_name"]
    rep.has_label = "Potability" in df.columns
    if rep.has_label:
        df["Potability"] = pd.to_numeric(df["Potability"], errors="coerce")

    if "sample_id" not in df.columns:
        df.insert(0, "sample_id", [f"S{i:05d}" for i in range(1, len(df) + 1)])

    if set(params) == set(ALL_PARAMETERS[:9]) and not rep.has_locations:
        rep.dataset_kind = "kaggle_potability"
        rep.warnings.append("Kaggle potability file detected: no location/time columns, so maps, "
                            "trends and station analytics are disabled.")
        if df["Solids"].median() > 5000:
            rep.warnings.append("'Solids' median > 5,000 mg/L - far above the BIS TDS limit (500). "
                                "This is a known quirk of the Kaggle file; most samples will fail TDS.")
    elif rep.has_locations and rep.has_time:
        rep.dataset_kind = "monitoring_network"

    rep.n_rows = len(df)
    rep.missing_pct = {p: round(100 * df[p].isna().mean(), 1) for p in params}
    for p, pct in rep.missing_pct.items():
        if pct > 30:
            rep.warnings.append(f"{p}: {pct}% missing - treat analytics for this parameter with caution.")
    return df.reset_index(drop=True), rep


def load_dataset(path: Optional[str | Path] = None) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load a dataset (default: the bundled monitoring-network data, generated on first run)."""
    if path is None:
        path = DEFAULT_DATA
        if not Path(path).exists():
            from .data_generator import generate_dataset
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            generate_dataset().to_csv(path, index=False)
    return prepare(read_any(path))


def parameter_columns(df: pd.DataFrame) -> List[str]:
    return [p for p in ALL_PARAMETERS if p in df.columns and df[p].notna().any()]
