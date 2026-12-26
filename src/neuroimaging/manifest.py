"""ADNI cohort metadata normalization and manifest builder for Neuro-X.

Supports standard ADNI CSV exports (e.g. ``_50-90__11_13_2026.csv``) as well as
``ADNIMERGE.csv`` with optional baseline-visit filtering, subject-level
deduplication, 6-to-3 clinical staging label mapping, and Pandas or PySpark export
to CSV or Parquet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CLASS_NAMES = ["CN", "MCI", "AD"]
GROUP_TO_CLASS: dict[str, str] = {
    "CN": "CN",
    "SMC": "CN",
    "MCI": "MCI",
    "EMCI": "MCI",
    "LMCI": "MCI",
    "AD": "AD",
}
GROUP_TO_LABEL: dict[str, int] = {
    "CN": 0,
    "SMC": 0,
    "MCI": 1,
    "EMCI": 1,
    "LMCI": 1,
    "AD": 2,
}
LABEL_TO_CLASS: dict[int, str] = {0: "CN", 1: "MCI", 2: "AD"}
BASELINE_VISITS: frozenset[str] = frozenset({"bl", "sc", "v01", "m00"})

_SUBJECT_COL_CANDIDATES = ("Subject", "PTID", "subject_id", "SUBJECT_ID")
_GROUP_COL_CANDIDATES = ("Group", "DX_bl", "DX", "diagnosis", "Diagnosis")
_VISIT_COL_CANDIDATES = ("Visit", "VISCODE", "VISCODE2", "visit")


def normalize_adni_group(group: object) -> str | None:
    """Map raw ADNI clinical group (CN/SMC/MCI/EMCI/LMCI/AD) to 3-class stage."""
    if group is None or (isinstance(group, float) and pd.isna(group)):
        return None
    normalized = str(group).strip().upper()
    return GROUP_TO_CLASS.get(normalized)


def map_adni_label(group: object) -> int | None:
    """Map raw ADNI clinical group to integer staging label (0=CN, 1=MCI, 2=AD)."""
    stage = normalize_adni_group(group)
    return GROUP_TO_LABEL[stage] if stage is not None else None


def _resolve_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate in columns:
            return candidate
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def _build_manifest_pandas(
    csv_path: Path,
    baseline_only: bool,
    deduplicate_subjects: bool,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    cols = list(df.columns)

    subject_col = _resolve_column(cols, _SUBJECT_COL_CANDIDATES)
    group_col = _resolve_column(cols, _GROUP_COL_CANDIDATES)
    visit_col = _resolve_column(cols, _VISIT_COL_CANDIDATES)

    if subject_col is None or group_col is None:
        raise ValueError(
            "ADNI metadata CSV must contain a subject column "
            f"({_SUBJECT_COL_CANDIDATES}) and a group/diagnosis column "
            f"({_GROUP_COL_CANDIDATES}). Found columns: {cols}"
        )

    out = df.copy()
    out["subject_id"] = out[subject_col].astype(str).str.strip()
    out["raw_group"] = out[group_col].astype(str).str.strip().str.upper()
    out["diagnosis"] = out["raw_group"].map(GROUP_TO_CLASS)
    out["label"] = out["raw_group"].map(GROUP_TO_LABEL)

    if visit_col is not None:
        out["visit"] = out[visit_col].astype(str).str.strip().str.lower()
    else:
        out["visit"] = ""

    out = out.dropna(subset=["diagnosis", "label"]).copy()
    out["label"] = out["label"].astype(int)

    if baseline_only and visit_col is not None:
        out = out[out["visit"].isin(BASELINE_VISITS)].copy()

    if deduplicate_subjects:
        out = out.drop_duplicates(subset=["subject_id"], keep="first").copy()

    # Keep canonical columns up front while preserving any extra clinical columns
    canonical = ["subject_id", "raw_group", "diagnosis", "label", "visit"]
    extra_cols = [c for c in out.columns if c not in canonical]
    return out[canonical + extra_cols].reset_index(drop=True)


def _export_with_spark(df: pd.DataFrame, out_path: Path) -> Path:
    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:
        raise ImportError(
            "PySpark is required when use_spark=True. "
            "Install optional dependency 'pyspark>=3.5.0' or run without --use-spark."
        ) from exc

    spark = (
        SparkSession.builder.appName("NeuroX-ADNI-Manifest")
        .master("local[*]")
        .getOrCreate()
    )
    try:
        spark_df = spark.createDataFrame(df)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".parquet":
            spark_df.write.mode("overwrite").parquet(str(out_path))
        else:
            spark_df.write.mode("overwrite").option("header", "true").csv(str(out_path))
    finally:
        spark.stop()
    return out_path


def build_adni_metadata_manifest(
    csv_path: str | Path,
    baseline_only: bool = False,
    deduplicate_subjects: bool = True,
    use_spark: bool = False,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build a normalized 3-class ADNI cohort manifest from an ADNI metadata CSV.

    Args:
        csv_path: Path to an ADNI CSV (``_50-90__11_13_2026.csv`` or ``ADNIMERGE.csv``).
        baseline_only: If True and a visit column exists, keep only baseline visits
            (``bl``, ``sc``, ``v01``, ``m00``).
        deduplicate_subjects: If True, keep one record per unique ``subject_id``
            for cross-sectional cohorts.
        use_spark: If True and ``out_path`` is provided, write the manifest via PySpark.
        out_path: Optional destination ``.csv`` or ``.parquet`` path.

    Returns:
        Normalized ``pandas.DataFrame`` with canonical columns
        ``subject_id``, ``raw_group``, ``diagnosis``, ``label``, and ``visit``.
    """
    src_path = Path(csv_path)
    if not src_path.exists():
        raise FileNotFoundError(f"ADNI metadata CSV not found: {src_path}")

    manifest = _build_manifest_pandas(
        csv_path=src_path,
        baseline_only=baseline_only,
        deduplicate_subjects=deduplicate_subjects,
    )

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if use_spark:
            _export_with_spark(manifest, dest)
        elif dest.suffix.lower() == ".parquet":
            manifest.to_parquet(dest, index=False)
        else:
            manifest.to_csv(dest, index=False)
        logger.info("Saved ADNI manifest (%d rows) -> %s", len(manifest), dest)

    return manifest


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Build normalized 3-class ADNI cohort manifest"
    )
    parser.add_argument("--csv", required=True, help="Path to ADNI metadata CSV")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Filter to baseline visits (bl, sc, v01, m00)",
    )
    parser.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="Keep multiple visits per subject instead of deduplicating",
    )
    parser.add_argument(
        "--use-spark",
        action="store_true",
        help="Export manifest via PySpark (requires optional pyspark package)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output .csv or .parquet file path",
    )
    args = parser.parse_args()

    df_out = build_adni_metadata_manifest(
        csv_path=args.csv,
        baseline_only=args.baseline_only,
        deduplicate_subjects=not args.no_deduplicate,
        use_spark=args.use_spark,
        out_path=args.out,
    )
    print(
        f"Manifest built: {len(df_out)} rows | "
        f"class counts: {df_out['diagnosis'].value_counts().to_dict()}"
    )
