from __future__ import annotations

import re
import json
import os
from pathlib import Path
from datetime import datetime

import pandas as pd
from edgar import Company, set_identity
from edgar.xbrl import XBRLS
from edgar.financials import MultiFinancials
from config.companies import TICKERS, NUM_YEARS
from ingestion.date_utils import get_filing_date

set_identity("Sejal Kasturi sejalkasturi2505@gmail.com")


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

META_COLS: set[str] = {
    "concept", "label", "level",
    "abstract",
    "balance", "weight", "preferred_sign", "parent_concept",
    "unit", "point_in_time", "standard_concept",
    "dimension", "dimension_axis", "dimension_member",
    "dimension_member_label", "dimension_label", "is_breakdown",
}

# Labels (lowercase) whose rows should never be scaled to billions
NO_SCALE_PATTERN = re.compile(
    r"per share|earnings per|weighted average|shares outstanding|basic|diluted",
    re.IGNORECASE,
)

# Labels to hard-filter from output (presentation noise / lease sub-items)
NOISE_LABEL_PATTERN = re.compile(
    r"finance lease",
    re.IGNORECASE,
)

# Base output directories
BASE_DIR = Path("sec_data")

STATEMENT_KEYS = {
    "income_statement": "income_statement",
    "balance_sheet":    "balance_sheet",
    "cash_flow":        "cash_flow",
}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — STRUCTURAL DEDUPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def _dedup_structural(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove genuine XBRL presentation-hierarchy duplicates (Type B).

    A Type B duplicate is a row whose (concept, parent_concept) pair has
    already been seen.  This happens when the XBRL presentation linkbase
    points to the same arc more than once — it is not meaningful content.

    Type A duplicates (same label, different parent) survive because their
    (concept, parent_concept) keys differ.

    Parameters
    ----------
    df : raw Statement DataFrame from edgartools

    Returns
    -------
    df with Type B rows dropped, row order preserved.
    """
    if "concept" not in df.columns or "parent_concept" not in df.columns:
        return df

    seen: set[tuple[str, str]] = set()
    keep: list[bool] = []

    for _, row in df.iterrows():
        concept = str(row.get("concept", ""))
        parent  = str(row.get("parent_concept", ""))
        key     = (concept, parent)

        if key not in seen:
            seen.add(key)
            keep.append(True)
        else:
            keep.append(False)

    return df[keep].copy()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — DISPLAY LABEL CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def _concept_label_map(df: pd.DataFrame) -> dict[str, str]:
    """
    Build concept → human label lookup from the (already-filtered) DataFrame.
    Used to attach readable parent context when resolving visual collisions.
    """
    if "concept" not in df.columns or "label" not in df.columns:
        return {}
    return (
        df[["concept", "label"]]
        .dropna(subset=["concept", "label"])
        .drop_duplicates(subset="concept", keep="first")
        .set_index("concept")["label"]
        .to_dict()
    )


def _indent(label: str, level: int | float | None) -> str:
    """Return label prefixed with (level-1) * 4 spaces."""
    try:
        spaces = "    " * max(0, int(level) - 1)
    except (TypeError, ValueError):
        spaces = ""
    return spaces + label


def _build_display_labels(
    df: pd.DataFrame,
    concept_to_label: dict[str, str],
) -> list[str]:
    """
    Construct the final display string for each row, resolving visual
    collisions with human-readable parent-section context.

    Collision resolution priority
    ─────────────────────────────
    1. No collision          → use raw indented label as-is.
    2. Collision found       → append "(Parent Section Label)" where the
                               parent label is looked up from concept_to_label.
    3. Parent label missing  → fall back to the concept's local name
                               (the part after the colon in "us-gaap:Revenues").
    """
    seen: dict[str, int] = {}
    result: list[str] = []

    for _, row in df.iterrows():
        raw_label = str(row.get("label", row.get("concept", "?")))
        level     = row.get("level", 1)
        base      = _indent(raw_label, level)

        if base not in seen:
            seen[base] = 1
            result.append(base)
        else:
            seen[base] += 1

            parent_concept = str(row.get("parent_concept", ""))
            parent_label   = concept_to_label.get(parent_concept, "").strip()

            if parent_label:
                qualified = f"{base} ({parent_label})"
            else:
                local_name = str(row.get("concept", "")).split(":")[-1]
                qualified  = f"{base} ({local_name})" if local_name else base

            result.append(qualified)

    return result


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CLEANER
# ══════════════════════════════════════════════════════════════════════════════

def clean_statement(df: pd.DataFrame, billions: bool = True) -> pd.DataFrame:
    """
    Convert raw Statement.to_dataframe() output into a clean, presentation-
    quality DataFrame suitable for display or Excel export.

    Pipeline
    ────────
    1.  Identify value (period) columns.
    2.  Drop abstract header rows (no numeric content).
    3.  Drop all-NaN rows.
    4.  Hard-filter noisy taxonomy labels (finance lease sub-items, etc.).
    5.  Structural deduplication: (concept, parent_concept) key.
    6.  Build human-readable display labels with collision resolution.
    7.  Keep label + value columns; set label as index.
    8.  Coerce to numeric.
    9.  Scale to USD billions (skip per-share / share-count rows).
    10. Shorten column names to YYYY-MM.
    """
    if df is None or df.empty:
        raise ValueError("Empty statement DataFrame received.")

    # ── 1. Value columns ─────────────────────────────────────────────────────
    value_cols = [c for c in df.columns if c not in META_COLS]
    if not value_cols:
        raise ValueError(
            f"No period columns found. Columns present: {df.columns.tolist()}"
        )

    # ── 2. Drop abstract rows ─────────────────────────────────────────────────
    if "abstract" in df.columns:
        df = df[~df["abstract"].fillna(False).astype(bool)].copy()

    # ── 3. Drop all-NaN rows ──────────────────────────────────────────────────
    df = df[df[value_cols].notna().any(axis=1)].copy()

    # ── 4. Hard noise filter ──────────────────────────────────────────────────
    if "label" in df.columns:
        df = df[
            ~df["label"].str.contains(NOISE_LABEL_PATTERN, na=False)
        ].copy()

    # ── 5. Structural deduplication ───────────────────────────────────────────
    #df = _dedup_structural(df)

    # ── 6. Display labels ─────────────────────────────────────────────────────
    concept_to_label = _concept_label_map(df)
    df["_label"] = _build_display_labels(df, concept_to_label)

    # Remove only TRUE duplicate rows (same label + same values)
    temp = df[["_label"] + value_cols].copy()
    temp["_fingerprint"] = temp[value_cols].apply(
        lambda row: "|".join(row.fillna("").map(str)),
        axis=1
    )
    mask = ~temp.duplicated(
        subset=["_label", "_fingerprint"],
        keep="first"
    )
    df = df[mask].copy()

    # ── 7. Subset & index ─────────────────────────────────────────────────────
    out = (
        df[["_label"] + value_cols]
        .set_index("_label")
        .rename_axis(None)
    )

    # ── 8. Numeric coercion ───────────────────────────────────────────────────
    out = out.apply(pd.to_numeric, errors="coerce")

    # ── 9. Scale to billions ──────────────────────────────────────────────────
    if billions:
        no_scale = out.index.str.contains(NO_SCALE_PATTERN, regex=True, na=False)
        out.loc[~no_scale] = out.loc[~no_scale] / 1e9
        out = out.round(3)

    # ── 10. Shorten column names ──────────────────────────────────────────────
    out.columns = [str(c)[:7] for c in out.columns]

    return out


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE-PERIOD FETCHERS
# ══════════════════════════════════════════════════════════════════════════════

def fetch_income_statement(ticker: str, period: str = "annual") -> pd.DataFrame:
    """period: 'annual' (10-K) or 'quarterly' (10-Q)"""
    company = Company(ticker)
    fin = (
        company.get_financials()
        if period == "annual"
        else company.get_quarterly_financials()
    )
    if fin is None:
        raise RuntimeError(f"No {period} filing found for {ticker}.")

    stmt = fin.income_statement()
    if stmt is None:
        raise RuntimeError("Income statement not available in this filing.")

    return clean_statement(stmt.to_dataframe(view="standard"))


def fetch_balance_sheet(ticker: str, period: str = "annual") -> pd.DataFrame:
    company = Company(ticker)
    fin = (
        company.get_financials()
        if period == "annual"
        else company.get_quarterly_financials()
    )
    if fin is None:
        raise RuntimeError(f"No filing found for {ticker}.")

    stmt = fin.balance_sheet()
    if stmt is None:
        raise RuntimeError("Balance sheet not available in this filing.")

    return clean_statement(stmt.to_dataframe(view="standard"))


def fetch_cash_flow(ticker: str, period: str = "annual") -> pd.DataFrame:
    company = Company(ticker)
    fin = (
        company.get_financials()
        if period == "annual"
        else company.get_quarterly_financials()
    )
    if fin is None:
        raise RuntimeError(f"No filing found for {ticker}.")

    stmt = fin.cashflow_statement()
    if stmt is None:
        raise RuntimeError("Cash flow statement not available in this filing.")

    df = stmt.to_dataframe(view="standard")
    return clean_statement(df)


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-PERIOD: last N annual filings stitched
# ══════════════════════════════════════════════════════════════════════════════

def fetch_multi_period(
    ticker: str,
    n: int = 4,
    statement: str = "income",
) -> pd.DataFrame:
    company  = Company(ticker)
    filings = company.get_filings(form="10-K").latest(n_years)
    xbrls    = XBRLS.from_filings(filings)
    multi    = MultiFinancials(xbrls)

    stmt_map = {
        "income"  : multi.income_statement,
        "balance" : multi.balance_sheet,
        "cashflow": multi.cashflow_statement,
    }
    if statement not in stmt_map:
        raise ValueError(f"statement must be one of: {list(stmt_map)}")

    stmt = stmt_map[statement]()
    if stmt is None:
        raise RuntimeError(f"Could not build stitched {statement} statement.")

    # StitchedStatement does NOT accept view= keyword
    return clean_statement(stmt.to_dataframe())


# ══════════════════════════════════════════════════════════════════════════════
# XBRL FACTS
# ══════════════════════════════════════════════════════════════════════════════

def get_xbrl_facts(ticker: str, concept: str = "Revenues") -> pd.DataFrame:
    """
    Fetch raw XBRL facts for a specific concept.

    v5.x column names:
        'form_type'     (not 'form')
        'period_end'    (not 'end')
        'numeric_value' (not 'val')
    """
    company = Company(ticker)
    facts   = company.get_facts()
    if facts is None:
        raise RuntimeError(f"No XBRL facts available for {ticker}.")

    df = facts.to_dataframe(include_metadata=True)

    df_filtered = df[
        df["concept"].str.contains(concept, case=False, na=False)
    ].copy()

    if "form_type" in df_filtered.columns:
        df_filtered = df_filtered[
            df_filtered["form_type"].isin(["10-K", "10-Q"])
        ]

    if "period_end" in df_filtered.columns:
        df_filtered = df_filtered.sort_values("period_end", ascending=False)

    display_cols = [
        c for c in
        ["concept", "period_end", "numeric_value", "unit",
         "form_type", "fiscal_year", "fiscal_period"]
        if c in df_filtered.columns
    ]
    print(f"\n--- XBRL Facts: {concept} for {ticker} ---")
    print(df_filtered[display_cols].head(20).to_string(index=False))

    return df_filtered


# ══════════════════════════════════════════════════════════════════════════════
# PRETTY PRINTER
# ══════════════════════════════════════════════════════════════════════════════

def print_statement(df: pd.DataFrame, title: str = "") -> None:
    COL_W = 14
    WIDTH = 80

    print(f"\n{'=' * WIDTH}")
    print(f"  {title}  (USD Billions)")
    print(f"{'=' * WIDTH}")
    print(f"{'Item':<46}" + "".join(f"{c:>{COL_W}}" for c in df.columns))
    print("-" * WIDTH)

    for label, row in df.iterrows():
        label_str = str(label)
        is_top    = not label_str.startswith("    ")
        prefix    = "► " if is_top else "  "
        vals      = "".join(
            f"{v:>{COL_W}.3f}" if pd.notna(v) else f"{'—':>{COL_W}}"
            for v in row
        )
        print(f"{prefix}{label_str[:44]:<44}{vals}")

    print("=" * WIDTH)


def derive_fiscal_year(stmts):
    """
    Determine the fiscal year from the actual financial-statement columns.

    Example:
        2024-09, 2023-09, 2022-09 -> 2024
    """
    years = []

    for df in stmts.values():
        for col in df.columns:
            col = str(col).strip()

            # Only inspect the first four characters for a year.
            if len(col) >= 4 and col[:4].isdigit():
                year = int(col[:4])

                # Avoid clearly invalid years.
                if 1900 <= year <= 2100:
                    years.append(year)

    return str(max(years)) if years else ""


# ══════════════════════════════════════════════════════════════════════════════
# FILING METADATA EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def _extract_filing_metadata(filing) -> dict:
    """
    Extract citation-relevant metadata from a single 10-K filing object.

    Returns a dict with:
        filing_date : str  (YYYY-MM-DD)
        source_url  : str  (SEC EDGAR viewer URL)
        accession_no: str
        fiscal_year : str  (YYYY derived from filing_date)
    """
    filing_date  = ""
    accession_no = ""
    source_url   = ""

    try:
        # edgartools exposes .filing_date or .date
        raw_date = getattr(filing, "filing_date", None) or getattr(filing, "date", None)
        if raw_date is not None:
            filing_date = str(raw_date)[:10]          # "YYYY-MM-DD"
    except Exception:
        pass

    try:
        accession_no = str(getattr(filing, "accession_no", "") or "")
        # Normalise "0000320193-24-000123" → same string (already normalised)
        accession_no = accession_no.strip()
    except Exception:
        pass

    try:
        # Build the SEC EDGAR viewer URL
        cik = str(getattr(filing, "cik", "") or "").lstrip("0")
        if cik and accession_no:
            acc_nodash = accession_no.replace("-", "")
            source_url = (
                f"https://www.sec.gov/cgi-bin/browse-edgar"
                f"?action=getcompany&CIK={cik}"
                f"&type=10-K&dateb=&owner=include&count=40"
            )
            # Prefer the direct filing index when we have both parts
            source_url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik}"
                f"/{acc_nodash}/{accession_no}-index.htm"
            )
    except Exception:
        pass

    return {
        "filing_date": filing_date,
        "accession_no": accession_no,
        "source_url": source_url,
        "fiscal_year": "",
    }


# ══════════════════════════════════════════════════════════════════════════════
# FOLDER CREATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _make_dirs(ticker: str, fiscal_year: str):

    year_path = BASE_DIR / ticker / fiscal_year

    year_path.mkdir(
        parents=True,
        exist_ok=True
    )

    return year_path


# ══════════════════════════════════════════════════════════════════════════════
# JSON CONVERSION HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _df_to_json_rows(df: pd.DataFrame) -> list[dict]:
    """
    Convert a cleaned statement DataFrame to the retrieval-friendly row
    format required by the JSON schema.

    Each row becomes:
        {
            "label" : "Net sales",
            "values": {"2025-09": 391.035, "2024-09": 383.285}
        }

    NaN values are omitted from each row's `values` dict so downstream
    chunkers and vector DB loaders can safely iterate without null checks.
    """
    rows = []
    for label, series in df.iterrows():
        values = {
            str(col): round(float(val), 3)
            for col, val in series.items()
            if pd.notna(val)
        }
        if values:                       # skip rows that are all-NaN after filter
            rows.append({"label": str(label), "values": values})
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE-FILING STATEMENT FETCHER WITH METADATA
# ══════════════════════════════════════════════════════════════════════════════

def _fetch_statements_from_filing(filing, ticker: str) -> dict[str, pd.DataFrame]:
    """
    Extract statements directly from ONE filing.
    """

    stmts = {}

    try:
        financials = filing.obj().financials
    except Exception as e:
        print(f"    [ERROR] Could not load filing financials: {e}")
        return stmts

    statement_map = {
        "income_statement": financials.income_statement,
        "balance_sheet": financials.balance_sheet,
        "cash_flow": financials.cashflow_statement,
    }

    for key, getter in statement_map.items():

        try:
            stmt = getter()

            if stmt is None:
                print(f"    [WARN] {key} not available")
                continue

            raw_df = stmt.to_dataframe(view="standard")

            cleaned = clean_statement(raw_df)

            if cleaned.empty:
                print(f"    [WARN] Empty cleaned dataframe for {key}")
                continue

            stmts[key] = cleaned

            print(f"    [OK] Extracted {key}")

        except Exception as e:
            print(f"    [WARN] Failed {key}: {e}")

    return stmts


# ══════════════════════════════════════════════════════════════════════════════
# XLSX EXPORT — SINGLE YEAR
# ══════════════════════════════════════════════════════════════════════════════

def _export_xlsx_year(
    stmts: dict[str, pd.DataFrame],
    xlsx_dir: Path,
    ticker: str,
    fiscal_year: str,
) -> None:
    """
    Export each statement as a separate, formatted XLSX file into xlsx_dir.
    """
    file_map = {
        "income_statement": "income_statement.xlsx",
        "balance_sheet":    "balance_sheet.xlsx",
        "cash_flow":        "cash_flow.xlsx",
    }

    for key, filename in file_map.items():
        df = stmts.get(key)
        if df is None or df.empty:
            continue

        out_path = xlsx_dir / filename

        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=key[:31])          # sheet name ≤31 chars

            # ── Basic formatting via openpyxl ─────────────────────────────
            from openpyxl.styles import Font, PatternFill, Alignment, numbers
            ws = writer.sheets[key[:31]]

            # Header row — bold, light blue fill
            header_fill = PatternFill("solid", start_color="BDD7EE")
            for cell in ws[1]:
                cell.font      = Font(bold=True, name="Arial", size=10)
                cell.fill      = header_fill
                cell.alignment = Alignment(horizontal="center")

            # Label column — widen
            ws.column_dimensions["A"].width = 52

            # Value columns — right-align, number format, standard width
            for col_idx in range(2, ws.max_column + 1):
                col_letter = ws.cell(row=1, column=col_idx).column_letter
                ws.column_dimensions[col_letter].width = 16
                for row_idx in range(2, ws.max_row + 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    cell.alignment  = Alignment(horizontal="right")
                    cell.number_format = '#,##0.000;(#,##0.000);"-"'

            # Freeze first row + first column
            ws.freeze_panes = "B2"

            # Source note in bottom-left
            note_row = ws.max_row + 2
            ws.cell(row=note_row, column=1).value = (
                f"Source: SEC EDGAR 10-K  |  Ticker: {ticker}  "
                f"|  Fiscal Year: {fiscal_year}  |  Units: USD Billions"
            )
            ws.cell(row=note_row, column=1).font = Font(
                italic=True, color="595959", name="Arial", size=9
            )

        print(f"    [XLSX] Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# JSON EXPORT — SINGLE YEAR
# ══════════════════════════════════════════════════════════════════════════════

def _export_json_year(
    stmts,
    year_dir,
    ticker,
    company_name,
    fiscal_year,
    meta,
):
    """
    Export each statement as a retrieval-friendly JSON file into json_dir.

    Schema
    ──────
    {
        "ticker"        : "AAPL",
        "filing_type"   : "10-K",
        "filing_date"   : "2024-09-28",
        "fiscal_year"   : "2024",
        "statement_type": "income_statement",
        "source_url"    : "https://www.sec.gov/...",
        "accession_no"  : "0000320193-24-000123",
        "units"         : "USD Billions",
        "rows": [
            {
                "label" : "Net sales",
                "values": {"2024-09": 391.035, "2023-09": 383.285}
            },
            ...
        ]
    }
    """
    file_map = {
        "income_statement": "income_statement.json",
        "balance_sheet":    "balance_sheet.json",
        "cash_flow":        "cash_flow.json",
    }

    for key, filename in file_map.items():
        df = stmts.get(key)
        if df is None or df.empty:
            continue

        payload = {

            "ticker": ticker,

            "company_name": company_name,

            "filing_type": "10-K",

            "filing_date": meta.get("filing_date", ""),

            "fiscal_year": fiscal_year,

            "statement_type": key,

            "source_url": meta.get("source_url", ""),

            "accession_no": meta.get("accession_no", ""),

            "units": "USD Billions",

            "rows": _df_to_json_rows(df),
        }

        out_path = year_dir / filename
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        print(f"    [JSON] Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-YEAR PIPELINE  (main entry point per ticker)
# ══════════════════════════════════════════════════════════════════════════════

def export_ticker_pipeline(ticker: str, n_years: int = 5) -> None:
    """
    Full export pipeline for one ticker:

    1. Fetch last `n_years` 10-K filings.
    2. For each filing:
       a. Extract filing metadata (date, URL, accession number).
       b. Build all three cleaned statements.
       c. Create output directories  data/xlsx/{ticker}/{year}/
                                     data/json/{ticker}/{year}/
       d. Export three XLSX files.
       e. Export three JSON files.

    Parameters
    ----------
    ticker  : SEC ticker symbol, e.g. "AAPL"
    n_years : Number of annual 10-K filings to process (default 5)
    """
    print(f"\n{'═' * 80}")
    print(f"  PIPELINE: {ticker}  (last {n_years} annual 10-K filings)")
    print(f"{'═' * 80}")

    company = Company(ticker)
    company_name = company.name
    filings = company.get_filings(form="10-K").head(n_years)

    filing_list = list(filings)
    if not filing_list:
        print(f"  [ERROR] No 10-K filings found for {ticker}.")
        return

    for idx, filing in enumerate(filing_list, start=1):
        print(f"\n  [{idx}/{len(filing_list)}] Processing filing…")

        # ── Metadata ─────────────────────────────────────────────────────────
        meta = _extract_filing_metadata(filing)

        filing_date = meta["filing_date"]

        print(f"    Filing date : {filing_date}")
        print(f"    Accession # : {meta['accession_no']}")

        # ── Fetch statements ──────────────────────────────────────────────────
        try:
            stmts = _fetch_statements_from_filing(filing, ticker)

            if not stmts:
                print("    [WARN] No statements extracted")
                continue

            # Determine the year represented by the financial statements.
            # Do not use filing_date[:4] here because a filing may be submitted
            # in the following calendar year.
            fiscal_year = derive_fiscal_year(stmts)

            if not fiscal_year:
                print("    [WARN] Could not determine fiscal year from statements")
                continue

            # Store the statement fiscal year separately from the SEC filing date.
            meta["fiscal_year"] = fiscal_year

            print(f"    Filing date : {filing_date}")
            print(f"    Fiscal year : {fiscal_year}")

        except Exception as exc:
            print(f"    [ERROR] Statement extraction failed: {exc}")
            continue

        if not stmts:
            print(f"    [WARN] No statements extracted — skipping year {fiscal_year}.")
            continue

        # ── Create directories ────────────────────────────────────────────────
        year_dir = _make_dirs(
            ticker,
            fiscal_year
        )

        # ── Export ────────────────────────────────────────────────────────────
        _export_json_year(
            stmts,
            year_dir,
            ticker,
            company_name,
            fiscal_year,
            meta
        )

    print(f"\n  [DONE] {ticker} pipeline complete.")


# ══════════════════════════════════════════════════════════════════════════════
# EXCEL EXPORT  (original single-ticker, all-in-one workbook — preserved)
# ══════════════════════════════════════════════════════════════════════════════

def export_to_excel(ticker: str, path: str | None = None) -> None:
    if path is None:
        out_dir = XLSX_DIR / ticker
        out_dir.mkdir(parents=True, exist_ok=True)
        path = str(out_dir / f"{ticker}_financials.xlsx")
    print(f"\nFetching annual financials for {ticker}...")

    stmts = {
        "Income Statement": fetch_income_statement(ticker),
        "Balance Sheet"   : fetch_balance_sheet(ticker),
        "Cash Flow"       : fetch_cash_flow(ticker),
    }

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in stmts.items():
            df.to_excel(writer, sheet_name=name)
            print_statement(df, name)

    print(f"\nSaved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ══════════════════════════════════════════════════════════════════════════
    # BLOCK A — Multi-year structured export pipeline (NEW)
    #   Produces:
    #     data/xlsx/{TICKER}/{YEAR}/income_statement.xlsx  (+ balance, cashflow)
    #     data/json/{TICKER}/{YEAR}/income_statement.json  (+ balance, cashflow)
    # ══════════════════════════════════════════════════════════════════════════
    for ticker in TICKERS:
        try:
            export_ticker_pipeline(
                ticker,
                n_years=NUM_YEARS
            )
        except Exception as e:
            print(f"\n[ERROR] Pipeline failed for {ticker}: {e}")
            continue

    # ══════════════════════════════════════════════════════════════════════════
    # BLOCK B — Original single-workbook export + quarterly + multi-period
    #           (preserved exactly as before)
    # ══════════════════════════════════════════════════════════════════════════
