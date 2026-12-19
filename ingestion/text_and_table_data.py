from edgar import Company, set_identity
from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import json
import os
import re
from bs4 import BeautifulSoup
import pandas as pd
from config.companies import TICKERS, NUM_YEARS

# ── Identity ──────────────────────────────────────────────
set_identity("sejal kasturi sejalkasturi2505@gmail.com")

# ── Config ────────────────────────────────────────────────
OUTPUT_DIR = "sec_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

SECTIONS = {
    "Item 1": "Business",
    "Item 1A": "Risk Factors",
    "Item 1B": "Unresolved Staff Comments",
    "Item 1C": "Cybersecurity",
    "Item 2": "Properties",
    "Item 3": "Legal Proceedings",
    "Item 4": "Mine Safety Disclosures",
    "Item 5": "Market for Registrant's Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities",
    "Item 6": "Reserved",
    "Item 7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "Item 7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "Item 8": "Financial Statements and Supplementary Data",
    "Item 9": "Changes in and Disagreements with Accountants on Accounting and Financial Disclosure",
    "Item 9A": "Controls and Procedures",
    "Item 9B": "Other Information",
    "Item 9C": "Disclosure Regarding Foreign Jurisdictions That Prevent Inspections",
    "Item 10": "Directors, Executive Officers and Corporate Governance",
    "Item 11": "Executive Compensation",
    "Item 12": "Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters",
    "Item 13": "Certain Relationships and Related Transactions, and Director Independence",
    "Item 14": "Principal Accountant Fees and Services",
    "Item 15": "Exhibits and Financial Statement Schedules",
}



# ════════════════════════════════════════════════════════════
#  FIX 1 & 13: SEC TEXT NORMALIZER
#  SEC EDGAR HTML has a pervasive broken-word artifact:
#    "P art I" / "r egistrant" / "Ite m 1"
#  These come from mid-word <span> splits in the HTML.
#  We fix them:
#    a) Inside the cell extractor (build_visual_grid)
#    b) In surrounding_text via normalize_sec_text()
# ════════════════════════════════════════════════════════════

# Pattern A: single-char word fragment followed by rest  "P art" → "Part"
_BROKEN_WORD_RE = re.compile(
    r'(?<!\w)([A-Za-z])\s([a-z]{2,})(?!\w)'
)
# Pattern B: word split in the middle  "Ite m" → "Item"
_BROKEN_MID_RE = re.compile(
    r'([A-Za-z]{2,})\s([a-z]{1,3})(?=\s|\b)'
)


def normalize_sec_text(text: str) -> str:
    """
    Fix broken-word spacing from SEC HTML span-splitting.
    Apply conservatively: only merge when the result is a
    known-good word pattern (lowercase continuation).

    FIX 1 & 13: Applied to both cell text and surrounding_text.
    """
    if not text:
        return text

    # Collapse runs of whitespace first
    text = re.sub(r'\s+', ' ', text).strip()

    # Fix "P art" style: single uppercase letter + space + lowercase word
    text = re.sub(
        r'(?<!\w)([A-Z])\s+([a-z]{2,})(?=\s|\b|$)',
        lambda m: m.group(1) + m.group(2),
        text
    )

    # Fix "r egistrant" style: letter + space + letter (in the middle of what should be a word)
    # Only when there's no plausible sentence boundary
    text = re.sub(
        r'(?<=\b[a-zA-Z])\s(?=[a-zA-Z]\b)',
        '',
        text
    )

    return text


# ════════════════════════════════════════════════════════════
#  VISUAL GRID RECONSTRUCTOR
#  Expands colspan/rowspan into a 2-D string grid.
# ════════════════════════════════════════════════════════════

def build_visual_grid(table_tag) -> list[list[str]]:
    grid: dict[tuple[int, int], str] = {}

    tr_tags = table_tag.find_all("tr", recursive=True)

    for ri, tr in enumerate(tr_tags):
        ci = 0
        for cell in tr.find_all(["td", "th"], recursive=False):

            while (ri, ci) in grid:
                ci += 1

            colspan = int(cell.get("colspan", 1) or 1)
            rowspan = int(cell.get("rowspan", 1) or 1)

            text = cell.get_text(" ", strip=True)
            text = re.sub(r"\s+", " ", text).strip()

            # FIX 1: Fix broken SEC span-word spacing in cell text
            text = normalize_sec_text(text)

            for dr in range(rowspan):
                for dc in range(colspan):
                    grid[(ri + dr, ci + dc)] = text

            ci += colspan

    if not grid:
        return []

    max_row = max(r for r, c in grid) + 1
    max_col = max(c for r, c in grid) + 1

    return [
        [grid.get((ri, ci), "") for ci in range(max_col)]
        for ri in range(max_row)
    ]


# ════════════════════════════════════════════════════════════
#  FIX 2 & 12: LAYOUT / FOOTER TABLE FILTER
#  Extended to catch annual-report page-footer tables,
#  checkbox cover-page tables, bare page-number tables,
#  and TOC tables.
# ════════════════════════════════════════════════════════════

_FOOTER_RE = re.compile(
    r"(^\s*$"
    r"|page\s+\d+"
    r"|exhibit\s+index"
    r"|f-\d+\s*$"
    r"|table\s+of\s+contents"
    r")",
    re.IGNORECASE,
)
_CHECKBOX_RE  = re.compile(r"^[☑☐✓✗xX\[\]]\s*$")
_ANNUAL_RPT_RE = re.compile(r"^202[0-9]\s+annual\s+report\s+\d+$", re.IGNORECASE)


def is_layout_table(grid, table_tag) -> bool:
    """
    FIX 2: Return True for layout/footer/cover-page tables.
    Catches:
      • Empty / very sparse tables
      • Checkbox-dominant (cover-page filer status)
      • Bare page-number tables
      • Annual-report footer tables  ("2025 Annual Report 47")
      • Single-cell spacers
    """
    if not grid:
        return True

    all_text = [c for row in grid for c in row if c.strip()]
    if not all_text:
        return True

    # Tiny spacers
    if len(all_text) <= 2 and all(len(t) < 5 for t in all_text):
        return True

    # Annual-report page-footer tables  e.g. ["2025 Annual Report", "47"]
    flat_lower = " ".join(all_text).strip().lower()
    if _ANNUAL_RPT_RE.match(flat_lower):
        return True
    # variant: two-cell version
    if len(all_text) == 2:
        combined = " ".join(all_text).lower()
        if re.match(r"202[0-9]\s+annual\s+report\s+\d+", combined):
            return True

    # All cells are footer-pattern
    if all(_FOOTER_RE.search(t) for t in all_text):
        return True

    # Checkbox-dominant (≥40 % of cells are checkboxes)
    cb = [t for t in all_text if _CHECKBOX_RE.match(t)]
    if len(cb) / len(all_text) >= 0.4:
        return True

    # All non-empty cells are bare page numbers (1–3 digits)
    if all(re.match(r"^\d{1,3}$", t) for t in all_text):
        return True

    # Single-column, no numbers, very short → label/spacer
    num_cols = max(len(r) for r in grid) if grid else 0
    has_numbers = bool(re.search(r"\d", " ".join(all_text)))
    if num_cols == 1 and not has_numbers and len(all_text) <= 3:
        return True

    # Tiny mostly-digit table (page numbers squeaking through)
    non_empty = [t for t in all_text if t.strip()]
    if (
        len(non_empty) <= 3
        and sum(1 for t in non_empty if t.isdigit()) >= len(non_empty) * 0.6
    ):
        return True

    return False


# ════════════════════════════════════════════════════════════
#  FIX 5: TOC TABLE FILTER
# ════════════════════════════════════════════════════════════

_TOC_HEADER_RE = re.compile(r"\bpage\b", re.IGNORECASE)

def is_toc_table(grid) -> bool:
    """
    FIX 5: Detect Table-of-Contents tables.
    Signals: a row whose cells include both "Item" and "Page",
    or a table where every row has a trailing bare page number.
    """
    if not grid:
        return False

    # Check if first non-empty row is a TOC header
    for row in grid[:3]:
        flat = " ".join(row).lower()
        if re.search(r"\bitem\b", flat) and re.search(r"\bpage\b", flat):
            return True

    # Check if rows follow pattern: [text ..., single digit]
    # (page-number column at end)
    page_number_rows = 0
    data_rows = [r for r in grid if any(c.strip() for c in r)]
    for row in data_rows:
        non_empty = [c for c in row if c.strip()]
        if len(non_empty) >= 2 and re.match(r"^\d{1,3}$", non_empty[-1]):
            page_number_rows += 1

    if data_rows and page_number_rows / len(data_rows) >= 0.7:
        return True

    return False


# ════════════════════════════════════════════════════════════
#  FIX 6 & 9: NARRATIVE BLOCK DETECTOR
#  Identifies tables that are actually narrative paragraphs
#  forced into table structure by the HTML.
# ════════════════════════════════════════════════════════════

def is_narrative_table(grid) -> bool:
    """
    FIX 6: Return True if the table is a narrative paragraph
    disguised as a table (artificial structure).

    Signals:
      • 1–2 columns
      • Very long cell text (average > 120 chars)
      • No financial values anywhere
      • No year/number columns
    """
    if not grid:
        return False

    num_cols = max(len(r) for r in grid) if grid else 0
    if num_cols > 3:
        return False

    all_text = [c for row in grid for c in row if c.strip()]
    if not all_text:
        return False

    avg_len = sum(len(t) for t in all_text) / len(all_text)

    has_financial = bool(re.search(
        r"\$[\d,]+|[\d]{1,3}(?:,[\d]{3})+|\d+\.\d+%",
        " ".join(all_text)
    ))

    # Very long average cell = paragraph text
    if avg_len > 150 and not has_financial:
        return True

    # Single-column, no numbers → narrative block
    if num_cols <= 1 and not has_financial and len(all_text) >= 2:
        return True

    # 2-column where one column is very long prose
    if num_cols == 2 and not has_financial:
        long_cells = [t for t in all_text if len(t) > 100]
        if len(long_cells) / len(all_text) >= 0.5:
            return True

    return False


# ════════════════════════════════════════════════════════════
#  FIX 14 & 3: MULTI-HEADER NORMALIZER
#  Strict header detection: only <th> elements or bold/strong
#  cells, or a row-0 that has no digits at all, qualify as
#  headers.  Prevents consuming data rows as headers.
# ════════════════════════════════════════════════════════════

_FINANCIAL_VALUE_RE = re.compile(
    r"(\$[\d,\.]+|[\d]{1,3}(?:,[\d]{3})+|\d+\.\d+)"
)


def _row_has_financial_values(row: list[str]) -> bool:
    return any(_FINANCIAL_VALUE_RE.search(c) for c in row)


def _row_has_any_digit(row: list[str]) -> bool:
    return any(re.search(r"\d", c) for c in row)


def _is_header_row(row: list[str], table_tag, row_index: int) -> bool:
    """
    FIX 3 & 14: Strict header detection.
    Only qualifies as header if:
      • The <tr> contains <th> elements, OR
      • All non-empty cells are bold/strong, OR
      • It is row 0 AND has no digits at all.
    Row index > 0 is NEVER auto-promoted on digit-absence alone.
    """
    tr_tags = table_tag.find_all("tr", recursive=True)
    if row_index < len(tr_tags):
        tr = tr_tags[row_index]
        if tr.find("th"):
            return True
        cells = tr.find_all(["td", "th"], recursive=False)
        if cells and all(
            c.find(["b", "strong"]) or "font-weight:700" in (c.get("style") or "")
            for c in cells if c.get_text(strip=True)
        ):
            return True

    if row_index == 0:
        return not _row_has_any_digit(row)

    return False


def normalize_headers(grid, table_tag) -> tuple[int, list[str]]:
    """
    FIX 14: Detect up to 3 header rows using strict _is_header_row().
    Merge multi-row headers vertically, deduplicating repeated text.
    Returns (header_row_count, column_names).
    """
    if not grid:
        return 0, []

    header_row_count = 0
    for ri, row in enumerate(grid[:4]):
        if _is_header_row(row, table_tag, ri):
            header_row_count += 1
        else:
            break

    if header_row_count == 0:
        return 0, [f"_col_{i}" for i in range(len(grid[0]))]

    header_rows = grid[:header_row_count]
    num_cols = max(len(r) for r in grid)
    padded = [r + [""] * (num_cols - len(r)) for r in header_rows]

    columns = []
    for ci in range(num_cols):
        parts = []
        seen: set[str] = set()
        for ri in range(header_row_count):
            val = padded[ri][ci].strip()
            if val and val not in seen:
                parts.append(val)
                seen.add(val)

        # FIX 14: semantic join for multi-row headers
        if len(parts) >= 2:
            col_name = " | ".join(parts)
        elif parts:
            col_name = parts[0]
        else:
            col_name = f"_col_{ci}"   # temporary placeholder

        columns.append(col_name)

    return header_row_count, columns


# ════════════════════════════════════════════════════════════
#  FIX 3 & 11: PROMOTE ROW[0] AS HEADER
#  When all column names are positional (_col_N or col_N),
#  check if row[0] looks like semantic column labels and
#  promote it.  Then rename any remaining _col_N to
#  sequential col_0, col_1, col_2 …
# ════════════════════════════════════════════════════════════

def _looks_like_header_values(vals: list[str]) -> bool:
    """
    Heuristic: a row looks like a header if:
    - At least one non-empty cell
    - No financial values (dollar amounts / comma-thousands)
    - All cells are reasonably short (< 100 chars)
    - Not all cells are the same value
    """
    non_empty = [v for v in vals if v.strip()]
    if not non_empty:
        return False
    has_financial = any(_FINANCIAL_VALUE_RE.search(v) for v in non_empty)
    if has_financial:
        return False
    all_short = all(len(v) < 100 for v in non_empty)
    not_all_same = len(set(non_empty)) > 1 or len(non_empty) == 1
    return all_short and not_all_same


def promote_first_row_as_header(
    columns: list[str],
    data_rows: list[list[str]]
) -> tuple[list[str], list[list[str]]]:
    """
    FIX 3 & 11:
    If ALL columns are positional placeholders (_col_N) AND
    the first data row looks like semantic labels → promote
    that row as the header, then rename any remaining
    positional names to sequential col_0, col_1, col_2 …
    """
    if not data_rows:
        return _rename_positional(columns), data_rows

    all_positional = all(
        re.match(r"^_col_\d+$", c) for c in columns
    )
    if not all_positional:
        return _rename_positional(columns), data_rows

    first_vals = data_rows[0]
    padded_first = first_vals + [""] * (len(columns) - len(first_vals))

    if _looks_like_header_values(padded_first):
        new_columns = [v if v.strip() else f"_col_{ci}"
                       for ci, v in enumerate(padded_first)]
        new_data = data_rows[1:]
        return _rename_positional(new_columns), new_data

    return _rename_positional(columns), data_rows


def _rename_positional(columns: list[str]) -> list[str]:
    """
    FIX 11: Replace _col_N placeholders with sequential col_0, col_1 …
    Real semantic names are kept unchanged.
    """
    counter = 0
    result = []
    for c in columns:
        if re.match(r"^_col_\d+$", c):
            result.append(f"col_{counter}")
            counter += 1
        else:
            result.append(c)
            counter += 1
    return result


# ════════════════════════════════════════════════════════════
#  DUPLICATE COLUMN NAME DISAMBIGUATOR
# ════════════════════════════════════════════════════════════

def disambiguate_column_names(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for col in columns:
        if col not in seen:
            seen[col] = 1
            result.append(col)
        else:
            seen[col] += 1
            result.append(f"{col}_{seen[col]}")
    return result


# ════════════════════════════════════════════════════════════
#  COLSPAN DEDUPLICATOR
# ════════════════════════════════════════════════════════════

def deduplicate_colspan_columns(
    columns: list[str], data_rows: list[list[str]]
) -> tuple[list[str], list[list[str]]]:
    """
    Remove columns that are pure colspan duplicates.
    Two consecutive columns are duplicates if:
      (a) identical header names, AND
      (b) identical data values across every row.
    """
    if not columns:
        return columns, data_rows

    num_cols = len(columns)
    padded = [r + [""] * (num_cols - len(r)) for r in data_rows]

    def identical(ci: int, cj: int) -> bool:
        return all(padded[ri][ci] == padded[ri][cj] for ri in range(len(padded)))

    groups: list[list[int]] = []
    cur = [0]
    for ci in range(1, num_cols):
        prev = cur[-1]
        same_name = columns[ci] == columns[prev]
        both_pos   = (re.match(r"^_?col_\d+$", columns[ci]) and
                      re.match(r"^_?col_\d+$", columns[prev]))
        val_dup = identical(prev, ci)
        if (same_name and val_dup) or (both_pos and val_dup):
            cur.append(ci)
        else:
            groups.append(cur)
            cur = [ci]
    groups.append(cur)

    keep = []
    for grp in groups:
        chosen = grp[0]
        for ci in grp:
            if any(padded[ri][ci].strip() for ri in range(len(padded))):
                chosen = ci
                break
        keep.append(chosen)

    return (
        [columns[ci] for ci in keep],
        [[r[ci] for ci in keep] for r in padded],
    )


def collapse_sparse_duplicate_columns(
    columns: list[str], data_rows: list[list[str]]
) -> tuple[list[str], list[list[str]]]:
    if not data_rows:
        return columns, data_rows

    num_cols = len(columns)
    padded = [r + [""] * (num_cols - len(r)) for r in data_rows]
    keep: list[int] = []

    for ci in range(num_cols):
        cur_vals = [padded[ri][ci].strip() for ri in range(len(padded))]
        if not any(cur_vals):
            continue
        dup = False
        for kci in keep:
            kpt_vals = [padded[ri][kci].strip() for ri in range(len(padded))]
            if all(
                cv == kv or cv == "" or kv == ""
                for cv, kv in zip(cur_vals, kpt_vals)
            ):
                dup = True
                break
        if not dup:
            keep.append(ci)

    return (
        [columns[i] for i in keep],
        [[row[i] for i in keep] for row in padded],
    )


# ════════════════════════════════════════════════════════════
#  FIX 10: PERCENT MERGER (extended)
#  Handles:
#    A: left="22.1"  right="%"         → "22.1%"
#    B: left="22.1"  right="22.1%"     → "22.1%"
#    C: left="(22.1" right="%)"        → "(22.1%)"
#    D: left="22.1"  right="%)"        → "22.1%)"
# ════════════════════════════════════════════════════════════

_NUMBER_RE = re.compile(r"^[\$\(]?[\d,\.]+[\)%]?$")


def merge_percent_cells(grid: list[list[str]]) -> list[list[str]]:
    """
    FIX 10: Merge % cells that SEC colspan-expansion separates.
    Covers patterns A–D described above.
    """
    for row in grid:
        for ci in range(1, len(row)):
            left  = row[ci - 1].strip()
            right = row[ci].strip()

            if not left or not right:
                continue

            # Pattern A & D
            if right in ("%", "%)") and _NUMBER_RE.match(left):
                row[ci - 1] = left + ("%" if right == "%" else "%)")
                row[ci] = ""

            # Pattern B & C
            elif (
                right == left + "%"
                or right == left + "%)"
                or right == left.rstrip("(") + "%)"
            ):
                row[ci - 1] = right
                row[ci] = ""

    return grid


# ════════════════════════════════════════════════════════════
#  EMPTY COLUMN PRUNER  (FIX 8 complement)
# ════════════════════════════════════════════════════════════

def prune_empty_columns(
    columns: list[str], data_rows: list[list[str]]
) -> tuple[list[str], list[list[str]]]:
    if not data_rows:
        return columns, data_rows
    num_cols = len(columns)
    padded = [r + [""] * (num_cols - len(r)) for r in data_rows]
    keep = [
        ci for ci in range(num_cols)
        if any(padded[ri][ci].strip() for ri in range(len(padded)))
    ]
    return (
        [columns[ci] for ci in keep],
        [[r[ci] for ci in keep] for r in padded],
    )


# ════════════════════════════════════════════════════════════
#  ROW-LENGTH VALIDATOR
# ════════════════════════════════════════════════════════════

def validate_row_lengths(
    columns: list[str], data_rows: list[list[str]], table_index: int
) -> list[list[str]]:
    n = len(columns)
    result = []
    for ri, row in enumerate(data_rows):
        if len(row) < n:
            row = row + [""] * (n - len(row))
        elif len(row) > n:
            row = row[:n]
        result.append(row)
    return result


def validate_table_quality(columns, rows, idx):
    warnings = []
    if len(columns) != len(set(columns)):
        warnings.append("duplicate_columns")
    total = sum(len(r) for r in rows)
    empty = sum(1 for r in rows for c in r if not c.strip())
    if total > 0 and empty / total > 0.6:
        warnings.append("sparse_table")
    if warnings:
        print(f"      [WARN] table {idx}: " + ", ".join(warnings))


# ════════════════════════════════════════════════════════════
#  FIX 7: IMPROVED TABLE CLASSIFIER
#  Three levels: financial_quantitative / financial_descriptive
#  / operational / general / narrative
# ════════════════════════════════════════════════════════════

_FIN_KW_RE = re.compile(
    r"\b(revenue|sales|income|loss|expense|earnings|ebitda|cash|"
    r"assets|liabilities|equity|margin|profit|fiscal|quarter|annual|"
    r"dollars|millions|billions|shares|per share|eps|operating|"
    r"balance sheet|cash flow|statement|net|gross|segment)\b",
    re.IGNORECASE,
)
_OPS_KW_RE = re.compile(
    r"\b(employees|headcount|fte|position|facility|location|plant|"
    r"product|segment|region|country|subsidiary|division)\b",
    re.IGNORECASE,
)


def classify_table(columns: list[str], data_rows: list[list[str]]) -> dict:
    """
    FIX 7: Return a dict with 'type' and 'subtype' instead of a
    single broad string.  Uses three-level taxonomy:
      financial_quantitative  — actual dollar/number tables
      financial_descriptive   — has financial keywords but no hard numbers
      operational             — operational/HR/segment data
      general                 — everything else with some structure
    """
    if not data_rows:
        return {"type": "layout", "subtype": "empty"}

    flat = " ".join(columns) + " " + " ".join(
        c for row in data_rows for c in row
    )

    has_dollar   = bool(re.search(r"\$[\d,]+", flat))
    has_comma_k  = bool(re.search(r"[\d]{1,3}(?:,[\d]{3})+", flat))
    has_percent  = bool(re.search(r"\d+\.?\d*%", flat))
    has_numbers  = bool(re.search(r"\d", flat))

    fin_hits     = len(_FIN_KW_RE.findall(flat))
    ops_hits     = len(_OPS_KW_RE.findall(flat))

    if has_dollar or has_comma_k:
        return {"type": "financial", "subtype": "quantitative"}

    if has_percent and fin_hits >= 1:
        return {"type": "financial", "subtype": "percentage"}

    if fin_hits >= 3:
        return {"type": "financial", "subtype": "descriptive"}

    if fin_hits >= 1 and has_numbers:
        return {"type": "financial", "subtype": "mixed"}

    if ops_hits >= 2:
        return {"type": "operational", "subtype": "general"}

    return {"type": "general", "subtype": "data"}


# ════════════════════════════════════════════════════════════
#  FIX 15: SEMANTIC NORMALIZATION LAYER
#  Final pass after all structural fixes are applied.
#  • Strips surrounding whitespace from all cell values
#  • Normalises Unicode quotes / dashes
#  • Removes rows that are still empty after all processing
#  • Removes tables that have no real data rows
#  • Adds a semantic_label field synthesised from column names
# ════════════════════════════════════════════════════════════

_UNICODE_FIXES = str.maketrans({
    "\u2019": "'", "\u2018": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "--",
    "\u00a0": " ", "\u2002": " ", "\u2003": " ",
})


def semantic_normalize(table: dict) -> dict | None:
    """
    FIX 15: Final semantic normalization pass.
    Returns None if the table has no usable data after cleaning.
    """
    rows = table.get("rows", [])
    cols = table.get("columns", [])

    if not rows or not cols:
        return None

    # Normalize cell text
    clean_rows = []
    for row in rows:
        new_row = {}
        for k, v in row.items():
            if k == "_row_index":
                new_row[k] = v
            else:
                v2 = str(v).translate(_UNICODE_FIXES)
                v2 = re.sub(r"\s+", " ", v2).strip()
                new_row[k] = v2
        # FIX 8: Drop rows that are entirely empty after normalization
        vals = [v for k, v in new_row.items() if k != "_row_index"]
        if any(v.strip() for v in vals):
            clean_rows.append(new_row)

    if not clean_rows:
        return None

    # Synthesise a human-readable semantic_label
    label_parts = []
    for c in cols:
        if not re.match(r"^col_\d+$", c) and len(c) <= 60:
            label_parts.append(c)
        if len(label_parts) >= 3:
            break
    table["semantic_label"] = " | ".join(label_parts) if label_parts else "table"
    table["rows"] = clean_rows

    return table


# ════════════════════════════════════════════════════════════
#  FIX 16 / PRODUCTION UPGRADE: SINGLE-PASS DOM SECTION INDEX
# ════════════════════════════════════════════════════════════

_ITEM_NUMBER_TO_KEY = {
    key.split(" ", 1)[1].upper(): key for key in SECTIONS
}
_ITEM_HEADING_RE = re.compile(
    r"^\s*(?:part\s+[ivx]+\s*[-.:]?\s*)?"
    r"item\s+(?P<item>1a|1b|1c|7a|9a|9b|9c|1[0-5]|[1-9])"
    r"\s*[.\-:\u2013\u2014]?\s*(?P<title>.*?)\s*$",
    re.IGNORECASE,
)

# Title-only detection is intentionally anchored. This prevents prose such as
# "our business depends on..." from being treated as an Item 1 heading.
_SECTION_TITLE_PATTERNS = {
    key: re.compile(r"^\s*" + re.escape(name) + r"\s*[.:\-]?\s*$", re.IGNORECASE)
    for key, name in SECTIONS.items()
    if name != "Reserved"
}
_SECTION_TITLE_PATTERNS.update({
    "Item 7": re.compile(
        r"^\s*management[\u2019']s\s+discussion(?:\s+and\s+analysis)?(?:\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations)?\s*[.:\-]?\s*$",
        re.IGNORECASE,
    ),
    "Item 7A": re.compile(
        r"^\s*(?:quantitative\s+and\s+qualitative\s+disclosures\s+about\s+)?market\s+risk\s*[.:\-]?\s*$",
        re.IGNORECASE,
    ),
})
_HEADING_TAGS = frozenset({"p", "div", "span", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6"})


@dataclass(frozen=True)
class SectionMatch:
    """Canonical SEC section context captured during DOM traversal."""

    section_key: str
    section_name: str
    heading_text: str
    confidence: float
    detection_method: str


@dataclass
class DOMTraversalIndex:
    """Single-pass positions and section context for O(1) table lookups."""

    section_positions: list[tuple[int, SectionMatch]]
    table_positions: dict[int, int]
    table_sections: dict[int, SectionMatch]
    table_depths: dict[int, int]


def _normalize_heading_candidate(text: str) -> str:
    text = normalize_sec_text(text).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _classify_heading_text(text: str) -> SectionMatch | None:
    """Match only anchored Item headings or anchored canonical titles."""
    normalized = _normalize_heading_candidate(text)
    if not normalized or len(normalized) > 240:
        return None

    item_match = _ITEM_HEADING_RE.fullmatch(normalized)
    if item_match:
        section_key = _ITEM_NUMBER_TO_KEY.get(item_match.group("item").upper())
        if section_key:
            return SectionMatch(
                section_key=section_key,
                section_name=SECTIONS[section_key],
                heading_text=normalized,
                confidence=1.0,
                detection_method="item_regex",
            )

    for section_key, pattern in _SECTION_TITLE_PATTERNS.items():
        if pattern.fullmatch(normalized):
            return SectionMatch(
                section_key=section_key,
                section_name=SECTIONS[section_key],
                heading_text=normalized,
                confidence=0.75,
                detection_method="title_regex",
            )
    return None


def _dom_depth(tag) -> int:
    depth = 0
    parent = getattr(tag, "parent", None)
    while parent is not None:
        depth += 1
        parent = getattr(parent, "parent", None)
    return depth


def build_dom_traversal_index(soup) -> DOMTraversalIndex:
    """
    Traverse soup.descendants exactly once. A current_section is updated when
    a robust heading match is encountered and copied onto each table node.
    """
    section_positions: list[tuple[int, SectionMatch]] = []
    table_positions: dict[int, int] = {}
    table_sections: dict[int, SectionMatch] = {}
    table_depths: dict[int, int] = {}
    current_section: SectionMatch | None = None

    for position, element in enumerate(soup.descendants):
        if not hasattr(element, "name") or not element.name:
            continue

        tag_name = element.name.lower()
        if tag_name in _HEADING_TAGS:
            # Table cell text is data/TOC content, not a filing section marker.
            if tag_name not in {"td", "th"} or element.find_parent("table") is None:
                raw = element.get_text(" ", strip=True)
                match = _classify_heading_text(raw)
                if match is not None:
                    current_section = match
                    section_positions.append((position, match))

        if tag_name == "table":
            table_identity = id(element)
            table_positions[table_identity] = position
            table_depths[table_identity] = _dom_depth(element)
            if current_section is not None:
                table_sections[table_identity] = current_section

    return DOMTraversalIndex(
        section_positions=section_positions,
        table_positions=table_positions,
        table_sections=table_sections,
        table_depths=table_depths,
    )


def build_section_position_map(soup) -> list[tuple[int, str]]:
    """Backward-compatible wrapper returning the legacy tuple structure."""
    index = build_dom_traversal_index(soup)
    return [(position, match.section_key) for position, match in index.section_positions]


def get_section_for_table(
    table_tag,
    section_positions: list[tuple[int, str]],
    soup,
) -> str:
    """Backward-compatible lookup with one DOM position map construction."""
    element_positions = {
        id(element): position
        for position, element in enumerate(soup.descendants)
        if hasattr(element, "name")
    }
    table_position = element_positions.get(id(table_tag))
    if table_position is None or not section_positions:
        return "Unknown"
    position_keys = [position for position, _ in section_positions]
    insertion_point = bisect_left(position_keys, table_position) - 1
    return section_positions[insertion_point][1] if insertion_point >= 0 else "Unknown"


def _unknown_section_match() -> SectionMatch:
    return SectionMatch("Unknown", "Unknown", "", 0.0, "none")


def _stable_table_id(
    ticker: str | None,
    year: int | str | None,
    raw_table_index: int,
    columns: list[str],
    data_grid: list[list[str]],
) -> str:
    """Create a deterministic filing-local ID, with a hash fallback."""
    if ticker and year:
        safe_ticker = re.sub(r"[^A-Z0-9.-]+", "", ticker.upper()) or "UNKNOWN"
        return f"TBL_{safe_ticker}_{year}_{raw_table_index + 1:05d}"

    fingerprint = json.dumps(
        {"index": raw_table_index, "columns": columns, "rows": data_grid},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"TBL_{hashlib.sha1(fingerprint.encode('utf-8')).hexdigest().upper()[:16]}"


def _table_confidence(
    section_confidence: float,
    columns: list[str],
    rows: list[dict],
    classification: dict,
) -> float:
    """Conservative metadata confidence without changing filter behavior."""
    score = 0.55
    if columns and rows:
        score += 0.20
    if any(not re.match(r"^col_\d+$", column) for column in columns):
        score += 0.10
    if classification.get("type") not in {"layout", "general"}:
        score += 0.05
    score += min(max(section_confidence, 0.0), 1.0) * 0.10
    return round(min(score, 1.0), 2)


# ════════════════════════════════════════════════════════════
#  MAIN TABLE EXTRACTION PIPELINE
# ════════════════════════════════════════════════════════════

def extract_html_tables(
    html_content: str,
    ticker: str | None = None,
    year: int | str | None = None,
) -> list[dict]:
    """
    Full pipeline:
      1.  Parse HTML → all <table> tags
      1b. [FIX 16] Pre-scan DOM for section heading positions
      2.  Build visual grid (colspan/rowspan)
      3.  Filter layout/footer/cover tables        [FIX 2]
      4.  Filter TOC tables                        [FIX 5]
      5.  Filter narrative blocks                  [FIX 6, 9]
      6.  [FIX 16] Assign section via DOM position (replaces
          detect_section on surrounding_text, which was always
          returning Unknown because headings precede the table)
      7.  Normalize multi-row headers              [FIX 3, 14]
      8.  Promote row[0] as header if col_N        [FIX 3, 11]
      9.  Deduplicate colspan columns
     10.  Merge % cells                            [FIX 10]
     11.  Prune empty columns                      [FIX 8]
     12.  Collapse sparse duplicate columns
     13.  Validate row lengths
     14.  Remove empty rows                        [FIX 8]
     15.  Disambiguate duplicate column names
     16.  Build row dicts
     17.  Improved classification                  [FIX 7]
     18.  Semantic normalization                   [FIX 15]
    """
    tables_data = []

    try:
        soup = BeautifulSoup(html_content, "html5lib")
        all_tables = soup.find_all("table")
        print(f"    Found {len(all_tables)} raw HTML tables")
    except Exception as e:
        print(f"    HTML parse error: {e}")
        return []

    # ── FIX 16: Pre-scan document once for section heading positions ──
    # This is the core fix. We walk soup.descendants a single time and
    # record the document-order index of every element whose text matches
    # a known 10-K section heading. For each table we then binary-search
    # this list to find the nearest preceding heading — correctly assigning
    # section context without needing the heading to be inside the table.
    dom_index = build_dom_traversal_index(soup)
    print(f"    Pre-scan found {len(dom_index.section_positions)} section heading markers")

    kept = 0

    for idx, table_tag in enumerate(all_tables):
        try:
            # Step 1: visual grid
            grid = build_visual_grid(table_tag)

            # Step 2: layout / footer filter  [FIX 2]
            if is_layout_table(grid, table_tag):
                continue

            # Step 3: TOC filter  [FIX 5]
            if is_toc_table(grid):
                continue

            # Step 4: narrative block filter  [FIX 6, 9]
            if is_narrative_table(grid):

                flat = " ".join(
                    c for row in grid for c in row
                ).lower()

                # keep important business tables
                important_keywords = [
                    "revenue",
                    "segment",
                    "geographic",
                    "product",
                    "services",
                    "employees",
                    "market",
                    "customers",
                    "cloud",
                    "devices",
                    "subscriptions"
                ]

                has_important = any(k in flat for k in important_keywords)

                if not has_important:
                    continue

            # Step 5: surrounding context for RAG (unchanged — still the
            # table's own text, used by is_financial_statement_table() and
            # stored for semantic context in the vector store)
            surrounding_text = ""
            try:
                raw_ctx = table_tag.get_text(" ", strip=True)[:1500]
                surrounding_text = normalize_sec_text(raw_ctx)
            except Exception:
                pass

            # ── FIX 16: Assign section via DOM pre-scan ──────────────────
            # Previously: section = detect_section(surrounding_text)
            # That always returned "Unknown" because surrounding_text is
            # only the table's own cell content; section headings appear
            # BEFORE the table in the DOM and are never inside the table.
            #
            # Now: we use the pre-built section_positions map to find the
            # nearest preceding heading element in document order.
            # detect_section is kept as a keyword fallback for tables where
            # the pre-scan found no preceding heading (e.g. cover-page tables
            # that survived the layout filter).
            section_match = dom_index.table_sections.get(id(table_tag))
            if section_match is None:
                # Preserve the original keyword fallback, now implemented with
                # the same anchored regex classifier used by DOM tracking.
                fallback_section = detect_section(surrounding_text)
                section_match = (
                    SectionMatch(
                        fallback_section,
                        SECTIONS[fallback_section],
                        "",
                        0.60,
                        "context_regex",
                    )
                    if fallback_section in SECTIONS
                    else _unknown_section_match()
                )
            section = section_match.section_key

            print(f"      table {idx}: detected section = {section}")

            # Step 6: normalize multi-row headers  [FIX 14, 3]
            header_count, columns = normalize_headers(grid, table_tag)
            data_grid = grid[header_count:]

            # Remove rows that exactly mirror the header
            data_grid = [
                row for row in data_grid
                if [c.strip() for c in row[:len(columns)]] != columns
            ]

            # Step 7: deduplicate colspan columns
            columns, data_grid = deduplicate_colspan_columns(columns, data_grid)

            # Step 8: merge % cells  [FIX 10]
            data_grid = merge_percent_cells(data_grid)

            # Step 9: prune empty columns  [FIX 8]
            columns, data_grid = prune_empty_columns(columns, data_grid)

            # Step 10: collapse sparse duplicate columns
            columns, data_grid = collapse_sparse_duplicate_columns(columns, data_grid)

            # Step 11: validate row lengths
            data_grid = validate_row_lengths(columns, data_grid, idx)

            # Step 12: promote row[0] as header if all cols are positional  [FIX 3, 11]
            columns, data_grid = promote_first_row_as_header(columns, data_grid)

            # Step 13: disambiguate duplicate column names
            columns = disambiguate_column_names(columns)

            # Step 14: build row dicts  (FIX 8: skip empty rows)
            rows = []
            for ri, row in enumerate(data_grid):
                if not any(c.strip() for c in row):
                    continue   # FIX 8: skip empty rows
                row_dict = {"_row_index": ri}
                for ci, col in enumerate(columns):
                    row_dict[col] = row[ci] if ci < len(row) else ""
                rows.append(row_dict)

            if not rows:
                continue

            # Step 15: classify  [FIX 7]
            classification = classify_table(columns, data_grid)
            if classification["type"] == "layout":
                continue

            # Step 16: pandas preview
            preview_rows = []
            preview_columns = list(columns)
            shape = None
            try:
                df = pd.DataFrame(data_grid, columns=columns)
                preview_rows = df.fillna("").astype(str).head(5).values.tolist()
                shape = list(df.shape)
            except Exception:
                shape = [len(rows), len(columns)]

            validate_table_quality(columns, data_grid, idx)

            table_id = _stable_table_id(ticker, year, idx, columns, data_grid)
            confidence = _table_confidence(
                section_match.confidence, columns, rows, classification
            )

            table_record = {
                # Existing keys remain unchanged.
                "section": section,
                "table_index":      idx,
                "table_type":       classification["type"],
                "table_subtype":    classification["subtype"],
                "columns":          columns,
                "rows":             rows,
                "multi_header":     header_count > 1,
                "header_row_count": header_count,
                "shape":            shape,
                "surrounding_text": surrounding_text,
                "preview_columns":  preview_columns,
                "preview_rows":     preview_rows,
                # Additive production/RAG metadata.
                "table_id":         table_id,
                "ticker":           ticker,
                "year":             int(year) if str(year).isdigit() else year,
                "section_key":      section_match.section_key,
                "section_name":     section_match.section_name,
                "heading_text":     section_match.heading_text,
                "section_confidence": section_match.confidence,
                "section_detection_method": section_match.detection_method,
                "dom_depth":        dom_index.table_depths.get(id(table_tag), 0),
                "confidence":       confidence,
            }

            # Step 17: semantic normalization  [FIX 15]
            table_record = semantic_normalize(table_record)
            if table_record is None:
                continue

            tables_data.append(table_record)
            kept += 1

        except Exception as e:
            print(f"      Table {idx} failed: {e}")
            continue

    print(f"    Kept {kept} tables (filtered {len(all_tables) - kept} layout/empty/narrative)")
    return tables_data


# ════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════

def safe_get_section(obj, section: str) -> str:
    try:
        content = obj[section]
        return str(content) if content else ""
    except Exception:
        return ""


def normalize_filings(raw, num_years: int):
    if hasattr(raw, "obj"):
        return [raw]
    return list(raw)[:num_years]


# ════════════════════════════════════════════════════════════
#  CORE EXTRACTION
# ════════════════════════════════════════════════════════════

def detect_section(text: str) -> str:
    """
    Regex-based fallback for section detection.

    It first tests individual lines as headings, then tests a short complete
    string. Anchoring prevents ordinary narrative mentions such as
    "the business faces risks" from becoming section boundaries.
    """
    if not text:
        return "Unknown"
    candidates = [line for line in re.split(r"[\r\n]+", text) if line.strip()]
    if len(text) <= 240:
        candidates.append(text)
    for candidate in candidates:
        match = _classify_heading_text(candidate)
        if match is not None:
            return match.section_key
    return "Unknown"


def is_financial_statement_table(table):

    text = (
        table.get("surrounding_text", "") + " " +
        table.get("semantic_label", "")
    ).lower()

    financial_statement_keywords = [
        "statements of operations",
        "statement of operations",
        "income statement",
        "net income",
        "balance sheet",
        "balance sheets",
        "total assets",
        "total liabilities",
        "cash flow",
        "cash flows",
        "operating activities",
        "investing activities",
        "financing activities",
        "comprehensive income"
    ]

    return any(
        keyword in text
        for keyword in financial_statement_keywords
    )


def extract_text_sections(ticker: str) -> list:
    print(f"\n{'─'*40}")
    print(f"  Extracting: {ticker}")
    print(f"{'─'*40}")

    company = Company(ticker)
    results = []
    seen: set = set()

    try:
        raw = company.get_filings(form="10-K").latest(NUM_YEARS)
        filings = normalize_filings(raw, NUM_YEARS)
    except Exception as e:
        print(f"  Failed to fetch filings: {e}")
        return []

    for f in filings:

        filing_date = str(getattr(f, "filing_date", "") or "").strip()
        period_of_report = str(getattr(f, "period_of_report", "") or "").strip()

        if len(filing_date) < 4 or not filing_date[:4].isdigit():
            print(f"Skipping {ticker}: invalid filing date {filing_date}")
            continue

        if len(period_of_report) < 4 or not period_of_report[:4].isdigit():
            print(
                f"Skipping {ticker}: invalid period of report "
                f"{period_of_report}"
            )
            continue

        fiscal_year = period_of_report[:4]

        year_dir = os.path.join(
            OUTPUT_DIR,
            ticker,
            fiscal_year
        )

        os.makedirs(year_dir, exist_ok=True)

        key = (ticker, filing_date)
        if key in seen:
            print(f"  Skipping duplicate: {f.filing_date}")
            continue
        seen.add(key)

        print(f"\n  Filing date: {f.filing_date}")

        try:
            obj = f.obj()
        except Exception as e:
            print(f"    Could not parse filing object: {e}")
            continue

        raw_html   = ""
        all_tables = []

        raw_html = ""
        all_tables = []

        try:
            raw_html = f.html()
            with open(
                os.path.join(year_dir, "filing_10k.html"),
                "w",
                encoding="utf-8"
            ) as fp:
                fp.write(raw_html)

            print("    Extracting tables from FULL filing")

            all_tables = extract_html_tables(
                raw_html, ticker=ticker, year=fiscal_year
            )

            """valid_sections = {
                "Item 1",
                "Item 1A",
                "Item 1C",
                "Item 7",
                "Item 7A",
            }

            all_tables = [
                t for t in all_tables
                if t["section"] in valid_sections
            ]"""

            rag_tables = []
            financial_statement_tables = []

            for table in all_tables:

                if is_financial_statement_table(table):
                    financial_statement_tables.append(table)
                else:
                    rag_tables.append(table)

            print(f"    Structured tables: {len(all_tables)}")
            print(f"    Financial statement tables removed: {len(financial_statement_tables)}")
            print(f"    RAG tables kept: {len(rag_tables)}")

            with open(
                os.path.join(year_dir, "tables.json"),
                "w",
                encoding="utf-8"
            ) as fp:
                json.dump(
                    rag_tables,
                    fp,
                    indent=2,
                    ensure_ascii=False
                )

        except Exception as e:
            print(f"    HTML extraction failed: {e}")

        filing_data = {
            "ticker": ticker,
            "filing_date": filing_date,
            "period_of_report": period_of_report,
            "fiscal_year": int(fiscal_year),
            "form_type": "10-K",
            "sections": {},
        }
        for item, section_name in SECTIONS.items():
            text = safe_get_section(obj, item)
            if not text:
                print(f"    - {item} ({section_name}): not found")
                continue
            print(f"    ✓ {item} ({section_name}): {len(text):,} chars")
            filing_data["sections"][item] = {
                "name": section_name,
                "text": text,
            }

        results.append(filing_data)

        with open(
            os.path.join(year_dir, "text_sections.json"),
            "w",
            encoding="utf-8"
        ) as fp:
            json.dump(
                filing_data,
                fp,
                indent=2,
                ensure_ascii=False
            )

    return results


# ════════════════════════════════════════════════════════════
#  RUN
# ════════════════════════════════════════════════════════════

for ticker in TICKERS:

    extracted = extract_text_sections(ticker)

    if not extracted:
        continue

print(f"\n{'='*60}")
print("ALL EXTRACTIONS COMPLETE")
print(f"{'='*60}")