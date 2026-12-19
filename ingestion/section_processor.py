"""
SEC 10-K — Text / Table Separation  (v5)
=========================================
Input : sec_data/<ticker>/<year>/text_sections.json
Output: sec_data/<ticker>/<year>/separated_text.json

Changes vs v4 (narrative pipeline only — table pipeline unchanged):

  FIX-1  SUBSECTION FORWARD-FILL
         After building rag_narrative, process_all() carries the last known
         subsection forward to any chunk whose subsection is None, but ONLY
         within the same section boundary.  A new section resets the
         carry-forward to None so stale subsections never bleed across
         Item boundaries.

  FIX-2  MICRO-CHUNK CLEANUP (two tiers)
         Tier-A  DROP  — len < 50 chars.  These are orphaned table-caption
                 stubs ("Gross margin:", "Net sales by category:") that were
                 mis-classified as narrative.  They carry zero standalone
                 semantic value and pollute the vector store.
         Tier-B  KEEP  — 50 ≤ len < MIN_CHUNK  (default 100).  These are
                 legitimate single-sentence risk-factor heads or short
                 analytical statements.  They are kept but get their
                 subsection forward-filled like any other chunk.
         MIN_CHUNK can be tuned via the constant below.

  FIX-3  SECTION-BOUNDARY RESET
         Forward-fill resets at each new section_key so Item 1A subsections
         never inherit the last Item 1 subsection.

Preserved: ALL function signatures and logic outside process_all() are
           unchanged.  Only process_all() gains a post-processing pass.
"""

import json
import re
import os

BASE_DIR = "sec_data"

SHORT_BLOCK_LIMIT = 150

# ── Micro-chunk thresholds ────────────────────────────────
DROP_BELOW   = 50    # Tier-A: drop stubs shorter than this (chars)
MIN_CHUNK    = 100   # Tier-B: keep but warn if below this

PAGE_NUM_PATTERN = re.compile(r'^\d{1,3}$')
YEAR_CONCAT_RE   = re.compile(r'^(20\d\d)(20\d\d)$')

_VAL_PAT = r'\(?\$?[\d][\d,.]*\)?%?'
_VAL_RE  = re.compile(_VAL_PAT)

_NOT_MEANINGFUL_RE = re.compile(r'\*{3,}')
_DOUBLE_STAR_RE    = re.compile(r'\*{2}')
_EM_DASH_RE        = re.compile(r'[—–]')


# ──────────────────────────────────────────────────────────
# CLEANING / NORMALIZATION
# ──────────────────────────────────────────────────────────

def normalize_line(line: str) -> str:
    line = re.sub(r'([A-Za-z\)])(?=\d)', r'\1 ', line)
    line = re.sub(r'(?<=\d)([A-Za-z])', r' \1', line)
    line = _NOT_MEANINGFUL_RE.sub(' NOT_MEANINGFUL ', line)
    line = _DOUBLE_STAR_RE.sub(' FOOTNOTE ', line)
    line = _EM_DASH_RE.sub(' MISSING ', line)
    line = re.sub(r'\s+', ' ', line)
    return line.strip()


def looks_numeric_only(line: str) -> bool:
    tokens = line.split()
    if not tokens:
        return False
    numeric = sum(1 for t in tokens if _VAL_RE.fullmatch(t))
    return numeric / len(tokens) >= 0.75


def merge_broken_table_rows(lines: list[str]) -> list[str]:
    merged = []
    i = 0
    while i < len(lines):
        current = lines[i].strip()
        if (
            i + 1 < len(lines)
            and not looks_numeric_only(current)
            and looks_numeric_only(lines[i + 1])
        ):
            merged.append(f"{current}  {lines[i + 1].strip()}")
            i += 2
            continue
        merged.append(current)
        i += 1
    return merged


# ──────────────────────────────────────────────────────────
# BLOCK CLASSIFIER
# ──────────────────────────────────────────────────────────

def classify_block(block: str) -> str:
    stripped = block.strip()

    if PAGE_NUM_PATTERN.match(stripped):
        return "page_number"

    if YEAR_CONCAT_RE.match(stripped):
        return "year_header"

    words   = stripped.split()
    n_words = len(words)
    nums    = _VAL_RE.findall(stripped)
    n_nums  = len(nums)

    if n_words == 0:
        return "narrative"

    density = n_nums / max(n_words, 1)

    prose_score = 0
    prose_patterns = [
        "due to", "driven by", "primarily", "partially offset",
        "compared to", "representing", "growth", "decline",
        "increased", "decreased", "expects", "market",
        "competition", "impact", "result",
    ]
    lowered = stripped.lower()
    for p in prose_patterns:
        if p in lowered:
            prose_score += 1
    if stripped.endswith((".", "?", "!")):
        prose_score += 1
    if n_words >= 12:
        prose_score += 1

    if prose_score >= 3:
        return "narrative"

    if density >= 0.35 and n_nums >= 2 and n_words <= 15:
        return "table_row"

    if n_nums >= 2 and density >= 0.25 and prose_score == 0:
        return "table_row"

    if (
        n_words <= 12
        and n_nums <= 1
        and len(stripped) < SHORT_BLOCK_LIMIT
        and not stripped.endswith(('.', ',', ';', ':'))
    ):
        return "header"

    return "narrative"


# ──────────────────────────────────────────────────────────
# NUMBER NORMALIZER
# ──────────────────────────────────────────────────────────

def _normalise_number(raw: str) -> str:
    raw      = raw.strip()
    negative = raw.startswith('(') and raw.endswith(')')
    core     = re.sub(r'[()$,%]', '', raw).strip()
    if not core:
        return ""
    return f"-{core}" if negative else core


def _format_number(raw_normalised: str, unit: str = "M") -> str:
    if not raw_normalised:
        return raw_normalised
    try:
        negative  = raw_normalised.startswith("-")
        core      = raw_normalised.lstrip("-")
        value     = int(float(core))
        formatted = f"{value:,}"
        prefix    = "-$" if negative else "$"
        return f"{prefix}{formatted}{unit}"
    except ValueError:
        return raw_normalised


# ──────────────────────────────────────────────────────────
# TABLE ROW PARSER
# ──────────────────────────────────────────────────────────

def parse_table_row(raw: str, col_labels: list) -> dict:
    cleaned    = raw.strip()
    tokens     = _VAL_RE.findall(cleaned)
    label_text = cleaned

    for tok in reversed(tokens):
        idx = label_text.rfind(tok)
        if idx != -1 and idx >= len(label_text) - len(tok) - 5:
            label_text = label_text[:idx].rstrip()

    label_text      = label_text.strip() or cleaned
    normalised_vals = [_normalise_number(t) for t in tokens]
    n_cols          = len(col_labels)
    col_dict        = {}
    mismatch        = False

    if n_cols == 0:
        for i, v in enumerate(normalised_vals):
            col_dict[f"col_{i}"] = v
    elif len(normalised_vals) == n_cols:
        for lbl, v in zip(col_labels, normalised_vals):
            col_dict[f"col_{lbl}"] = v
    else:
        mismatch = True
        for i, v in enumerate(normalised_vals):
            key = (
                f"col_{col_labels[i]}" if i < n_cols
                else f"col_extra_{i}"
            )
            col_dict[key] = v

    result = {
        "label":       label_text,
        "values":      normalised_vals,
        "col_mismatch": mismatch,
        "raw":         raw,
    }
    result.update(col_dict)
    return result


# ──────────────────────────────────────────────────────────
# RAG CHUNK BUILDER
# ──────────────────────────────────────────────────────────

def _build_rag_chunk(
    section_key: str,
    section_name: str,
    label: str,
    metric: str,
    col_labels: list,
    values: list,
    unit: str = "M",
) -> str:
    context   = f"[{section_key}]"
    subject   = label if label else metric
    qualifier = (
        f" – {metric}"
        if (metric and metric.lower() != label.lower())
        else ""
    )
    pairs = [
        f"{_format_number(val, unit)} in {lbl}"
        for lbl, val in zip(col_labels, values)
    ]
    value_str = ", ".join(pairs) if pairs else "(no values)"
    return (
        f"{context} {subject}{qualifier}: "
        f"{value_str}. "
        f"(Source: {section_name})"
    )


def _fallback_rag_chunk(
    section_key: str,
    section_name: str,
    raw: str,
) -> dict:
    return {
        "type":     "table",
        "fallback": True,
        "section":  section_key,
        "source":   section_name,
        "text":     f"[{section_key}] Financial table:\n{raw}",
    }


def transform_table_block(
    table_block: dict,
    section_key: str,
    section_name: str,
    unit: str = "M",
):
    structured_rows = []
    rag_chunks      = []
    col_labels      = table_block.get("col_years", [])
    sub_hdr         = " ".join(table_block.get("sub_headers", [])).strip()
    metric          = sub_hdr or section_name
    parsed_rows     = table_block.get("parsed_rows", [])
    mismatch_rows   = [r for r in parsed_rows if r.get("col_mismatch")]
    total_rows      = len(parsed_rows)

    if total_rows > 0 and len(mismatch_rows) / total_rows > 0.5:
        rag_chunks.append(
            _fallback_rag_chunk(section_key, section_name, table_block["raw"])
        )
        for row in parsed_rows:
            structured_rows.append({
                "type":     "financial_metric",
                "section":  section_key,
                "metric":   metric,
                "label":    row.get("label", ""),
                "values":   row.get("values", []),
                "fallback": True,
            })
        return structured_rows, rag_chunks

    for row in parsed_rows:
        label  = row.get("label", "").strip()
        values = row.get("values", [])
        sr = {
            "type":    "financial_metric",
            "section": section_key,
            "metric":  metric,
            "label":   label,
            "values":  values,
        }
        for lbl in col_labels:
            key = f"col_{lbl}"
            if key in row:
                sr[key] = row[key]
        structured_rows.append(sr)

        if label and values:
            text = _build_rag_chunk(
                section_key, section_name,
                label, metric, col_labels, values, unit,
            )
            rag_chunks.append({
                "type":    "table",
                "section": section_key,
                "source":  section_name,
                "text":    text,
            })

    return structured_rows, rag_chunks


# ──────────────────────────────────────────────────────────
# GROUP BLOCKS
# ──────────────────────────────────────────────────────────

def group_blocks(blocks: list) -> list:
    grouped       = []
    table_buf     = []
    table_headers = []
    col_years     = []
    pending_header = None

    def flush_table():
        if table_buf:
            parsed = [parse_table_row(r, col_years) for r in table_buf]
            grouped.append({
                "type":        "table",
                "col_years":   list(col_years),
                "sub_headers": list(table_headers),
                "rows":        list(table_buf),
                "parsed_rows": parsed,
                "raw":         "\n".join(table_buf),
            })
            table_buf.clear()
            table_headers.clear()

    def next_real_type(i: int) -> str:
        for j in range(i + 1, len(blocks)):
            t = blocks[j]["type"]
            if t != "page_number":
                return t
        return "none"

    for i, block in enumerate(blocks):
        btype = block["type"]
        btext = block["text"]

        if btype == "page_number":
            continue

        elif btype == "year_header":
            m = YEAR_CONCAT_RE.match(btext.strip())
            if m:
                col_years = [m.group(1), m.group(2)]
            else:
                found = re.findall(r'20\d\d\+?|\d{4}\+?', btext)
                if len(found) >= 2:
                    col_years = found
            table_headers.append(btext.strip())

        elif btype == "table_row":
            pending_header = None
            table_buf.append(btext)

        elif btype == "header":
            nxt = next_real_type(i)
            if nxt in ("table_row", "year_header"):
                table_headers.append(btext)
                found = re.findall(r'20\d\d\+?', btext)
                if len(found) >= 2:
                    col_years = found
            else:
                flush_table()
                pending_header = btext

        elif btype == "narrative":
            flush_table()
            if pending_header:
                btext          = pending_header + "\n" + btext
                pending_header = None
            grouped.append({"type": "narrative", "text": btext})

    flush_table()
    return grouped


# ──────────────────────────────────────────────────────────
# SUBSECTION EXTRACTOR
# ──────────────────────────────────────────────────────────

def extract_subsection_and_content(text: str):
    lines = text.split("\n")
    if (
        len(lines) > 1
        and len(lines[0].strip()) < 100
        and not lines[0].strip().endswith(".")
    ):
        return lines[0].strip(), "\n".join(lines[1:]).strip()
    return None, text.strip()


# ──────────────────────────────────────────────────────────
# SECTION PROCESSOR
# ──────────────────────────────────────────────────────────

def separate_section(section_data: dict, section_key: str) -> dict:
    raw_text   = section_data.get("text", "")
    raw_blocks = [
        normalize_line(b)
        for b in raw_text.split("\n\n")
        if normalize_line(b)
    ]
    raw_blocks = merge_broken_table_rows(raw_blocks)

    classified = [
        {"type": classify_block(b), "text": b}
        for b in raw_blocks
    ]
    grouped = group_blocks(classified)

    text_blocks     = []
    narrative_store = []

    for g in grouped:
        if g["type"] != "narrative":
            continue

        subsection, content = extract_subsection_and_content(g["text"])

        tb = {
            "section_key":  section_key,
            "section_name": section_data["name"],
            "subsection":   subsection,
            "content":      content,
        }
        text_blocks.append(tb)

        narrative_store.append({
            "type":       "narrative",
            "section":    section_key,
            "source":     section_data["name"],
            "subsection": subsection,
            "text":       content,
        })

    return {
        "name":            section_data["name"],
        "raw_text":        raw_text,
        "text_blocks":     text_blocks,
        "narrative_store": narrative_store,
        "text_count":      len(text_blocks),
    }


# ──────────────────────────────────────────────────────────
# POST-PROCESSING HELPERS  (FIX-1 + FIX-2)
# ──────────────────────────────────────────────────────────

def _is_stub(text: str) -> bool:
    """
    True for orphaned table-caption stubs that carry no standalone
    semantic value.  We drop these entirely (Tier-A).

    Criteria:
      • Shorter than DROP_BELOW chars after stripping, OR
      • Matches a known orphan pattern (ends with ':', is a section
        heading repeat, or is a pure table-intro sentence with no
        analytical content).
    """
    t = text.strip()
    if len(t) < DROP_BELOW:
        return True
    # Table-intro sentences that end with a colon are captions, not analysis
    if t.endswith(":") and len(t) < 120:
        return True
    return False


def _postprocess_narrative(chunks: list[dict]) -> list[dict]:
    """
    Two-pass cleanup applied to the merged rag_narrative list.

    Pass 1 — Drop stubs (Tier-A).
    Pass 2 — Forward-fill subsection within each section boundary.
              A section change resets the carry to None so Item 1A
              never inherits the last subsection from Item 1.
    """
    # Pass 1: drop stubs
    kept = [c for c in chunks if not _is_stub(c["text"])]

    dropped = len(chunks) - len(kept)
    if dropped:
        print(f"  [post] dropped {dropped} stub chunk(s) < {DROP_BELOW} chars or caption-only")

    # Pass 2: forward-fill subsection
    last_section = None
    last_sub     = None
    filled       = 0

    for chunk in kept:
        # Reset carry at every new section boundary
        if chunk["section"] != last_section:
            last_section = chunk["section"]
            last_sub     = None

        if chunk["subsection"] is not None:
            last_sub = chunk["subsection"]
        elif last_sub is not None:
            chunk["subsection"] = last_sub
            filled += 1

    if filled:
        print(f"  [post] forward-filled subsection for {filled} chunk(s)")

    return kept


# ──────────────────────────────────────────────────────────
# PROCESS ALL FILINGS
# ──────────────────────────────────────────────────────────

def process_all(filings: list) -> list:
    results = []

    for filing in filings:
        print(f"\n{filing['ticker']} | {filing['filing_date']}")

        new_sections  = {}
        all_narrative = []

        for item_key, section_data in filing["sections"].items():
            sep = separate_section(section_data, section_key=item_key)
            new_sections[item_key] = sep
            all_narrative.extend(sep.get("narrative_store", []))
            print(f"  {item_key:10} | {sep['text_count']:3} narrative chunks (raw)")

        # ── FIX-1 + FIX-2: post-process merged narrative list ──
        all_narrative = _postprocess_narrative(all_narrative)

        # Sync cleaned list back into per-section narrative_store
        # so sections[item_key].narrative_store is also clean.
        from collections import defaultdict
        by_section = defaultdict(list)
        for chunk in all_narrative:
            by_section[chunk["section"]].append(chunk)

        for item_key, sec in new_sections.items():
            clean = by_section.get(item_key, [])
            sec["narrative_store"] = clean
            sec["text_count"]      = len(clean)

        print(f"  → {len(all_narrative)} narrative chunks after cleanup")

        results.append({
            "ticker": filing["ticker"],
            "company_name": filing.get("company_name", ""),
            "filing_type": filing.get("filing_type", "10-K"),
            "filing_date": filing.get("filing_date", ""),
            "period_of_report": filing.get("period_of_report", ""),
            "fiscal_year": filing.get("fiscal_year", ""),
            "sections": new_sections,
            "rag_narrative": all_narrative,
        })

    return results


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 60)
    print("SEC 10-K — TEXT SEPARATION  v5")
    print("=" * 60)

    for ticker in os.listdir(BASE_DIR):
        ticker_dir = os.path.join(BASE_DIR, ticker)
        if not os.path.isdir(ticker_dir):
            continue

        for year in os.listdir(ticker_dir):
            year_dir = os.path.join(ticker_dir, year)
            if not os.path.isdir(year_dir):
                continue

            input_path  = os.path.join(year_dir, "text_sections.json")
            output_path = os.path.join(year_dir, "separated_text.json")

            if not os.path.exists(input_path):
                continue

            print(f"\nProcessing: {ticker} | {year}")

            try:
                with open(input_path, "r", encoding="utf-8") as f:
                    filing = json.load(f)

                separated = process_all([filing])

                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(separated, f, indent=2, ensure_ascii=False)

                print(f"Saved → {output_path}")

            except Exception as e:
                print(f"FAILED: {ticker} {year} — {e}")

    print("\nDONE")