"""Module B1: Table Parsers and Normalization Utilities.

Implements normalization for headers and values, codeblock/conversational stripping,
and parsers for Markdown, CSV, and Linearized DePlot formats into TableSchema.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any, Dict, List, Optional, Tuple

from src.format.schema import TableSchema, TableTriplet

_NUMERIC_RE = re.compile(
    r"^(?P<bound><=|>=|<|>|≤|≥)?\s*"
    r"(?P<sign>[+-]?)\s*(?P<currency>[$€£¥₫₹]?)\s*"
    r"(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    r"(?:[eE](?P<exponent>[+-]?\d+))?\s*"
    r"(?P<unit>%|[A-Za-z]+|[$€£¥₫₹])?$"
)
_NUMERIC_SUFFIXES = {
    "%",
    "percent",
    "percentage",
    "pct",
    "g",
    "kg",
    "m",
    "b",
    "k",
    "mw",
    "$",
    "€",
    "£",
    "¥",
    "₫",
    "₹",
}


def normalize_header(header: str) -> str:
    """Normalizes table header by lowercasing and collapsing multiple whitespace characters.

    Args:
        header: Raw header string.

    Returns:
        str: Normalized header string.
    """
    if not isinstance(header, str):
        header = str(header)
    # Collapse multiple whitespaces and lowercase
    cleaned = re.sub(r"\s+", " ", header).strip().lower()
    return cleaned


def normalize_numeric_value(
    raw_value: Any,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Parse a numeric chart value and report stripped unit/bound metadata."""
    if raw_value is None or isinstance(raw_value, (int, float)):
        return raw_value, None

    text = str(raw_value).strip()
    if not text or text.casefold() in {"none", "null", "nan", "n/a", "-"}:
        return None, None

    match = _NUMERIC_RE.fullmatch(text)
    if match is None:
        return None, None

    unit = match.group("unit")
    if unit and unit.casefold() not in _NUMERIC_SUFFIXES:
        return None, None

    number_text = match.group("number").replace(",", "")
    exponent = match.group("exponent")
    if exponent:
        number_text += "e" + exponent
    numeric_text = match.group("sign") + number_text
    numeric_value: Any
    if "." in number_text or exponent:
        numeric_value = float(numeric_text)
    else:
        numeric_value = int(numeric_text)

    bound = match.group("bound")
    currency = match.group("currency")
    metadata = None
    if unit or currency or bound:
        bound_names = {
            "<": "less_than",
            "<=": "less_than_or_equal",
            ">": "greater_than",
            ">=": "greater_than_or_equal",
            "≤": "less_than_or_equal",
            "≥": "greater_than_or_equal",
        }
        metadata = {
            "raw_value": text,
            "unit": unit or currency or None,
            "bound": bound_names.get(bound),
        }
    return numeric_value, metadata


def normalize_value(val: Any) -> Any:
    """Normalizes numeric chart values and preserves unrecognized text values.

    Args:
        val: Raw cell value.

    Returns:
        Union[int, float, str, None]: Normalized cell value.
    """
    numeric_value, _ = normalize_numeric_value(val)
    if numeric_value is not None:
        return numeric_value
    if val is None:
        return None

    text = str(val).strip()
    if not text or text.casefold() in {"none", "null", "nan", "n/a", "-"}:
        return None
    return text


def _normalize_parsed_cell(
    raw_value: Any,
    row_index: int,
    column: str,
    unit_records: List[Dict[str, Any]],
) -> Any:
    numeric_value, unit_metadata = normalize_numeric_value(raw_value)
    if numeric_value is not None:
        if unit_metadata is not None:
            unit_records.append({
                **unit_metadata,
                "row": row_index,
                "column": column,
                "numeric_value": numeric_value,
            })
        return numeric_value
    return normalize_value(raw_value)


def strip_markdown_codeblocks(text: str) -> str:
    """Strips conversational prefixes and extracts content from markdown codeblocks.

    Handles:
        - Conversational prefixes ("Here is the table:", "Sure!...")
        - ```markdown ... ``` or ```csv ... ``` code fences.

    Args:
        text: Raw model output string.

    Returns:
        str: Extracted table content string.
    """
    cleaned = text.strip()

    # Extract block inside ```...``` if present
    code_match = re.search(r"```(?:markdown|csv|table)?\s*\n(.*?)\n\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if code_match:
        return code_match.group(1).strip()

    # If starts with ``` and ends with ```
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    # Remove conversational preamble if first table line starts with '#', '|', or contains 'TITLE |'
    lines = cleaned.split("\n")
    table_start_idx = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#") or stripped.startswith("|") or stripped.startswith("TITLE |") or "," in stripped:
            table_start_idx = idx
            break

    return "\n".join(lines[table_start_idx:]).strip()


def parse_markdown_table(text: str) -> TableSchema:
    """Parses a Markdown table string into a TableSchema.

    Args:
        text: Raw Markdown table string.

    Returns:
        TableSchema: Parsed table structure with normalized headers and values.
    """
    cleaned = strip_markdown_codeblocks(text)
    lines = [line.strip() for line in cleaned.split("\n") if line.strip()]

    title = ""
    header_line: Optional[str] = None
    data_lines: List[str] = []

    for line in lines:
        if line.startswith("#"):
            title = line.lstrip("#").strip()
            continue
        if "|" in line:
            # Check if this is a separator line (e.g. |---|---|)
            if re.match(r"^\|?[\s\-:|]+\|?$", line):
                continue
            if header_line is None:
                header_line = line
            else:
                data_lines.append(line)

    if header_line is None:
        return TableSchema(title=title, columns=[], rows=[], triplets=[])

    raw_headers = [c.strip() for c in header_line.strip("|").split("|")]
    columns = [normalize_header(h) for h in raw_headers]

    rows: List[List[Any]] = []
    triplets: List[TableTriplet] = []
    unit_records: List[Dict[str, Any]] = []

    for r_idx, line in enumerate(data_lines):
        raw_cells = [c.strip() for c in line.strip("|").split("|")]
        row_vals: List[Any] = []
        for c_idx, col_name in enumerate(columns):
            raw_cell = raw_cells[c_idx] if c_idx < len(raw_cells) else ""
            val = _normalize_parsed_cell(
                raw_cell,
                r_idx,
                col_name,
                unit_records,
            )
            row_vals.append(val)
            triplets.append(TableTriplet(row=r_idx, col=col_name, value=val))
        rows.append(row_vals)

    return TableSchema(
        title=title,
        columns=columns,
        rows=rows,
        triplets=triplets,
        metadata={"unit_normalization": unit_records} if unit_records else {},
    )


def parse_csv_table(text: str) -> TableSchema:
    """Parses a CSV table string into a TableSchema.

    Args:
        text: Raw CSV string.

    Returns:
        TableSchema: Parsed table structure.
    """
    cleaned = strip_markdown_codeblocks(text)
    f = io.StringIO(cleaned)
    reader = csv.reader(f)

    rows_raw = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows_raw:
        return TableSchema(columns=[], rows=[], triplets=[])

    columns = [normalize_header(c) for c in rows_raw[0]]
    rows: List[List[Any]] = []
    triplets: List[TableTriplet] = []
    unit_records: List[Dict[str, Any]] = []

    for r_idx, raw_cells in enumerate(rows_raw[1:]):
        row_vals: List[Any] = []
        for c_idx, col_name in enumerate(columns):
            raw_val = raw_cells[c_idx] if c_idx < len(raw_cells) else ""
            val = _normalize_parsed_cell(
                raw_val,
                r_idx,
                col_name,
                unit_records,
            )
            row_vals.append(val)
            triplets.append(TableTriplet(row=r_idx, col=col_name, value=val))
        rows.append(row_vals)

    return TableSchema(
        columns=columns,
        rows=rows,
        triplets=triplets,
        metadata={"unit_normalization": unit_records} if unit_records else {},
    )


def _parse_explicit_linearized(lines: List[str]) -> TableSchema:
    """Parses explicit Linearized DePlot output without repairing table rows."""
    end_count = sum(line.upper() == "<END>" for line in lines)
    has_end = bool(lines and lines[-1].upper() == "<END>")
    if end_count > 1 or (end_count == 1 and not has_end):
        raise ValueError("Malformed linearized table: expected one final <END>")

    title = ""
    columns: List[str] = []
    rows: List[List[Any]] = []
    triplets: List[TableTriplet] = []
    unit_records: List[Dict[str, Any]] = []
    seen_start = False

    content_lines = lines[:-1] if has_end else lines
    for line in content_lines:
        if re.search(r"<SNEW_ROW>", line, re.IGNORECASE):
            raise ValueError(
                "Malformed linearized table: unknown row token <SNEW_ROW>"
            )

        if re.match(r"^TITLE\s*\|", line, re.IGNORECASE):
            title = line.split("|", 1)[1].strip()
            continue

        if line.upper().startswith("<START>"):
            if seen_start:
                raise ValueError("Malformed linearized table: duplicate <START>")
            seen_start = True
            payload = line[len("<START>"):].strip()
            if re.match(r"^TITLE\s*\|", payload, re.IGNORECASE):
                title = payload.split("|", 1)[1].strip()
            elif payload:
                if columns:
                    raise ValueError("Malformed linearized table: duplicate header row")
                header_parts = [part.strip() for part in payload.split("|")]
                if any(not part for part in header_parts):
                    raise ValueError(
                        "Malformed linearized table: header contains an empty column"
                    )
                columns = [normalize_header(part) for part in header_parts]
            continue

        if line.upper().startswith("<NEW_ROW>"):
            payload = line[len("<NEW_ROW>"):].strip()
            if not payload:
                raise ValueError("Malformed linearized table: <NEW_ROW> has no values")
            parts = [part.strip() for part in payload.split("|")]

            if not columns:
                if not seen_start:
                    raise ValueError(
                        "Malformed linearized table: header must follow <START>"
                    )
                if any(not part for part in parts):
                    raise ValueError(
                        "Malformed linearized table: header contains an empty column"
                    )
                columns = [normalize_header(part) for part in parts]
                continue

            if len(parts) != len(columns):
                raise ValueError(
                    "Malformed linearized table: row has "
                    f"{len(parts)} values but header has {len(columns)} columns"
                )

            row_idx = len(rows)
            values = [
                _normalize_parsed_cell(value, row_idx, column, unit_records)
                for column, value in zip(columns, parts)
            ]
            rows.append(values)
            for col_name, value in zip(columns, values):
                triplets.append(
                    TableTriplet(row=row_idx, col=col_name, value=value)
                )
            continue

        if re.match(r"<[^>]+>", line):
            raise ValueError(
                f"Malformed linearized table: unknown token in line {line!r}"
            )
        raise ValueError(
            f"Malformed linearized table: expected a tokenized line, got {line!r}"
        )

    if not seen_start:
        raise ValueError("Malformed linearized table: missing <START>")
    if not columns:
        raise ValueError("Malformed linearized table: missing header row")
    if not has_end and not rows:
        raise ValueError(
            "Malformed linearized table: missing <END> after an empty table"
        )

    return TableSchema(
        title=title,
        columns=columns,
        rows=rows,
        triplets=triplets,
        metadata={"unit_normalization": unit_records} if unit_records else {},
    )


def parse_deplot_linearized(text: str) -> TableSchema:
    """
    Parse raw DePlot output or custom Linearized DePlot text.

    Supported examples:

        TITLE | Revenue vs Expenses
        Product | Revenue | Expenses
        Speakers | 112472.5 | 89181.4

    Also supports:

        TITLE | Revenue vs Expenses
        <START> Product | Revenue | Expenses
        <NEW_ROW> Speakers | 112472.5 | 89181.4
        <END>
    """

    if not isinstance(text, str):
        raise TypeError("DePlot input must be a string")

    normalized_text = text.replace("<0x0A>", "\n")

    # Remove optional code fences without interpreting commas
    # or pipes as evidence of a table.
    normalized_text = re.sub(
        r"^\s*```(?:\w+)?\s*\n?",
        "",
        normalized_text,
    )
    normalized_text = re.sub(
        r"\n?\s*```\s*$",
        "",
        normalized_text,
    )

    lines = [
        line.strip()
        for line in normalized_text.splitlines()
        if line.strip()
    ]

    normalized_lines = [
        re.sub(r"^NEW_ROW(?=\s|$)", "<NEW_ROW>", line, flags=re.IGNORECASE)
        for line in lines
    ]
    if re.search(
        r"<(?:START|NEW_ROW|END|SNEW_ROW)>|^\s*NEW_ROW\b",
        normalized_text,
        re.IGNORECASE | re.MULTILINE,
    ):
        return _parse_explicit_linearized(normalized_lines)

    title = ""
    columns: List[str] = []
    rows: List[List[Any]] = []
    triplets: List[TableTriplet] = []
    unit_records: List[Dict[str, Any]] = []

    for line in lines:
        if line == "<END>":
            break

        if re.match(r"^TITLE\s*\|", line, re.IGNORECASE):
            title = line.split("|", 1)[1].strip()
            continue

        if line.upper().startswith("<START>"):
            line = line[len("<START>"):].strip()
            if re.match(r"^TITLE\s*\|", line, re.IGNORECASE):
                title = line.split("|", 1)[1].strip()
                continue

        is_data_row = line.upper().startswith("<NEW_ROW>")

        if is_data_row:
            line = line[len("<NEW_ROW>"):].strip()

        if not line:
            continue

        parts = [part.strip() for part in line.split("|")]

        if not columns:
            columns = [normalize_header(part) for part in parts]
            continue

        # Explicit row tokens identify data rows.
        # Without them, support the original DePlot format.
        raw_values = parts

        if len(raw_values) != len(columns):
            if len(raw_values) < len(columns):
                raw_values = raw_values + [""] * (len(columns) - len(raw_values))
            else:
                raw_values = raw_values[:len(columns)]

        row_idx = len(rows)

        values = [
            _normalize_parsed_cell(value, row_idx, column, unit_records)
            for column, value in zip(columns, raw_values)
        ]

        rows.append(values)

        for col_name, value in zip(columns, values):
            triplets.append(
                TableTriplet(
                    row=row_idx,
                    col=col_name,
                    value=value,
                )
            )

    return TableSchema(
        title=title,
        columns=columns,
        rows=rows,
        triplets=triplets,
        metadata={"unit_normalization": unit_records} if unit_records else {},
    )


def parse_table_text(text: str, fmt: str = "auto") -> TableSchema:
    """Auto-detects format and parses table text into TableSchema.

    Args:
        text: Input raw text from model or file.
        fmt: Format hint ('auto', 'markdown', 'csv', 'deplot').

    Returns:
        TableSchema: Extracted table schema.
    """
    if fmt in {"deplot", "linearized"}:
        return parse_deplot_linearized(text)

    raw_text = text if isinstance(text, str) else str(text)
    if fmt == "auto" and re.search(
        r"<(?:START|NEW_ROW|END|SNEW_ROW)>|<0x0A>|\bNEW_ROW\b",
        raw_text,
        re.IGNORECASE,
    ):
        return parse_deplot_linearized(raw_text)
    if fmt == "auto":
        first_nonempty = next(
            (line.strip() for line in raw_text.splitlines() if line.strip()),
            "",
        )
        if re.match(r"^TITLE\s*\|", first_nonempty, re.IGNORECASE):
            return parse_deplot_linearized(raw_text)

    cleaned = strip_markdown_codeblocks(text)
    if fmt == "markdown" or (fmt == "auto" and "|" in cleaned and "-|-" in cleaned):
        return parse_markdown_table(cleaned)
    elif fmt in {"deplot", "linearized"} or (
        fmt == "auto" and ("<0x0A>" in cleaned or cleaned.startswith("TITLE |"))
    ):
        return parse_deplot_linearized(cleaned)
    elif fmt == "csv" or (fmt == "auto" and "," in cleaned and "\n" in cleaned and "|" not in cleaned):
        return parse_csv_table(cleaned)
    elif "|" in cleaned:
        # Fallback to markdown or pipe parsing
        return parse_markdown_table(cleaned)

    # Fallback to CSV
    return parse_csv_table(cleaned)
