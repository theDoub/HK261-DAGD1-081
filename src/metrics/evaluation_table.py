"""Shared header mapping and evaluation-table normalization helpers."""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.format.schema import TableSchema


DETACHED_UNIT_RE = re.compile(
    r"(?:\s+(?:percent|percentage|pct|usd|eur|dollars?|euros?|million|millions|"
    r"billion|billions|thousand|thousands|tonnes?|tons?|kg))+$",
    re.IGNORECASE,
)
PAREN_UNIT_RE = re.compile(
    r"^(?:in\s+)?(?:%|percent|percentage|pct|usd|eur|dollars?|euros?|million|millions|"
    r"billion|billions|thousand|thousands|tonnes?|tons?|kg)(?:\s+"
    r"(?:%|percent|percentage|pct|usd|eur|dollars?|euros?|million|millions|"
    r"billion|billions|thousand|thousands|tonnes?|tons?|kg))*$",
    re.IGNORECASE,
)


def normalize_header_text(header: Any) -> str:
    """Conservative normalized header text for matching only."""
    text = str(header).strip().casefold()
    text = re.sub(
        r"\(([^)]*)\)",
        lambda match: " " if PAREN_UNIT_RE.fullmatch(match.group(1).strip()) else match.group(0),
        text,
    )
    text = re.sub(
        r"\[([^\]]*)\]",
        lambda match: " " if PAREN_UNIT_RE.fullmatch(match.group(1).strip()) else match.group(0),
        text,
    )
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_header_match_text(header: Any) -> str:
    text = normalize_header_text(header)
    return DETACHED_UNIT_RE.sub("", text).strip()


def explicit_acronyms(header: Any) -> set[str]:
    text = str(header).strip()
    acronyms: set[str] = set()
    for match in re.findall(r"\(([A-Za-z0-9][A-Za-z0-9._/-]*)\)", text):
        acronym = re.sub(r"[^A-Za-z0-9]", "", match).casefold()
        if 2 <= len(acronym) <= 12:
            acronyms.add(acronym)

    normalized = normalize_header_text(text)
    words = [word for word in normalized.split() if len(word) >= 2]
    if 2 <= len(words) <= 8:
        generated = "".join(word[0] for word in words)
        if len(generated) >= 2:
            acronyms.add(generated)
    return acronyms


def _levenshtein(left: str, right: str) -> float:
    if left == right:
        return 0.0
    if not left or not right:
        return 1.0
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1] / max(len(left), len(right))


def map_headers(
    prediction_headers: Iterable[Any],
    gold_headers: Iterable[Any],
) -> Dict[str, Dict[str, Any]]:
    """Map one prediction header to one gold header without mutating tables."""
    pred_list = list(prediction_headers)
    gold_list = list(gold_headers)
    used_gold: set[int] = set()
    result: Dict[str, Dict[str, Any]] = {}

    def add_mapping(pred_index: int, gold_index: int, tier: str, distance: float) -> None:
        pred = str(pred_list[pred_index])
        gold = str(gold_list[gold_index])
        result[pred] = {
            "gold_header": gold,
            "status": "mapped",
            "tier": tier,
            "distance": round(distance, 6),
            "normalized_prediction": normalize_header_match_text(pred),
            "normalized_gold": normalize_header_match_text(gold),
        }
        used_gold.add(gold_index)

    # Exact normalized matches.
    for pred_index, pred in enumerate(pred_list):
        pred_key = normalize_header_match_text(pred)
        matches = [
            gold_index for gold_index, gold in enumerate(gold_list)
            if gold_index not in used_gold
            and normalize_header_match_text(gold) == pred_key
            and pred_key
        ]
        if len(matches) == 1:
            add_mapping(pred_index, matches[0], "normalized", 0.0)

    # Unique explicit acronym matches.
    for pred_index, pred in enumerate(pred_list):
        if str(pred) in result:
            continue
        pred_acronym = normalize_header_text(pred).replace(" ", "")
        if len(pred_acronym) < 2:
            continue
        matches = [
            gold_index for gold_index, gold in enumerate(gold_list)
            if pred_acronym in explicit_acronyms(gold)
        ]
        if len(matches) == 1 and matches[0] not in used_gold:
            add_mapping(pred_index, matches[0], "acronym", 0.0)

    # Guarded fuzzy matches require a unique clear margin.
    for pred_index, pred in enumerate(pred_list):
        if str(pred) in result:
            continue
        pred_key = normalize_header_match_text(pred)
        if not pred_key:
            continue
        candidates: List[Tuple[int, float]] = []
        for gold_index, gold in enumerate(gold_list):
            gold_key = normalize_header_match_text(gold)
            if not gold_key:
                continue
            distance = _levenshtein(pred_key, gold_key)
            if distance <= 0.35:
                candidates.append((gold_index, distance))
        if not candidates:
            continue
        candidates.sort(key=lambda item: item[1])
        if (
            candidates[0][0] not in used_gold
            and (
                len(candidates) == 1
                or candidates[1][1] - candidates[0][1] >= 0.08
            )
        ):
            add_mapping(pred_index, candidates[0][0], "fuzzy", candidates[0][1])

    for pred in pred_list:
        key = str(pred)
        if key not in result:
            result[key] = {
                "gold_header": None,
                "status": "unmatched",
                "tier": None,
                "distance": None,
                "normalized_prediction": normalize_header_match_text(pred),
                "normalized_gold": None,
            }
    return result


def _dimensions_compatible(pred: TableSchema, gold: TableSchema) -> bool:
    pred_size = (len(pred.rows), max(0, len(pred.columns) - 1))
    gold_size = (len(gold.rows), max(0, len(gold.columns) - 1))
    if 0 in pred_size or 0 in gold_size:
        return False
    cross_rows = len(pred.rows) == gold_size[1]
    cross_columns = len(pred.columns) - 1 == gold_size[0]
    return cross_rows or cross_columns or (
        min(pred_size[0], gold_size[1]) / max(pred_size[0], gold_size[1]) >= 0.5
        and min(pred_size[1], gold_size[0]) / max(pred_size[1], gold_size[0]) >= 0.5
    )


def _unique_axis_match(
    label: Any,
    candidates: List[Any],
) -> Optional[Tuple[int, str]]:
    label_key = normalize_header_match_text(label)
    exact = [
        index for index, candidate in enumerate(candidates)
        if normalize_header_match_text(candidate) == label_key
    ]
    if len(exact) == 1:
        return exact[0], "normalized"

    # Explicit acronym support for e.g. GPI -> "Global Peace Index (GPI)".
    label_acronym = normalize_header_text(label).replace(" ", "")
    if len(label_acronym) >= 2:
        acronym_matches = [
            index for index, candidate in enumerate(candidates)
            if (
                label_acronym in explicit_acronyms(candidate)
                or normalize_header_text(candidate).replace(" ", "")
                in explicit_acronyms(label)
            )
        ]
        if len(acronym_matches) == 1:
            return acronym_matches[0], "acronym"

    distances = [
        (index, _levenshtein(label_key, normalize_header_match_text(candidate)))
        for index, candidate in enumerate(candidates)
        if normalize_header_match_text(candidate)
    ]
    distances = [(index, distance) for index, distance in distances if distance <= 0.35]
    distances.sort(key=lambda item: item[1])
    if distances and (len(distances) == 1 or distances[1][1] - distances[0][1] >= 0.08):
        return distances[0][0], "fuzzy"
    return None


def transpose_candidate(pred: TableSchema, gold: TableSchema) -> Tuple[bool, Optional[TableSchema], Dict[str, Any]]:
    if not pred.rows or not pred.columns or not gold.rows or len(gold.columns) < 2:
        return False, None, {
            "shape_compatible": False,
            "matched_cross_axis": 0,
            "header_mapping": {},
        }

    if not _dimensions_compatible(pred, gold):
        return False, None, {
            "shape_compatible": False,
            "matched_cross_axis": 0,
            "header_mapping": {},
        }

    pred_headers = pred.columns[1:]
    gold_row_keys = [row[0] for row in gold.rows if row]
    pred_row_keys = [row[0] for row in pred.rows if row]
    gold_headers = gold.columns[1:]

    column_matches: Dict[int, Tuple[int, str]] = {}
    used_pred_columns: set[int] = set()
    for gold_index, gold_key in enumerate(gold_row_keys):
        match = _unique_axis_match(gold_key, pred_headers)
        if match is not None:
            pred_column_index = match[0] + 1
            if pred_column_index not in used_pred_columns:
                column_matches[gold_index] = (pred_column_index, match[1])
                used_pred_columns.add(pred_column_index)

    row_matches: Dict[int, Tuple[int, str]] = {}
    used_pred_rows: set[int] = set()
    for gold_header_index, gold_header in enumerate(gold_headers):
        candidate_indices = [
            index for index, row in enumerate(pred.rows)
            if row and index not in used_pred_rows
        ]
        candidate_labels = [pred.rows[index][0] for index in candidate_indices]
        match = _unique_axis_match(gold_header, candidate_labels)
        if match is not None:
            pred_row_index = candidate_indices[match[0]]
            row_matches[gold_header_index] = (pred_row_index, match[1])
            used_pred_rows.add(pred_row_index)

    matched_cross_axis = len(column_matches) + len(row_matches)
    if matched_cross_axis == 0:
        return False, None, {
            "shape_compatible": True,
            "matched_cross_axis": 0,
            "header_mapping": {},
        }

    normalized_headers = [
        pred.rows[row_matches[index][0]][0]
        if index in row_matches and row_matches[index][1] == "fuzzy"
        else header
        for index, header in enumerate(gold_headers)
    ]
    extra_pred_rows = [
        index for index, row in enumerate(pred.rows)
        if row and index not in used_pred_rows
    ]
    normalized_headers.extend(
        str(pred.rows[index][0]) for index in extra_pred_rows
    )

    normalized_rows: List[List[Any]] = []
    for gold_row_index, gold_key in enumerate(gold_row_keys):
        column_match = column_matches.get(gold_row_index)
        pred_column_index = column_match[0] if column_match is not None else None
        row_key = (
            pred.columns[pred_column_index]
            if column_match is not None and column_match[1] == "fuzzy"
            else gold_key
        )
        row_values: List[Any] = [copy.deepcopy(row_key)]
        for gold_header_index in range(len(gold_headers)):
            row_match = row_matches.get(gold_header_index)
            pred_row_index = row_match[0] if row_match is not None else None
            value = None
            if pred_row_index is not None and pred_column_index is not None:
                pred_row = pred.rows[pred_row_index]
                if pred_column_index < len(pred_row):
                    value = copy.deepcopy(pred_row[pred_column_index])
            row_values.append(value)
        for pred_row_index in extra_pred_rows:
            pred_row = pred.rows[pred_row_index]
            row_values.append(
                copy.deepcopy(pred_row[pred_column_index])
                if pred_column_index is not None and pred_column_index < len(pred_row)
                else None
            )
        normalized_rows.append(row_values)

    for pred_column_index, pred_header in enumerate(pred.columns[1:], start=1):
        if pred_column_index in used_pred_columns:
            continue
        row_values: List[Any] = [copy.deepcopy(pred_header)]
        for gold_header_index in range(len(gold_headers)):
            row_match = row_matches.get(gold_header_index)
            pred_row_index = row_match[0] if row_match is not None else None
            value = None
            if pred_row_index is not None:
                pred_row = pred.rows[pred_row_index]
                if pred_column_index < len(pred_row):
                    value = copy.deepcopy(pred_row[pred_column_index])
            row_values.append(value)
        for pred_row_index in extra_pred_rows:
            pred_row = pred.rows[pred_row_index]
            row_values.append(
                copy.deepcopy(pred_row[pred_column_index])
                if pred_column_index < len(pred_row)
                else None
            )
        normalized_rows.append(row_values)

    evaluation = TableSchema(
        title=copy.deepcopy(pred.title),
        columns=[copy.deepcopy(gold.columns[0]), *copy.deepcopy(normalized_headers)],
        rows=normalized_rows,
        metadata=copy.deepcopy(pred.metadata),
    )
    column_mapping = map_headers(pred_headers, gold_row_keys)
    row_mapping = map_headers(pred_row_keys, gold_headers)
    header_mapping = dict(column_mapping)
    header_mapping.update(row_mapping)
    evidence = {
        "shape_compatible": True,
        "matched_cross_axis": matched_cross_axis,
        "column_matches": len(column_matches),
        "row_matches": len(row_matches),
        "extra_prediction_columns": len([index for index in range(1, len(pred.columns)) if index not in used_pred_columns]),
        "extra_prediction_rows": len(extra_pred_rows),
        "header_mapping": header_mapping,
    }
    return True, evaluation, evidence


def build_evaluation_result(
    pred: TableSchema,
    gold: TableSchema,
) -> Dict[str, Any]:
    original_prediction = copy.deepcopy(pred)
    original_gold = copy.deepcopy(gold)
    candidate, candidate_table, candidate_evidence = transpose_candidate(pred, gold)

    direct_mapping = map_headers(pred.columns, gold.columns)
    header_mapping = candidate_evidence["header_mapping"] if candidate else direct_mapping
    unmatched = [
        header for header, mapping in header_mapping.items()
        if mapping["status"] != "mapped"
    ]
    evaluation_prediction = copy.deepcopy(candidate_table) if candidate_table is not None else copy.deepcopy(pred)
    evaluation_header_mapping = map_headers(evaluation_prediction.columns, gold.columns)
    missing = [
        str(header) for header in gold.columns
        if not any(
            mapping["gold_header"] == str(header)
            and mapping["status"] == "mapped"
            for mapping in evaluation_header_mapping.values()
        )
    ]

    gold_triplets = len(gold.triplets)
    eval_triplets = len(evaluation_prediction.triplets)
    gold_key_index: Dict[str, int] = {}
    for row_index, row in enumerate(gold.rows):
        if row:
            gold_key_index[normalize_header_text(row[0])] = row_index
    gold_header_indices = {
        normalize_header_match_text(header): index
        for index, header in enumerate(gold.columns)
    }
    matched_cells = 0
    for row in evaluation_prediction.rows:
        if not row:
            continue
        gold_row_index = gold_key_index.get(normalize_header_text(row[0]))
        if gold_row_index is None:
            continue
        for column_index, header in enumerate(evaluation_prediction.columns):
            gold_column_index = gold_header_indices.get(
                normalize_header_match_text(header)
            )
            if (
                gold_column_index is not None
                and column_index < len(row)
                and row[column_index] is not None
                and gold_column_index < len(gold.rows[gold_row_index])
            ):
                matched_cells += 1
    missing_cells = max(0, gold_triplets - matched_cells)
    extra_cells = max(0, eval_triplets - matched_cells)

    return {
        "original_prediction": original_prediction,
        "original_gold": original_gold,
        "evaluation_prediction": evaluation_prediction,
        "header_mapping": header_mapping,
        "unmatched_prediction_headers": unmatched,
        "missing_gold_headers": missing,
        "transpose_candidate": candidate,
        "transpose_confirmed": False,
        "matched_cells": matched_cells,
        "missing_cells": missing_cells,
        "extra_cells": extra_cells,
        "candidate_evidence": candidate_evidence,
    }
