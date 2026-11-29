"""Shared header mapping and evaluation-table normalization helpers."""

from __future__ import annotations

import copy
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.format.schema import TableSchema


ROW_KEY_ALIASES = {
    "entity",
    "country",
    "category",
    "region",
    "location",
    "area",
    "nation",
    "state",
    "territory",
}
MIN_CONTAINED_IDENTITY_TOKENS = 2
MIN_CONTAINED_IDENTITY_CHARACTERS = 8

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


def _contains_complete_identity(shorter: str, longer: str) -> bool:
    shorter_key = normalize_header_match_text(shorter)
    longer_key = normalize_header_match_text(longer)
    if not shorter_key or len(shorter_key) >= len(longer_key):
        return False

    identity_tokens = shorter_key.split()
    if (
        len(identity_tokens) < MIN_CONTAINED_IDENTITY_TOKENS
        and len(shorter_key) < MIN_CONTAINED_IDENTITY_CHARACTERS
    ):
        return False

    return f" {shorter_key} " in f" {longer_key} "


def _contained_identity_candidates(
    label: Any,
    candidates: List[Any],
) -> List[int]:
    matches = []
    for index, candidate in enumerate(candidates):
        if (
            _contains_complete_identity(label, candidate)
            or _contains_complete_identity(candidate, label)
        ):
            matches.append(index)
    return matches


def _contained_identity_owners(
    labels: List[Any],
    candidates: List[Any],
) -> Dict[int, List[int]]:
    owners: Dict[int, List[int]] = {}
    for label_index, label in enumerate(labels):
        for candidate_index in _contained_identity_candidates(label, candidates):
            owners.setdefault(candidate_index, []).append(label_index)
    return owners


def _axis_mapping(
    prediction_labels: List[Any],
    gold_labels: List[Any],
    matches: Dict[int, Tuple[int, str]],
    role: str,
) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    for prediction_index, prediction_label in enumerate(prediction_labels):
        match = matches.get(prediction_index)
        gold_label = gold_labels[match[0]] if match is not None else None
        normalized_prediction = normalize_header_match_text(prediction_label)
        normalized_gold = (
            normalize_header_match_text(gold_label)
            if gold_label is not None
            else None
        )
        tier = match[1] if match is not None else None
        mapping[str(prediction_label)] = {
            "gold_header": str(gold_label) if gold_label is not None else None,
            "status": "mapped" if match is not None else "unmatched",
            "tier": tier,
            "distance": (
                round(_levenshtein(normalized_prediction, normalized_gold), 6)
                if tier == "fuzzy" and normalized_gold is not None
                else (0.0 if match is not None else None)
            ),
            "normalized_prediction": normalized_prediction,
            "normalized_gold": normalized_gold,
            "role": role,
        }
    return mapping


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


def row_key_header_mapping(
    prediction: TableSchema,
    gold: TableSchema,
) -> Dict[str, Any]:
    """Map first-column headers only when both tables identify a row-key role."""
    if not prediction.columns or not gold.columns:
        return {
            "gold_header": None,
            "status": "unmatched",
            "tier": None,
            "role": "row_key",
        }

    predicted_header = prediction.columns[0]
    gold_header = gold.columns[0]
    pred_key = normalize_header_match_text(predicted_header)
    gold_key = normalize_header_match_text(gold_header)
    if pred_key == gold_key and pred_key:
        status, tier = "mapped", "normalized"
    elif pred_key in ROW_KEY_ALIASES and gold_key in ROW_KEY_ALIASES:
        status, tier = "key_alias", "key_alias"
    else:
        status, tier = "unmatched", None

    return {
        "gold_header": str(gold_header) if status != "unmatched" else None,
        "status": status,
        "tier": tier,
        "role": "row_key",
        "normalized_prediction": pred_key,
        "normalized_gold": gold_key if status != "unmatched" else None,
    }


def normalize_row_key_alias(prediction: TableSchema, gold: TableSchema) -> TableSchema:
    """Return a copied prediction with a verified row-key alias aligned to Gold."""
    mapping = row_key_header_mapping(prediction, gold)
    if mapping["status"] != "key_alias":
        return prediction

    columns = list(prediction.columns)
    columns[0] = gold.columns[0]
    return TableSchema(
        title=copy.deepcopy(prediction.title),
        columns=columns,
        rows=copy.deepcopy(prediction.rows),
        metadata=copy.deepcopy(prediction.metadata),
    )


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

    contained_matches = _contained_identity_candidates(label, candidates)
    if len(contained_matches) == 1:
        return contained_matches[0], "contained_identity"
    if len(contained_matches) > 1:
        return None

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
    identity_conflicts: List[Dict[str, Any]] = []
    row_key_identity_owners = _contained_identity_owners(
        gold_row_keys,
        pred_headers,
    )
    for gold_index, gold_key in enumerate(gold_row_keys):
        match = _unique_axis_match(gold_key, pred_headers)
        if match is not None:
            pred_column_index = match[0] + 1
            owners = row_key_identity_owners.get(match[0], [])
            if match[1] == "contained_identity" and len(owners) > 1:
                identity_conflicts.append({
                    "axis": "row_key",
                    "gold_label": str(gold_key),
                    "gold_candidates": [
                        str(gold_row_keys[index]) for index in owners
                    ],
                    "prediction_label": str(pred_headers[match[0]]),
                })
            elif pred_column_index not in used_pred_columns:
                column_matches[gold_index] = (pred_column_index, match[1])
                used_pred_columns.add(pred_column_index)
        elif len(_contained_identity_candidates(gold_key, pred_headers)) > 1:
            identity_conflicts.append({
                "axis": "row_key",
                "gold_label": str(gold_key),
                "prediction_labels": [
                    str(pred_headers[index])
                    for index in _contained_identity_candidates(gold_key, pred_headers)
                ],
            })

    row_matches: Dict[int, Tuple[int, str]] = {}
    used_pred_rows: set[int] = set()
    all_pred_row_indices = [
        index for index, row in enumerate(pred.rows) if row
    ]
    all_pred_row_labels = [pred.rows[index][0] for index in all_pred_row_indices]
    measure_identity_owners = _contained_identity_owners(
        gold_headers,
        all_pred_row_labels,
    )
    pred_row_axis_indices = {
        row_index: axis_index
        for axis_index, row_index in enumerate(all_pred_row_indices)
    }
    for gold_header_index, gold_header in enumerate(gold_headers):
        candidate_indices = [
            index for index, row in enumerate(pred.rows)
            if row and index not in used_pred_rows
        ]
        candidate_labels = [pred.rows[index][0] for index in candidate_indices]
        match = _unique_axis_match(gold_header, candidate_labels)
        if match is not None:
            pred_row_index = candidate_indices[match[0]]
            owners = measure_identity_owners.get(
                pred_row_axis_indices[pred_row_index],
                [],
            )
            if match[1] == "contained_identity" and len(owners) > 1:
                identity_conflicts.append({
                    "axis": "measure",
                    "gold_label": str(gold_header),
                    "gold_candidates": [
                        str(gold_headers[index]) for index in owners
                    ],
                    "prediction_label": str(pred.rows[pred_row_index][0]),
                })
            else:
                row_matches[gold_header_index] = (pred_row_index, match[1])
                used_pred_rows.add(pred_row_index)
        elif len(_contained_identity_candidates(gold_header, candidate_labels)) > 1:
            identity_conflicts.append({
                "axis": "measure",
                "gold_label": str(gold_header),
                "prediction_labels": [
                    str(candidate_labels[index])
                    for index in _contained_identity_candidates(
                        gold_header,
                        candidate_labels,
                    )
                ],
            })

    matched_cross_axis = len(column_matches) + len(row_matches)
    if matched_cross_axis == 0:
        return False, None, {
            "shape_compatible": True,
            "matched_cross_axis": 0,
            "header_mapping": {},
            "identity_conflicts": identity_conflicts,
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
    row_key_axis_matches = {
        pred_column_index - 1: (gold_index, tier)
        for gold_index, (pred_column_index, tier) in column_matches.items()
    }
    measure_axis_matches = {
        pred_row_axis_indices[pred_row_index]: (gold_index, tier)
        for gold_index, (pred_row_index, tier) in row_matches.items()
    }
    row_key_mapping = _axis_mapping(
        pred_headers,
        gold_row_keys,
        row_key_axis_matches,
        "row_key",
    )
    measure_header_mapping = _axis_mapping(
        pred_row_keys,
        gold_headers,
        measure_axis_matches,
        "measure",
    )
    header_mapping = dict(row_key_mapping)
    header_mapping.update(measure_header_mapping)
    evidence = {
        "shape_compatible": True,
        "matched_cross_axis": matched_cross_axis,
        "column_matches": len(column_matches),
        "row_matches": len(row_matches),
        "extra_prediction_columns": len([index for index in range(1, len(pred.columns)) if index not in used_pred_columns]),
        "extra_prediction_rows": len(extra_pred_rows),
        "header_mapping": header_mapping,
        "row_key_mapping": row_key_mapping,
        "measure_header_mapping": measure_header_mapping,
        "prediction_measure_columns": len(pred.rows),
        "identity_conflicts": identity_conflicts,
    }
    return True, evaluation, evidence


def build_evaluation_result(
    pred: TableSchema,
    gold: TableSchema,
    *,
    allow_transpose: bool = True,
) -> Dict[str, Any]:
    original_prediction = copy.deepcopy(pred)
    original_gold = copy.deepcopy(gold)
    if allow_transpose:
        candidate, candidate_table, candidate_evidence = transpose_candidate(
            pred,
            gold,
        )
    else:
        candidate, candidate_table = False, None
        candidate_evidence = {
            "shape_compatible": False,
            "matched_cross_axis": 0,
            "header_mapping": {},
        }

    if candidate and candidate_table is not None:
        evaluation_prediction = copy.deepcopy(candidate_table)
        header_mapping = candidate_evidence.get("header_mapping", {})
        measure_mapping = candidate_evidence.get("measure_header_mapping", {})
        key_mapping: Dict[str, Any] = {}
        prediction_measure_columns = candidate_evidence.get(
            "prediction_measure_columns",
            len(pred.rows),
        )
    else:
        evaluation_prediction = copy.deepcopy(normalize_row_key_alias(pred, gold))
        key_mapping = row_key_header_mapping(pred, gold)
        measure_mapping = map_headers(
            evaluation_prediction.columns[1:],
            gold.columns[1:],
        )
        for mapping in measure_mapping.values():
            mapping["role"] = "measure"
        header_mapping = dict(measure_mapping)
        if pred.columns:
            header_mapping[str(pred.columns[0])] = key_mapping
        prediction_measure_columns = max(0, len(evaluation_prediction.columns) - 1)

    gold_measure_headers = [str(header) for header in gold.columns[1:]]
    mapped_gold_headers = {
        mapping.get("gold_header")
        for mapping in measure_mapping.values()
        if mapping.get("status") == "mapped"
    }
    missing_measure_headers = [
        header for header in gold_measure_headers
        if header not in mapped_gold_headers
    ]
    unmatched_measure_headers = [
        header for header, mapping in measure_mapping.items()
        if mapping.get("status") != "mapped"
    ]
    key_alias_mapped = key_mapping.get("status") == "key_alias"
    key_header_unmatched = (
        not candidate
        and bool(pred.columns)
        and key_mapping.get("status") == "unmatched"
    )
    unmatched = [
        header for header, mapping in header_mapping.items()
        if mapping.get("status") == "unmatched"
    ]
    missing_gold_headers = list(missing_measure_headers)
    if key_header_unmatched and gold.columns:
        missing_gold_headers.insert(0, str(gold.columns[0]))

    if candidate:
        missing_rows = max(
            0,
            len(gold.rows) - candidate_evidence.get("column_matches", 0),
        )
        extra_rows = candidate_evidence.get("extra_prediction_columns", 0)
        mapped_prediction_keys = {
            normalize_header_text(mapping["gold_header"])
            for mapping in candidate_evidence.get("row_key_mapping", {}).values()
            if mapping.get("status") == "mapped"
        }
    else:
        prediction_keys = Counter(
            normalize_header_text(row[0])
            for row in evaluation_prediction.rows
            if row
        )
        gold_keys = Counter(
            normalize_header_text(row[0])
            for row in gold.rows
            if row
        )
        missing_rows = sum((gold_keys - prediction_keys).values())
        extra_rows = sum((prediction_keys - gold_keys).values())
        mapped_prediction_keys = set(prediction_keys) & set(gold_keys)

    prediction_measure_headers = evaluation_prediction.columns[1:]
    evaluation_measure_mapping = map_headers(
        prediction_measure_headers,
        gold.columns[1:],
    )
    gold_header_indices = {
        normalize_header_match_text(header): index
        for index, header in enumerate(gold.columns)
    }
    gold_row_indices: Dict[str, List[int]] = {}
    for row_index, row in enumerate(gold.rows):
        if row:
            key = normalize_header_text(row[0])
            gold_row_indices.setdefault(key, []).append(row_index)

    matched_cells = 0
    key_header_mapped = (
        candidate
        or key_mapping.get("status") in {"mapped", "key_alias"}
    )
    for pred_row in evaluation_prediction.rows:
        if not pred_row:
            continue
        key = normalize_header_text(pred_row[0])
        matching_gold_rows = gold_row_indices.get(key, [])
        if not matching_gold_rows or key not in mapped_prediction_keys:
            continue
        gold_row_index = matching_gold_rows.pop(0)
        if key_header_mapped:
            matched_cells += 1
        for column_index, header in enumerate(prediction_measure_headers, start=1):
            mapping = evaluation_measure_mapping.get(str(header), {})
            gold_header = mapping.get("gold_header")
            gold_column_index = gold_header_indices.get(
                normalize_header_match_text(gold_header)
            ) if gold_header is not None and mapping.get("status") == "mapped" else None
            if (
                gold_column_index is not None
                and column_index < len(pred_row)
                and pred_row[column_index] is not None
                and gold_column_index < len(gold.rows[gold_row_index])
            ):
                matched_cells += 1

    gold_triplets = len(gold.triplets)
    eval_triplets = len(evaluation_prediction.triplets)
    missing_cells = max(0, gold_triplets - matched_cells)
    extra_cells = max(0, eval_triplets - matched_cells)
    unit_normalization = original_prediction.metadata.get(
        "unit_normalization",
        [],
    )
    if not isinstance(unit_normalization, list):
        unit_normalization = []

    return {
        "original_prediction": original_prediction,
        "original_gold": original_gold,
        "evaluation_prediction": evaluation_prediction,
        "header_mapping": header_mapping,
        "unmatched_prediction_headers": unmatched,
        "missing_gold_headers": missing_gold_headers,
        "transpose_candidate": candidate,
        "transpose_confirmed": False,
        "matched_cells": matched_cells,
        "missing_cells": missing_cells,
        "extra_cells": extra_cells,
        "missing_rows": missing_rows,
        "extra_rows": extra_rows,
        "missing_columns": len(missing_measure_headers),
        "extra_columns": len(unmatched_measure_headers),
        "prediction_measure_columns": prediction_measure_columns,
        "gold_measure_columns": len(gold_measure_headers),
        "key_alias_mapped": key_alias_mapped,
        "key_header_unmatched": key_header_unmatched,
        "header_mapped": sum(
            mapping.get("status") == "mapped"
            for mapping in measure_mapping.values()
        ),
        "header_unmatched": len(unmatched_measure_headers),
        "unit_normalized": len(unit_normalization),
        "unit_normalization": copy.deepcopy(unit_normalization),
        "identity_conflicts": copy.deepcopy(
            candidate_evidence.get("identity_conflicts", [])
        ),
        "candidate_evidence": candidate_evidence,
    }
