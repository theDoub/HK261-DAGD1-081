"""Shared header mapping and evaluation-table normalization helpers."""

from __future__ import annotations

import copy
import re
from decimal import Decimal, InvalidOperation
from math import ceil
from typing import Any, Dict, Iterable, List, Optional, Tuple

from scipy.optimize import linear_sum_assignment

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
TEMPORAL_SUFFIX_RE = re.compile(
    r"(?:,\s*|\s+)(?P<qualifier>(?:19|20)\d{2}(?:\s*(?:-|–|—|to)\s*(?:19|20)\d{2})?)\s*$",
    re.IGNORECASE,
)
NUMERIC_ROW_KEY_RE = re.compile(
    r"^[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)
PAREN_UNIT_RE = re.compile(
    r"^(?:in\s+)?(?:%|percent|percentage|pct|usd|eur|dollars?|euros?|million|millions|"
    r"billion|billions|thousand|thousands|tonnes?|tons?|kg)(?:\s+"
    r"(?:%|percent|percentage|pct|usd|eur|dollars?|euros?|million|millions|"
    r"billion|billions|thousand|thousands|tonnes?|tons?|kg))*$",
    re.IGNORECASE,
)
VALUE_FALLBACK_MIN_SIMILARITY = 0.95
VALUE_FALLBACK_MIN_MARGIN = 0.15
SINGLE_VALUE_FALLBACK_MIN_SIMILARITY = 0.995
SINGLE_VALUE_FALLBACK_MIN_MARGIN = 0.20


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


def _numeric_row_key(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not NUMERIC_ROW_KEY_RE.fullmatch(text):
        return None
    try:
        number = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    sign, digits, exponent = number.as_tuple()
    digits = list(digits)
    if not any(digits):
        return "numeric:0"
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exponent += 1
    sign_prefix = "-" if sign else ""
    return f"numeric:{sign_prefix}{''.join(str(digit) for digit in digits)}e{exponent}"


def _normalize_row_key(value: Any) -> str:
    numeric_key = _numeric_row_key(value)
    if numeric_key is not None:
        return numeric_key
    return normalize_header_match_text(value)


def _row_vector_evidence(
    prediction_row: List[Any],
    gold_row: List[Any],
    measure_matches: List[Tuple[int, int, float]],
) -> Tuple[float, int, bool]:
    similarity_sum = 0.0
    comparable_values = 0
    informative = False
    for prediction_column, gold_column, header_similarity in measure_matches:
        if (
            prediction_column >= len(prediction_row)
            or gold_column >= len(gold_row)
        ):
            continue
        prediction_value = prediction_row[prediction_column]
        gold_value = gold_row[gold_column]
        if prediction_value is None or gold_value is None:
            continue
        prediction_is_numeric = isinstance(prediction_value, (int, float))
        gold_is_numeric = isinstance(gold_value, (int, float))
        if prediction_is_numeric != gold_is_numeric:
            continue
        if prediction_is_numeric:
            denominator = max(abs(float(gold_value)), 1e-6)
            distance = min(
                1.0,
                abs(float(prediction_value) - float(gold_value)) / denominator,
            )
            informative = informative or prediction_value != 0 or gold_value != 0
        else:
            distance = (
                0.0
                if str(prediction_value).strip().casefold()
                == str(gold_value).strip().casefold()
                else 1.0
            )
            informative = informative or bool(
                str(prediction_value).strip() or str(gold_value).strip()
            )
        similarity_sum += header_similarity * (1.0 - distance)
        comparable_values += 1
    vector_similarity = (
        similarity_sum / len(measure_matches)
        if measure_matches
        else 0.0
    )
    return vector_similarity, comparable_values, informative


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


def _fuzzy_distance_is_eligible(left: str, right: str, distance: float) -> bool:
    """Allow conservative typo links; edit distance alone cannot prove equivalence."""
    shortest = min(len(left), len(right))
    if shortest < 4:
        return False
    if shortest < 7 and len(left) == len(right):
        return False
    edits = round(distance * max(len(left), len(right)))
    if shortest >= 20:
        max_edits = 4
        max_distance = 0.12
    elif shortest < 10:
        max_edits = 1
        max_distance = 0.25 if shortest < 7 else 0.16
    else:
        max_edits = 2
        max_distance = 0.20
    return edits <= max_edits and distance <= max_distance


def _unique_best(
    distances: List[Tuple[int, float]],
) -> Optional[Tuple[int, float]]:
    distances.sort(key=lambda item: item[1])
    if not distances:
        return None
    if len(distances) > 1 and distances[1][1] - distances[0][1] < 0.08:
        return None
    return distances[0]


def _temporal_header_parts(header: Any) -> Tuple[str, Optional[str]]:
    text = str(header).strip()
    match = TEMPORAL_SUFFIX_RE.search(text)
    if match is None:
        return normalize_header_match_text(text), None
    base = normalize_header_match_text(text[:match.start()].rstrip(" ,:-–—"))
    return base, match.group("qualifier").strip()


def _temporal_header_match(
    prediction: Any,
    gold: Any,
) -> Optional[Tuple[float, Dict[str, Any]]]:
    pred_base, pred_qualifier = _temporal_header_parts(prediction)
    gold_base, gold_qualifier = _temporal_header_parts(gold)
    if not pred_base or not gold_base or (pred_qualifier is None and gold_qualifier is None):
        return None

    base_distance = _levenshtein(pred_base, gold_base)
    if base_distance > 0.0:
        base_edits = round(base_distance * max(len(pred_base), len(gold_base)))
        if min(len(pred_base), len(gold_base)) < 12 or base_edits != 1 or base_distance > 0.06:
            return None

    if pred_qualifier is None:
        reason = "prediction_missing_temporal_qualifier"
        qualifier_status = "prediction_missing"
    elif gold_qualifier is None:
        reason = "gold_missing_temporal_qualifier"
        qualifier_status = "gold_missing"
    elif pred_qualifier.casefold() != gold_qualifier.casefold():
        reason = "temporal_qualifier_mismatch"
        qualifier_status = "mismatch"
    else:
        reason = "temporal_base_typo"
        qualifier_status = "matched"

    distance = _levenshtein(
        normalize_header_match_text(prediction),
        normalize_header_match_text(gold),
    )
    return distance, {
        "mapping_reason": reason,
        "temporal_qualifier_status": qualifier_status,
        "temporal_qualifier_missing": (
            (pred_qualifier is None) != (gold_qualifier is None)
        ),
        "prediction_temporal_qualifier": pred_qualifier,
        "gold_temporal_qualifier": gold_qualifier,
        "base_distance": round(base_distance, 6),
    }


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
                else (None if tier == "structural" else (0.0 if match is not None else None))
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

    def add_mapping(
        pred_index: int,
        gold_index: int,
        tier: str,
        distance: float,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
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
        if details:
            result[pred].update(details)
        used_gold.add(gold_index)

    # Exact labels must be unique on both axes to avoid order-dependent matches.
    pred_keys = [normalize_header_match_text(value) for value in pred_list]
    gold_keys = [normalize_header_match_text(value) for value in gold_list]
    for pred_index, pred in enumerate(pred_list):
        pred_key = pred_keys[pred_index]
        if pred_key and pred_keys.count(pred_key) == 1 and gold_keys.count(pred_key) == 1:
            add_mapping(pred_index, gold_keys.index(pred_key), "normalized", 0.0)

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
        pred_owners = [
            index for index, value in enumerate(pred_list)
            if normalize_header_text(value).replace(" ", "") == pred_acronym
        ]
        if len(matches) == 1 and matches[0] not in used_gold and len(pred_owners) == 1:
            add_mapping(pred_index, matches[0], "acronym", 0.0)

    # A title-derived measure may differ only by a terminal year or year range.
    temporal_candidates: Dict[int, Tuple[int, float, Dict[str, Any]]] = {}
    for pred_index, pred in enumerate(pred_list):
        if str(pred) in result:
            continue
        candidates: List[Tuple[int, float, Dict[str, Any]]] = []
        for gold_index, gold in enumerate(gold_list):
            match = _temporal_header_match(pred, gold)
            if match is not None:
                distance, details = match
                candidates.append((gold_index, distance, details))
        best = _unique_best([(index, distance) for index, distance, _ in candidates])
        if best is not None:
            details = next(item[2] for item in candidates if item[0] == best[0])
            temporal_candidates[pred_index] = (best[0], best[1], details)

    temporal_owners: Dict[int, List[int]] = {}
    for pred_index, (gold_index, _, _) in temporal_candidates.items():
        temporal_owners.setdefault(gold_index, []).append(pred_index)
    for pred_index, (gold_index, distance, details) in temporal_candidates.items():
        if gold_index not in used_gold and len(temporal_owners[gold_index]) == 1:
            add_mapping(
                pred_index,
                gold_index,
                "temporal_qualifier",
                distance,
                details,
            )

    # Guarded fuzzy links need a unique best on both axes and a clear margin.
    fuzzy_candidates: Dict[int, List[Tuple[int, float]]] = {}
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
            if _fuzzy_distance_is_eligible(pred_key, gold_key, distance):
                candidates.append((gold_index, distance))
        best = _unique_best(candidates)
        if best is not None:
            fuzzy_candidates[pred_index] = [best]

    gold_fuzzy_owners: Dict[int, List[int]] = {}
    for pred_index, candidates in fuzzy_candidates.items():
        gold_fuzzy_owners.setdefault(candidates[0][0], []).append(pred_index)
    for pred_index, candidates in fuzzy_candidates.items():
        gold_index, distance = candidates[0]
        if gold_index not in used_gold and len(gold_fuzzy_owners[gold_index]) == 1:
            add_mapping(pred_index, gold_index, "fuzzy", distance)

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


def _row_label_matches(
    prediction_rows: List[List[Any]],
    gold_rows: List[List[Any]],
    prediction_key_column: int = 0,
    gold_key_column: int = 0,
    measure_matches: Optional[List[Tuple[int, int, float]]] = None,
) -> Dict[int, Tuple[int, str]]:
    """Match rows by labels, optionally resolving repeated labels with cell values."""
    prediction_labels = [
        row[prediction_key_column]
        if prediction_key_column < len(row)
        else None
        for row in prediction_rows
    ]
    gold_labels = [
        row[gold_key_column] if gold_key_column < len(row) else None
        for row in gold_rows
    ]
    pred_keys = [_normalize_row_key(value) if value is not None else "" for value in prediction_labels]
    gold_keys = [_normalize_row_key(value) if value is not None else "" for value in gold_labels]
    pred_numeric = [_numeric_row_key(value) is not None for value in prediction_labels]
    gold_numeric = [_numeric_row_key(value) is not None for value in gold_labels]

    if measure_matches is not None:
        candidates: Dict[int, List[Tuple[int, str, float]]] = {}
        exact_gold_indices: set[int] = set()
        for pred_index, pred_key in enumerate(pred_keys):
            if not pred_key:
                continue
            exact = [
                gold_index
                for gold_index, gold_key in enumerate(gold_keys)
                if gold_key == pred_key
            ]
            if exact:
                candidates[pred_index] = [
                    (gold_index, "normalized", 0.0)
                    for gold_index in exact
                ]
                exact_gold_indices.update(exact)

        fuzzy_candidates: Dict[int, Tuple[int, float]] = {}
        ambiguous_fuzzy_predictions: set[int] = set()
        ambiguous_fuzzy_gold_indices: set[int] = set()
        for pred_index, pred_key in enumerate(pred_keys):
            if pred_index in candidates or not pred_key:
                continue
            distances = []
            for gold_index, gold_key in enumerate(gold_keys):
                if (
                    gold_index in exact_gold_indices
                    or not gold_key
                    or pred_numeric[pred_index]
                    or gold_numeric[gold_index]
                ):
                    continue
                distance = _levenshtein(pred_key, gold_key)
                if _fuzzy_distance_is_eligible(pred_key, gold_key, distance):
                    distances.append((gold_index, distance))
            if not distances:
                continue
            best = _unique_best(distances)
            if best is None:
                ambiguous_fuzzy_predictions.add(pred_index)
                ambiguous_fuzzy_gold_indices.update(
                    gold_index for gold_index, _ in distances
                )
            else:
                fuzzy_candidates[pred_index] = best
        for pred_index, (gold_index, distance) in fuzzy_candidates.items():
            candidates[pred_index] = [(gold_index, "fuzzy", distance)]

        fallback_scores: Dict[Tuple[int, int], float] = {}
        if measure_matches:
            label_owned_gold = {
                gold_index
                for row_candidates in candidates.values()
                for gold_index, _, _ in row_candidates
            }
            fallback_gold = label_owned_gold | ambiguous_fuzzy_gold_indices
            minimum_comparable_values = (
                1
                if len(measure_matches) == 1
                else max(2, ceil(0.75 * len(measure_matches)))
            )
            minimum_similarity = (
                SINGLE_VALUE_FALLBACK_MIN_SIMILARITY
                if len(measure_matches) == 1
                else VALUE_FALLBACK_MIN_SIMILARITY
            )
            minimum_margin = (
                SINGLE_VALUE_FALLBACK_MIN_MARGIN
                if len(measure_matches) == 1
                else VALUE_FALLBACK_MIN_MARGIN
            )
            for pred_index, prediction_row in enumerate(prediction_rows):
                if (
                    pred_index in candidates
                    or pred_index in ambiguous_fuzzy_predictions
                    or pred_numeric[pred_index]
                ):
                    continue
                ranked_vectors = []
                for gold_index, gold_row in enumerate(gold_rows):
                    if not gold_keys[gold_index]:
                        continue
                    similarity, comparable_values, informative = _row_vector_evidence(
                        prediction_row,
                        gold_row,
                        measure_matches,
                    )
                    if (
                        comparable_values >= minimum_comparable_values
                        and informative
                    ):
                        ranked_vectors.append((gold_index, similarity))
                ranked_vectors.sort(key=lambda item: (-item[1], item[0]))
                if not ranked_vectors:
                    continue
                best_gold, best_similarity = ranked_vectors[0]
                next_similarity = (
                    ranked_vectors[1][1]
                    if len(ranked_vectors) > 1
                    else 0.0
                )
                if (
                    best_gold not in fallback_gold
                    and best_similarity >= minimum_similarity
                    and best_similarity - next_similarity >= minimum_margin
                ):
                    candidates[pred_index] = [
                        (best_gold, "value_fallback", 0.0)
                    ]
                    fallback_scores[(pred_index, best_gold)] = best_similarity

        if not candidates or not gold_rows:
            return {}

        invalid_cost = 1e9
        costs = [
            [invalid_cost for _ in gold_rows]
            for _ in prediction_rows
        ]
        for pred_index, row_candidates in candidates.items():
            for gold_index, tier, label_distance in row_candidates:
                if tier == "value_fallback":
                    value_score = fallback_scores[(pred_index, gold_index)]
                else:
                    label_similarity = 1.0 - label_distance if tier == "fuzzy" else 1.0
                    value_score = 0.0
                    for pred_column, gold_column, header_similarity in measure_matches:
                        pred_value = (
                            prediction_rows[pred_index][pred_column]
                            if pred_column < len(prediction_rows[pred_index])
                            else None
                        )
                        gold_value = (
                            gold_rows[gold_index][gold_column]
                            if gold_column < len(gold_rows[gold_index])
                            else None
                        )
                        if (
                            isinstance(pred_value, (int, float))
                            and isinstance(gold_value, (int, float))
                        ):
                            denominator = max(abs(float(gold_value)), 1e-6)
                            distance = min(
                                1.0,
                                abs(float(pred_value) - float(gold_value)) / denominator,
                            )
                        else:
                            distance = (
                                0.0
                                if str(pred_value).strip().casefold()
                                == str(gold_value).strip().casefold()
                                else 1.0
                            )
                        value_score += (
                            header_similarity * label_similarity * (1.0 - distance)
                        )
                costs[pred_index][gold_index] = -value_score

        pred_indices, gold_indices = linear_sum_assignment(costs)
        matches: Dict[int, Tuple[int, str]] = {}
        for pred_index, gold_index in zip(pred_indices, gold_indices):
            candidate = next(
                (
                    (tier, distance)
                    for candidate_gold, tier, distance in candidates.get(pred_index, [])
                    if candidate_gold == gold_index
                ),
                None,
            )
            if candidate is not None:
                matches[pred_index] = (gold_index, candidate[0])
        return matches

    matches: Dict[int, Tuple[int, str]] = {}
    used_gold: set[int] = set()

    for pred_index, pred_key in enumerate(pred_keys):
        if not pred_key or pred_keys.count(pred_key) != 1 or gold_keys.count(pred_key) != 1:
            continue
        gold_index = gold_keys.index(pred_key)
        matches[pred_index] = (gold_index, "normalized")
        used_gold.add(gold_index)

    fuzzy_candidates: Dict[int, Tuple[int, float]] = {}
    for pred_index, pred_key in enumerate(pred_keys):
        if pred_index in matches or not pred_key:
            continue
        distances = []
        for gold_index, gold_key in enumerate(gold_keys):
            if (
                gold_index in used_gold
                or not gold_key
                or pred_numeric[pred_index]
                or gold_numeric[gold_index]
            ):
                continue
            distance = _levenshtein(pred_key, gold_key)
            if _fuzzy_distance_is_eligible(pred_key, gold_key, distance):
                distances.append((gold_index, distance))
        best = _unique_best(distances)
        if best is not None:
            fuzzy_candidates[pred_index] = best

    owners: Dict[int, List[int]] = {}
    for pred_index, (gold_index, _) in fuzzy_candidates.items():
        owners.setdefault(gold_index, []).append(pred_index)
    for pred_index, (gold_index, _) in fuzzy_candidates.items():
        if len(owners[gold_index]) == 1:
            matches[pred_index] = (gold_index, "fuzzy")
    return matches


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
    distances = [
        (index, distance)
        for index, distance in distances
        if _fuzzy_distance_is_eligible(
            label_key,
            normalize_header_match_text(candidates[index]),
            distance,
        )
    ]
    best = _unique_best(distances)
    if best is not None:
        return best[0], "fuzzy"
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
            if match[1] == "fuzzy":
                reverse_match = _unique_axis_match(pred_headers[match[0]], gold_row_keys)
                if reverse_match is None or reverse_match[0] != gold_index:
                    continue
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
            if row
        ]
        candidate_labels = [pred.rows[index][0] for index in candidate_indices]
        match = _unique_axis_match(gold_header, candidate_labels)
        if match is not None:
            pred_row_index = candidate_indices[match[0]]
            if pred_row_index in used_pred_rows:
                continue
            if match[1] == "fuzzy":
                reverse_match = _unique_axis_match(
                    pred.rows[pred_row_index][0],
                    gold_headers,
                )
                if reverse_match is None or reverse_match[0] != gold_header_index:
                    continue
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

    singleton_measure_by_structure = (
        len(gold_headers) == 1
        and len(pred.rows) == 1
        and len(column_matches) == len(gold_row_keys)
        and len({match[0] for match in column_matches.values()}) == len(gold_row_keys)
        and not identity_conflicts
        and (
            0 not in row_matches
            or row_matches[0][1] == "fuzzy"
        )
    )
    if singleton_measure_by_structure:
        row_matches = {0: (0, "structural")}
        used_pred_rows.add(0)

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
    if singleton_measure_by_structure:
        structural_mapping = measure_header_mapping.get(str(pred_row_keys[0]))
        if structural_mapping is not None:
            structural_mapping["mapping_reason"] = "singleton_measure_by_structure"
    header_mapping = dict(row_key_mapping)
    for label, mapping in measure_header_mapping.items():
        has_role_collision = any(
            str(existing_label).strip().casefold() == str(label).strip().casefold()
            for existing_label in header_mapping
        )
        mapping_key = f"{label} [measure]" if has_role_collision else label
        header_mapping[mapping_key] = mapping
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
        "mapping_reason": (
            "singleton_measure_by_structure"
            if singleton_measure_by_structure
            else None
        ),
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

    prediction_measure_headers = evaluation_prediction.columns[1:]
    evaluation_measure_mapping = map_headers(
        prediction_measure_headers,
        gold.columns[1:],
    )
    gold_header_indices = {
        normalize_header_match_text(header): index
        for index, header in enumerate(gold.columns)
    }
    evaluation_measure_matches: List[Tuple[int, int, float]] = []
    for prediction_column_index, header in enumerate(
        prediction_measure_headers,
        start=1,
    ):
        mapping = evaluation_measure_mapping.get(str(header), {})
        if mapping.get("status") != "mapped":
            continue
        matching_gold_indices = [
            index
            for index, gold_header in enumerate(gold.columns[1:], start=1)
            if str(gold_header) == mapping.get("gold_header")
        ]
        if len(matching_gold_indices) != 1:
            continue
        header_similarity = (
            1.0 - float(mapping["distance"])
            if mapping.get("tier") in {"fuzzy", "temporal_qualifier"}
            else 1.0
        )
        evaluation_measure_matches.append(
            (prediction_column_index, matching_gold_indices[0], header_similarity)
        )
    row_matches = _row_label_matches(
        evaluation_prediction.rows,
        gold.rows,
        measure_matches=evaluation_measure_matches,
    )
    if candidate:
        missing_rows = max(
            0,
            len(gold.rows) - candidate_evidence.get("column_matches", 0),
        )
        extra_rows = candidate_evidence.get("extra_prediction_columns", 0)
    else:
        prediction_row_indices = {
            index
            for index, row in enumerate(evaluation_prediction.rows)
            if row
        }
        matched_gold_indices = {
            gold_index
            for gold_index, tier in row_matches.values()
            if tier != "value_fallback"
        }
        matched_prediction_indices = {
            pred_index
            for pred_index, (_, tier) in row_matches.items()
            if tier != "value_fallback"
        }
        extra_rows = len(prediction_row_indices - matched_prediction_indices)
        missing_rows = len(gold.rows) - len(matched_gold_indices)

    matched_cells = 0
    numeric_value_similarities: List[float] = []
    key_header_mapped = (
        candidate
        or key_mapping.get("status") in {"mapped", "key_alias"}
    )
    row_label_mapping: List[Dict[str, Any]] = []
    for pred_row_index, pred_row in enumerate(evaluation_prediction.rows):
        if not pred_row:
            continue
        row_match = row_matches.get(pred_row_index)
        row_match_detail = {
            "prediction_label": str(pred_row[0]),
            "gold_label": None,
            "status": "unmatched",
            "tier": None,
            "edit_distance": None,
            "confidence": 0.0,
            "role": "row_key",
        }
        if row_match is None:
            row_label_mapping.append(row_match_detail)
            continue
        gold_row_index, tier = row_match
        pred_key = _normalize_row_key(pred_row[0])
        gold_key = _normalize_row_key(gold.rows[gold_row_index][0])
        if tier == "fuzzy":
            row_distance = _levenshtein(pred_key, gold_key)
        elif tier == "value_fallback":
            row_distance = None
        else:
            row_distance = 0.0
        row_label_mapping.append({
            "prediction_label": str(pred_row[0]),
            "gold_label": str(gold.rows[gold_row_index][0]),
            "status": "mapped",
            "tier": tier,
            "edit_distance": (
                round(row_distance, 6)
                if row_distance is not None
                else None
            ),
            "confidence": (
                round(1.0 - row_distance, 6)
                if row_distance is not None
                else None
            ),
            "mapping_reason": (
                "unique_value_vector_fallback"
                if tier == "value_fallback"
                else None
            ),
            "role": "row_key",
        })
        if key_header_mapped and tier != "value_fallback":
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
                prediction_value = pred_row[column_index]
                gold_value = gold.rows[gold_row_index][gold_column_index]
                if isinstance(prediction_value, (int, float)) and isinstance(gold_value, (int, float)):
                    denominator = max(abs(float(gold_value)), 1e-6)
                    relative_error = min(
                        1.0,
                        abs(float(prediction_value) - float(gold_value)) / denominator,
                    )
                    numeric_value_similarities.append(1.0 - relative_error)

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
        "row_label_mapping": row_label_mapping,
        "unmatched_prediction_headers": unmatched,
        "missing_gold_headers": missing_gold_headers,
        "transpose_candidate": candidate,
        "transpose_confirmed": False,
        "transpose_mapping_complete": (
            missing_rows == 0
            and extra_rows == 0
            and len(missing_measure_headers) == 0
            and len(unmatched_measure_headers) == 0
        ),
        "mapping_reason": candidate_evidence.get("mapping_reason"),
        "matched_cells": matched_cells,
        "matched_value_count": len(numeric_value_similarities),
        "numeric_value_similarity": (
            sum(numeric_value_similarities) / len(numeric_value_similarities)
            if numeric_value_similarities
            else 0.0
        ),
        "missing_cells": missing_cells,
        "extra_cells": extra_cells,
        "evaluation_triplet_count": eval_triplets,
        "gold_triplet_count": gold_triplets,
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
