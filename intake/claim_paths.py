"""A claim's values as "path -> value" pairs: the form every value-by-value comparison works on.

    flatten   nested JSON -> {"path": value}   (service_lines[2].charges -> 223.0)
    align     a box blank as a whole on one side ("no referring provider") becomes one None per field
              the other side has there, so the two sides compare field by field
    is_blank  None, or an empty list

The agent compares a reading with its second reading with them (verify.py, verify_ub04.py) and finds
the printed text behind a value (normalize_ub04.py). The scorer (evals/evaluate.py) compares a claim
with its answer key with them.
"""

# =============================================================================
# 1. Flattening: nested JSON -> {"path": value}
# =============================================================================
# {"patient": {"name": {"last": "HUSSAIN"}}}  ->  {"patient.name.last": "HUSSAIN"}
# A list of objects gets an index:   service_lines[0].charges
# A list of plain values (modifiers, pointers, diagnosis codes) stays ONE value,
# because ["RT", "59"] vs ["59", "RT"] is a single right-or-wrong answer.


def flatten(value, path: str = "") -> dict:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            result.update(flatten(child, f"{path}.{key}" if path else key))
        return result
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        result = {}
        for i, child in enumerate(value):
            result.update(flatten(child, f"{path}[{i}]"))
        return result
    return {path: value}  # a plain value, None, or a list of plain values


def is_blank(value) -> bool:
    """A blank box: None, or an empty list (no modifiers, no diagnosis codes)."""
    return value is None or value == []


# =============================================================================
# 2. Aligning the two sides
# =============================================================================


def align(truth: dict, ours: dict) -> tuple[dict, dict]:
    """Make whole blank boxes comparable field by field.

    Example: the answer key has no referring provider, flattened as
    {"referring_provider": None}. If the extractor read one, its side has
    referring_provider.qualifier, .name and .npi instead. Without aligning,
    the two sides share no path and the result is a confusing mix of
    <missing> rows. After aligning, the answer key side has those three paths
    set to None, so the report shows 3 hallucinated values: clear and countable.
    """

    def expand(side: dict, other: dict) -> dict:
        result = {}
        for path, value in side.items():
            inner = []
            if is_blank(value) and path not in other:
                inner = [p for p in other if p.startswith((f"{path}.", f"{path}["))]
            if inner:
                result.update(dict.fromkeys(inner))  # one None per inner field, same position
            else:
                result[path] = value
        return result

    truth = expand(truth, ours)
    ours = expand(ours, truth)
    return truth, ours
