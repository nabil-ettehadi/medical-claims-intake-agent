"""Step 2: check the schema against the answer keys. No API calls, free.

Run from the repo root:
    python -m intake.step2_schema

It does four things:
  1. Saves the schema twice to outputs/step2/: as Pydantic writes it, and as
     the SDK will send it to Claude (so you can see what the model reads),
     and checks it stays within the API's structured-output limits.
  2. Loads every dev CMS-1500 answer key through the schema. If one fails,
     the SCHEMA is wrong (the answer keys are the reference), so we fix it.
  3. Checks nothing is lost on the way: each value that comes out of the
     schema must equal the value in the answer key.
  4. Counts the values per claim (the "fields" we will grade in Step 4) and
     prints one claim, flattened, so you can see what we'll compare.
"""

import json

from anthropic import transform_schema

from intake.config import OUTPUT_DIR, dev_claim_ids, ground_truth_path
from intake.schema import Cms1500Claim, load_answer_key

EXAMPLE_CLAIM = "claim_0006"

# =============================================================================
# 1. Flattening: nested JSON -> {"path": value}
# =============================================================================
# Comparing two nested JSON objects is easiest when both are flattened into
# one level of "path -> value" pairs:
#     {"patient": {"name": {"last": "HUSSAIN"}}}  ->  {"patient.name.last": "HUSSAIN"}
# A list of objects gets an index:   service_lines[0].charges
# A list of plain values (modifiers, pointers, diagnosis codes) stays ONE value,
# because ["RT", "59"] vs ["59", "RT"] is a single right-or-wrong answer.
# Step 4 will grade exactly these paths, one by one.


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


# =============================================================================
# 2. Save the schema (what Claude will see) and check the API limits
# =============================================================================
# The API compiles the schema into a grammar that constrains Claude's output.
# Its documented limits per request (Dec 2026):
#   - at most 16 fields with a union type ("anyOf", e.g. "number OR null")
#   - at most 24 optional fields (fields not listed as "required")
MAX_UNION_FIELDS = 16
MAX_OPTIONAL_FIELDS = 24


def count_limited_fields(api_schema: dict) -> tuple[list[str], list[str]]:
    """(union-typed fields, optional fields) in a schema as sent to the API."""
    objects = {"Cms1500Claim": api_schema, **api_schema.get("$defs", {})}
    unions, optionals = [], []
    for object_name, obj in objects.items():
        required = set(obj.get("required", []))
        for field_name, field in obj.get("properties", {}).items():
            path = f"{object_name}.{field_name}"
            if "anyOf" in field or isinstance(field.get("type"), list):
                unions.append(path)
            if field_name not in required:
                optionals.append(path)
    return unions, optionals



def save_schemas() -> None:
    out_dir = OUTPUT_DIR / "step2"
    out_dir.mkdir(parents=True, exist_ok=True)

    pydantic_schema = Cms1500Claim.model_json_schema()
    # transform_schema() is what the SDK applies before sending: it adds
    # "additionalProperties": false everywhere and moves any constraint the
    # API doesn't support into the description text.
    api_schema = transform_schema(Cms1500Claim)

    (out_dir / "cms1500_schema_pydantic.json").write_text(json.dumps(pydantic_schema, indent=2))
    (out_dir / "cms1500_schema_api.json").write_text(json.dumps(api_schema, indent=2))
    print(f"Schema saved to {out_dir} ({len(json.dumps(api_schema)):,} characters as sent to the API)")

    unions, optionals = count_limited_fields(api_schema)
    print(f"    union-typed fields: {len(unions)} (API limit {MAX_UNION_FIELDS}): {', '.join(unions)}")
    print(f"    optional fields:    {len(optionals)} (API limit {MAX_OPTIONAL_FIELDS})")
    if len(unions) > MAX_UNION_FIELDS or len(optionals) > MAX_OPTIONAL_FIELDS:
        raise SystemExit("The schema exceeds the API's structured-output limits.")


# =============================================================================
# 3. Validate the dev answer keys and check the round trip
# =============================================================================


def check_answer_keys() -> None:
    cms1500_ids = [
        c for c in dev_claim_ids()
        if json.loads(ground_truth_path(c).read_text())["fields"]["form_type"] == "CMS-1500"
    ]
    print(f"\nChecking {len(cms1500_ids)} dev CMS-1500 answer keys against the schema...")

    value_counts = []
    for claim_id in cms1500_ids:
        claim = load_answer_key(claim_id)  # raises an error if the shape doesn't fit
        ours = flatten(claim.model_dump())  # model_dump(): Pydantic object -> plain dict
        original = flatten(json.loads(ground_truth_path(claim_id).read_text())["fields"])

        # Every path we keep must exist in the answer key with the same value.
        # (Python treats 1 == 1.0 as equal, so units 1 vs 1.0 is fine.)
        lost = {p: (v, original.get(p, "<missing>")) for p, v in ours.items() if original.get(p, "<missing>") != v}
        if lost:
            raise SystemExit(f"{claim_id}: values changed on the way through the schema: {lost}")
        value_counts.append(len(ours))

    print(f"    all {len(cms1500_ids)} fit the schema, and no value changed on the way through")
    print(
        f"    values per claim: min {min(value_counts)}, max {max(value_counts)}, "
        f"total {sum(value_counts):,} across the dev set"
    )


# =============================================================================
# 4. Show one claim, flattened
# =============================================================================


def show_example() -> None:
    flat = flatten(load_answer_key(EXAMPLE_CLAIM).model_dump())
    print(f"\n{EXAMPLE_CLAIM}, the {len(flat)} values the extractor must get right:")
    for path, value in flat.items():
        print(f"    {path:<45} {value!r}")


def main() -> None:
    save_schemas()
    check_answer_keys()
    show_example()


if __name__ == "__main__":
    main()
