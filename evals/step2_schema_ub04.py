"""Step 2 for the UB-04: the schemas, checked against the answer keys and the API.

    python -m evals.step2_schema_ub04 check   # free: shape and API limits, the dev answer keys, one example
    python -m evals.step2_schema_ub04 probe   # a few cents: does the API accept both raw schemas?

check
  1. Saves the schemas to outputs/step2_ub04/: the final one, and the two raw
     ones (header boxes, service lines) as the API receives them. Checks that
     the raw ones stay within the API's documented limits (no union-type
     field, no optional field) and are flat: no $ref, and no object except
     the items of a list (see raw_schema_ub04.py why).
  2. Loads every dev UB-04 answer key through the final schema. Each value that
     comes out must equal the answer key's: if one doesn't, the schema is wrong.
  3. Counts the values per claim and prints one claim, flattened.

probe
  Before the LLM model writes anything, the API compiles the schema into a
  grammar that constrains its output, and refuses a schema it cannot compile
  (a refused call is not billed). One small call per schema and model sends
  the raw schema the way the extractor will, with no claim attached, and asks
  for an empty claim. The reply must parse into its raw schema. Results:
  outputs/step2_ub04/probe.json.
"""

import argparse
import json
import time

import anthropic

from evals.step2_schema import MAX_OPTIONAL_FIELDS, MAX_UNION_FIELDS
from intake.claim_paths import flatten
from intake.config import MODELS, OUTPUT_DIR, SERVER_FALLBACK_MODELS, dev_ub04_claim_ids, ground_truth_path
from intake.llm import cost_in_dollars, get_client
from intake.raw_schema_ub04 import RawUb04Header, RawUb04Lines, api_schema
from intake.schema_ub04 import Ub04Claim, load_ub04_answer_key

OUT_DIR = OUTPUT_DIR / "step2_ub04"
EXAMPLE_CLAIM = "claim_0053"  # a dev inpatient stay: value codes, procedures, an operating physician
RAW_MODELS = {"header": RawUb04Header, "lines": RawUb04Lines}  # one call each

# =============================================================================
# 1. check (free)
# =============================================================================


def objects_in(schema: dict, path: str = "") -> list[tuple[str, dict]]:
    """Every object in a schema as sent to the API, with where it is: the root, and each list's items."""
    found = [(path or "<root>", schema)]
    for name, field in schema.get("properties", {}).items():
        if field.get("type") == "object":
            found += objects_in(field, f"{path}{name}.")
        elif field.get("type") == "array" and field["items"].get("type") == "object":
            found += objects_in(field["items"], f"{path}{name}[].")
    return found


def limited_fields(schema: dict) -> tuple[list[str], list[str]]:
    """(union-typed fields, optional fields), over every object of the schema (the API counts them all)."""
    unions, optionals = [], []
    for where, obj in objects_in(schema):
        required = set(obj.get("required", []))
        for name, field in obj["properties"].items():
            if "anyOf" in field or isinstance(field.get("type"), list):
                unions.append(f"{where}{name}")
            if name not in required:
                optionals.append(f"{where}{name}")
    return unions, optionals


def flat_shape_problems(schema: dict) -> list[str]:
    """What breaks the flat shape: a $ref, or an object that is not the items of a list."""
    problems = ["a $ref"] if "$ref" in json.dumps(schema) else []
    for name, field in schema["properties"].items():
        if field.get("type") == "object":
            problems.append(f"{name} is an object")
        if field.get("type") == "array":
            item_fields = field["items"].get("properties", {}).values()
            problems += [f"{name}[] holds an object or a list" for f in item_fields if f.get("type") != "string"]
    return problems


def save_schemas() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ub04_final_schema_pydantic.json").write_text(json.dumps(Ub04Claim.model_json_schema(), indent=2))
    for call, model in RAW_MODELS.items():
        schema = api_schema(model)
        (OUT_DIR / f"ub04_raw_{call}_schema_api.json").write_text(json.dumps(schema, indent=2))
        unions, optionals = limited_fields(schema)
        problems = flat_shape_problems(schema)
        texts = sum(1 for f in schema["properties"].values() if f.get("type") == "string")
        lists = [n for n, f in schema["properties"].items() if f.get("type") == "array"]
        print(f"{model.__name__} (call '{call}'): {texts} text fields and {len(lists)} lists ({', '.join(lists)}), "
              f"{len(json.dumps(schema)):,} characters as sent")
        print(f"    {len(unions)} union-typed fields (API limit {MAX_UNION_FIELDS}), {len(optionals)} optional "
              f"fields (API limit {MAX_OPTIONAL_FIELDS}), flat: {'yes' if not problems else problems}")
        if unions or optionals or problems:
            raise SystemExit(f"{model.__name__} is not the shape the API accepts.")
    print(f"Schemas saved to {OUT_DIR}")


def check_answer_keys() -> None:
    claim_ids = dev_ub04_claim_ids()
    print(f"\nChecking the {len(claim_ids)} dev UB-04 answer keys against the final schema...")
    value_counts = []
    for claim_id in claim_ids:
        ours = flatten(load_ub04_answer_key(claim_id).model_dump())  # raises if the shape doesn't fit
        original = flatten(json.loads(ground_truth_path(claim_id).read_text())["fields"])
        lost = {p: (v, original.get(p, "<missing>")) for p, v in ours.items() if original.get(p, "<missing>") != v}
        if lost:
            raise SystemExit(f"{claim_id}: values changed on the way through the schema: {lost}")
        value_counts.append(len(ours))
    print(f"    all {len(claim_ids)} fit the schema, and no value changed on the way through")
    print(f"    values per claim: min {min(value_counts)}, max {max(value_counts)}, "
          f"total {sum(value_counts):,} across the dev set")


def show_example() -> None:
    flat = flatten(load_ub04_answer_key(EXAMPLE_CLAIM).model_dump())
    print(f"\n{EXAMPLE_CLAIM}, the {len(flat)} values the extractor must get right:")
    for path, value in flat.items():
        print(f"    {path:<45} {value!r}")


def cmd_check(_args) -> None:
    save_schemas()
    check_answer_keys()
    show_example()


# =============================================================================
# 2. probe (a few cents)
# =============================================================================

PROBE_SYSTEM = "You fill in the output schema of a UB-04 (CMS-1450) claim form."
PROBE_INSTRUCTION = (
    'No claim is attached: this call only tests the output format. Return an empty claim: every '
    'text field "" and every list [].'
)


def probe_request(model: str, schema: dict) -> dict:
    """A request shaped like the extractor's (same schema, effort and safety net), with no claim."""
    fallback = {}
    if model in SERVER_FALLBACK_MODELS:
        fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    return dict(
        model=model,
        max_tokens=4000,
        system=PROBE_SYSTEM,
        messages=[{"role": "user", "content": PROBE_INSTRUCTION}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        **fallback,
    )


def probe(client, model: str, call: str) -> dict:
    """One call: was the schema accepted, and does the reply parse into its raw schema?"""
    raw_model = RAW_MODELS[call]
    start = time.perf_counter()
    try:
        response = client.beta.messages.create(**probe_request(model, api_schema(raw_model)))
    except anthropic.APIStatusError as error:  # e.g. 400: the schema could not be compiled
        return {"model": model, "call": call, "accepted": False, "error": f"{error.status_code}: {error.message}"}
    outcome = {
        "model": model, "call": call, "accepted": True, "served_model": response.model,
        "stop_reason": response.stop_reason,
        "input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens,
        "cost": cost_in_dollars(response.usage, model), "seconds": round(time.perf_counter() - start, 1),
    }
    text = "".join(block.text for block in response.content if block.type == "text")
    try:
        raw_model.model_validate_json(text)
        outcome["parsed"] = True
    except ValueError as error:
        outcome["parsed"] = False
        outcome["error"] = str(error)[:500]
    return outcome


def cmd_probe(args) -> None:
    client = get_client()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for model in args.models:
        for call in RAW_MODELS:
            outcome = probe(client, model, call)
            outcomes.append(outcome)
            if outcome["accepted"]:
                print(f"{model} {call}: accepted, stop_reason={outcome['stop_reason']}, parsed={outcome['parsed']}, "
                      f"{outcome['input_tokens']:,} in / {outcome['output_tokens']:,} out, "
                      f"${outcome['cost']:.4f}, {outcome['seconds']} s")
            else:
                print(f"{model} {call}: REFUSED: {outcome['error']}")
    (OUT_DIR / "probe.json").write_text(json.dumps(outcomes, indent=2))
    print(f"Total ${sum(o.get('cost', 0.0) for o in outcomes):.4f}; saved to {OUT_DIR / 'probe.json'}")
    if not all(o["accepted"] and o.get("parsed") for o in outcomes):
        raise SystemExit("A raw UB-04 schema is not usable on every model probed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="free: shape and API limits, the dev answer keys, one example").set_defaults(
        run=cmd_check
    )
    probe_parser = commands.add_parser("probe", help="a few cents: does the API accept both raw schemas?")
    probe_parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS, help="default: all three")
    probe_parser.set_defaults(run=cmd_probe)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
