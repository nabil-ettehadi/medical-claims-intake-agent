"""The UB-04 schemas: the final one (schema_ub04.py) and the two raw ones the LLM model fills in.

Like tests/test_intake_schema.py, the shape check reads every UB-04 answer key,
eval ones too: the final run must not crash on a claim whose key does not fit.
It checks only the shape, and its failure message names fields, never values.
The value-by-value check reads the dev keys only.
"""

import json
import re
import types
import typing

import pytest
from anthropic import transform_schema
from pydantic import BaseModel, ValidationError

from generator.dataset import load_config
from intake import schema_ub04
from intake.config import GROUND_TRUTH_DIR, REPO_ROOT, dev_ub04_claim_ids
from intake.evaluate import flatten
from intake.raw_schema_ub04 import RawUb04Header, RawUb04Lines, api_schema
from intake.schema import _Base
from intake.schema_ub04 import StatementPeriod, Ub04Claim, load_ub04_answer_key
from intake.step2_schema_ub04 import flat_shape_problems, limited_fields, objects_in

UB04_IDS = sorted(
    p.stem for p in GROUND_TRUTH_DIR.glob("claim_*.json")
    if json.loads(p.read_text())["fields"]["form_type"] == "UB-04"
)

# The v1 field list, as approved: every value the extractor returns, one entry per field
# ([] stands for every item of a list).
V1_FIELDS = [
    "billing_provider.name", "billing_provider.address.line1", "billing_provider.address.city",
    "billing_provider.address.state", "billing_provider.address.zip", "billing_provider.phone",
    "billing_provider.npi",
    "patient_control_number", "medical_record_number", "type_of_bill", "federal_tax_id",
    "statement_period.from", "statement_period.through",
    "patient.name.last", "patient.name.first", "patient.name.middle_initial", "patient.name.suffix",
    "patient.address.line1", "patient.address.city", "patient.address.state", "patient.address.zip",
    "patient.date_of_birth", "patient.sex",
    "admission.date", "admission.hour", "admission.type", "admission.point_of_origin",
    "discharge_hour", "patient_discharge_status",
    "value_codes[].code", "value_codes[].amount",
    "service_lines[].line_number", "service_lines[].revenue_code", "service_lines[].hcpcs",
    "service_lines[].modifiers", "service_lines[].rate", "service_lines[].service_date",
    "service_lines[].units", "service_lines[].total_charges", "service_lines[].non_covered_charges",
    "total_charges", "total_non_covered_charges",
    "payers[].name", "payers[].health_plan_id", "payers[].prior_payments",
    "insureds[].name.last", "insureds[].name.first", "insureds[].name.middle_initial", "insureds[].name.suffix",
    "insureds[].relationship_code", "insureds[].unique_id", "insureds[].group_name", "insureds[].group_number",
    "principal_diagnosis.code", "principal_diagnosis.poa", "other_diagnoses[].code", "other_diagnoses[].poa",
    "admitting_diagnosis", "pps_code",
    "principal_procedure.code", "principal_procedure.date", "other_procedures[].code", "other_procedures[].date",
    "attending_provider.npi", "attending_provider.last", "attending_provider.first",
    "operating_provider.npi", "operating_provider.last", "operating_provider.first",
    "other_providers[].qualifier", "other_providers[].npi", "other_providers[].last", "other_providers[].first",
]


def _fields_of(model: type[BaseModel], prefix: str = "") -> list[str]:
    """Every field of a schema as a path (see V1_FIELDS), from the classes themselves."""
    paths = []
    for name, info in model.model_fields.items():
        path = f"{prefix}{info.alias or name}"
        kind = info.annotation
        if isinstance(kind, types.UnionType) or typing.get_origin(kind) is typing.Union:  # X | None
            kind = next(k for k in typing.get_args(kind) if k is not type(None))
        if typing.get_origin(kind) is list and issubclass(typing.get_args(kind)[0], BaseModel):
            path, kind = f"{path}[]", typing.get_args(kind)[0]  # a list of plain values stays one value
        paths += _fields_of(kind, f"{path}.") if isinstance(kind, type) and issubclass(kind, BaseModel) else [path]
    return paths


# =============================================================================
# The final schema and the answer keys
# =============================================================================


def test_all_ub04_claims_found():
    cfg = load_config(REPO_ROOT / "config.toml")
    scanned = cfg["scanned"]["n_ub04_dev"] + cfg["scanned"]["n_ub04_eval"]
    assert len(UB04_IDS) == cfg["dataset"]["n_ub04"] + scanned
    assert len(dev_ub04_claim_ids()) == 40


def test_the_schema_holds_exactly_the_approved_fields():
    assert _fields_of(Ub04Claim) == V1_FIELDS


@pytest.mark.parametrize("claim_id", UB04_IDS)
def test_every_ub04_answer_key_fits_the_schema(claim_id):
    try:
        load_ub04_answer_key(claim_id)
    except ValidationError as error:  # names the fields only: no value of the key is shown
        pytest.fail(f"{claim_id}: " + "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['type']}" for e in error.errors()))


@pytest.mark.parametrize("claim_id", dev_ub04_claim_ids())
def test_a_dev_answer_key_keeps_every_value(claim_id):
    ours = flatten(load_ub04_answer_key(claim_id).model_dump())
    original = flatten(json.loads((GROUND_TRUTH_DIR / f"{claim_id}.json").read_text())["fields"])
    for path, value in ours.items():
        assert path in original, f"{path} is not in the answer key"
        assert original[path] == value, f"{path}: answer key {original[path]!r}, schema {value!r}"


def test_the_dev_answer_keys_hold_every_v1_field_and_nothing_else():
    fields = {re.sub(r"\[\d+\]", "[]", path)
              for claim_id in dev_ub04_claim_ids() for path in flatten(load_ub04_answer_key(claim_id).model_dump())}
    # a box blank as a whole is one path: None (no procedure, no operating physician) or [] (no value codes)
    blank_as_a_whole = {"principal_procedure", "operating_provider",
                        "value_codes", "other_diagnoses", "other_procedures", "other_providers"}
    assert fields == set(V1_FIELDS) | blank_as_a_whole


def test_every_field_is_required():
    models = [m for m in _Base.__subclasses__() if m.__module__ == schema_ub04.__name__]
    assert Ub04Claim in models and StatementPeriod in models
    for model in models:
        for name, field in model.model_fields.items():
            assert field.is_required(), f"{model.__name__}.{name} has a default"


def test_the_statement_period_keeps_the_answer_keys_name_from():
    period = StatementPeriod.model_validate({"from": "2026-09-09", "through": "2026-09-10"})
    assert period.from_ == "2026-09-09"
    assert period.model_dump() == {"from": "2026-09-09", "through": "2026-09-10"}
    assert StatementPeriod(from_="2026-01-02", through=None).model_dump() == {"from": "2026-01-02", "through": None}


def test_a_blank_box_written_as_an_empty_string_becomes_none():
    period = StatementPeriod.model_validate({"from": "", "through": "2026-09-10"})
    assert period.from_ is None


def test_a_cms1500_answer_key_is_refused():
    with pytest.raises(ValueError, match="not a UB-04"):
        load_ub04_answer_key("claim_0170")


# =============================================================================
# The raw schemas: what the API receives, one per call
# =============================================================================

RAW_MODELS = [RawUb04Header, RawUb04Lines]


@pytest.mark.parametrize("model", RAW_MODELS, ids=lambda m: m.__name__)
def test_a_raw_schema_has_no_union_and_no_optional_field(model):
    unions, optionals = limited_fields(api_schema(model))
    assert unions == [] and optionals == []


@pytest.mark.parametrize("model", RAW_MODELS, ids=lambda m: m.__name__)
def test_a_raw_schema_is_flat(model):
    """No $ref and no object except the items of a list: the shape the API compiles (raw_schema_ub04.py)."""
    schema = api_schema(model)
    assert "$defs" not in schema
    assert flat_shape_problems(schema) == []


@pytest.mark.parametrize("model", RAW_MODELS, ids=lambda m: m.__name__)
def test_the_api_schema_is_the_sdks_with_each_list_item_written_in_place(model):
    ours, sdk = api_schema(model), transform_schema(model)
    assert {k: v for k, v in ours.items() if k != "properties"} == {
        k: v for k, v in sdk.items() if k not in ("properties", "$defs")
    }
    for name, field in sdk["properties"].items():
        if field.get("type") == "array":
            item = sdk["$defs"][field["items"]["$ref"].removeprefix("#/$defs/")]
            assert ours["properties"][name] == {**field, "items": item}, name
        else:
            assert ours["properties"][name] == field, name


@pytest.mark.parametrize("model", RAW_MODELS, ids=lambda m: m.__name__)
def test_every_raw_value_is_text_and_says_where_it_is_printed(model):
    """Copied as printed: plain text everywhere, "" for a blank box, never null or a number. The
    descriptions are the box-by-box instructions to the LLM model."""
    for where, obj in objects_in(api_schema(model)):
        assert obj["additionalProperties"] is False, where
        assert obj.get("description"), f"{where} has no description"
        for name, field in obj["properties"].items():
            assert field.get("description"), f"{where}{name} has no description"
            if where == "<root>" and field.get("type") == "array":
                assert field["items"]["type"] == "object", name
            else:
                assert field.get("type") == "string", f"{where}{name}: {field}"


def test_the_two_calls_ask_for_different_values():
    assert not set(RawUb04Header.model_fields) & set(RawUb04Lines.model_fields)


# Every form locator of the approved v1 field list, as the descriptions name it.
V1_FORM_LOCATORS = [
    "FL1 ", "FL3a", "FL3b", "FL4 ", "FL5 ", "FL6 ", "FL8b", "FL9a", "FL9b", "FL9c", "FL9d", "FL10", "FL11",
    "FL12", "FL13", "FL14", "FL15", "FL16", "FL17", "FL39", "FL42", "FL44", "FL45", "FL46", "FL47", "FL48",
    "FL50", "FL51", "FL54", "FL56", "FL58", "FL59", "FL60", "FL61", "FL62", "FL67", "FL69", "FL71", "FL74",
    "FL76", "FL77", "FL78",
]


@pytest.mark.parametrize("locator", V1_FORM_LOCATORS)
def test_every_approved_form_locator_is_asked_for(locator):
    sent = json.dumps([api_schema(m) for m in RAW_MODELS])
    assert locator in sent


def _blank(obj: dict) -> dict:
    """A value for one object of an API schema with every box blank: "" for text, [] for a list."""
    return {name: [] if field.get("type") == "array" else "" for name, field in obj["properties"].items()}


@pytest.mark.parametrize("model", RAW_MODELS, ids=lambda m: m.__name__)
def test_a_blank_claim_fits_and_an_invented_field_does_not(model):
    schema = api_schema(model)
    claim = _blank(schema)
    model.model_validate(claim)
    claim["invented_field"] = ""
    with pytest.raises(ValidationError, match="Extra inputs"):
        model.model_validate(claim)
    del claim["invented_field"]
    first_list = next(name for name, f in schema["properties"].items() if f.get("type") == "array")
    item = _blank(schema["properties"][first_list]["items"])
    claim[first_list] = [item]
    model.model_validate(claim)
    item["invented_field"] = ""
    with pytest.raises(ValidationError, match="Extra inputs"):
        model.model_validate(claim)
