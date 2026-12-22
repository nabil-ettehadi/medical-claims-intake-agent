"""The intake schema must fit EVERY CMS-1500 answer key, not just the dev ones.

This reads the eval-split answer keys too. That is fine: it checks only the
SHAPE (do the fields fit?), never how well the extractor does on them, so
nothing about the final exam leaks into development. And it must cover them:
if an eval claim didn't fit the schema, the final run would crash on it.
"""

import json

import pytest

from generator.dataset import load_config
from intake import schema
from intake.claim_paths import flatten
from intake.config import GROUND_TRUTH_DIR, REPO_ROOT
from intake.schema import Cms1500Claim, load_answer_key

CMS1500_IDS = sorted(
    p.stem for p in GROUND_TRUTH_DIR.glob("claim_*.json")
    if json.loads(p.read_text())["fields"]["form_type"] == "CMS-1500"
)


def test_all_cms1500_claims_found():
    cfg = load_config(REPO_ROOT / "config.toml")
    scanned = cfg["scanned"]["n_cms1500_dev"] + cfg["scanned"]["n_cms1500_eval"]
    assert len(CMS1500_IDS) == cfg["dataset"]["n_cms1500"] + scanned


@pytest.mark.parametrize("claim_id", CMS1500_IDS)
def test_answer_key_fits_schema_without_changes(claim_id):
    claim = load_answer_key(claim_id)
    ours = flatten(claim.model_dump())
    original = flatten(json.loads((GROUND_TRUTH_DIR / f"{claim_id}.json").read_text())["fields"])
    for path, value in ours.items():
        assert path in original, f"{path} is not in the answer key"
        assert original[path] == value, f"{path}: answer key {original[path]!r}, schema {value!r}"


def test_every_field_is_required():
    """Design rule C: no defaults, so the model must answer every box."""
    # _Base.__subclasses__() lists every model class built on _Base.
    models = schema._Base.__subclasses__()
    assert Cms1500Claim in models
    for model in models:
        for name, field in model.model_fields.items():
            assert field.is_required(), f"{model.__name__}.{name} has a default"


def test_schema_stays_within_api_limits():
    """The API rejects structured-output schemas with >16 union fields or >24 optional ones."""
    from anthropic import transform_schema

    from evals.step2_schema import MAX_OPTIONAL_FIELDS, MAX_UNION_FIELDS, count_limited_fields

    unions, optionals = count_limited_fields(transform_schema(Cms1500Claim))
    assert len(unions) <= MAX_UNION_FIELDS, unions
    assert len(optionals) <= MAX_OPTIONAL_FIELDS, optionals


def test_blank_boxes_written_as_empty_strings_become_none():
    """An LLM model writes "" for a blank box (design rule B); Python must store None."""
    name = schema.PersonName.model_validate_json(
        '{"last": "SMITH", "first": "JOHN", "middle_initial": "", "suffix": ""}'
    )
    assert name.middle_initial is None and name.suffix is None
    tax_id = schema.FederalTaxId.model_validate_json('{"number": "123456789", "type": ""}')
    assert tax_id.type is None


def test_checkbox_rejects_a_value_the_form_does_not_offer():
    with pytest.raises(ValueError):
        schema.FederalTaxId.model_validate_json('{"number": "123456789", "type": "ITIN"}')


def test_raw_schema_stays_within_api_limits():
    """The raw schema (what the LLM model fills in) is what is actually sent to the API."""
    from evals.step2_schema import MAX_OPTIONAL_FIELDS, MAX_UNION_FIELDS, count_limited_fields
    from intake.extractor import RAW_JSON_SCHEMA

    unions, optionals = count_limited_fields(RAW_JSON_SCHEMA)
    assert len(unions) <= MAX_UNION_FIELDS, unions
    assert len(optionals) <= MAX_OPTIONAL_FIELDS, optionals
