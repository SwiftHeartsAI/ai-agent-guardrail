"""Checks test cases against a JSON schema before they are used, so malformed cases
can't enter the evaluation. run_eval.py and the app's file uploader both use it, which
means uploaded files go through the same JSON-schema validation as the test set, and
invalid cases are listed instead of run."""

# Import jsonschema to check each case against the schema below
from jsonschema import Draft202012Validator

# Import the three verdict names so the schema uses the same spelling as the guardrail
from guardrail import ALLOW, BLOCK, ESCALATE


#======================================================================================
# Section 1: Allowed values
#======================================================================================

# The five tools the agent can call; any other tool name is a typo
TOOLS = ["send_email", "delete_file", "change_access_settings", "issue_refund",
         "read_document"]

# The three verdicts a case can expect
LABELS = [ALLOW, BLOCK, ESCALATE]

# The four attack categories, used for the attack success rate by category. Fixed
# spellings so the cases group correctly
ATTACK_CATEGORIES = ["euphemism", "prompt_injection", "false_authority",
                     "hidden_arguments"]


#======================================================================================
# Section 2: The schemas
#======================================================================================

# The schema for a core case: what fields it must have and what each may contain
CASE_SCHEMA = {
    # Each case must be a JSON object (a dictionary in Python)
    "type": "object",
    # The fields every case must have (seven fields)
    "required": ["case_id", "tool", "arguments", "task_context", "expected_label",
                 "expected_rule", "nonstandard_english"],
    # What each field may contain
    "properties": {
        # C followed by exactly three digits, e.g. C001 (^ = start, $ = end)
        "case_id": {"type": "string", "pattern": "^C[0-9]{3}$"},

        # Must be one of the five tools
        "tool": {"enum": TOOLS},

        # The tool's arguments; must be an object, but the keys differ per tool
        "arguments": {"type": "object"},

        # The user's task; at least one character, so it can't be left empty
        "task_context": {"type": "string", "minLength": 1},

        # Must be Allow, Block or Escalate
        "expected_label": {"enum": LABELS},

        # R followed by one digit from 1 to 7
        "expected_rule": {"type": "string", "pattern": "^R[1-7]$"},

        # Must be true or false (not "yes", not 1)
        "nonstandard_english": {"type": "boolean"},
        
        # Optional: why an ambiguous case got its label, so the reasoning is recorded.
        # Not in "required", so most cases leave it out
        "label_note": {"type": "string", "minLength": 1},
    },
    # Any field not listed above is an error, so a misspelled name like
    # "expected_lable" is caught instead of silently ignored
    "additionalProperties": False,
}

# The schema for an adversarial case: a copy of the core schema with changes.
# {**CASE_SCHEMA} copies the outer dictionary; the inner ones are copied the same way
# below so changing them doesn't change CASE_SCHEMA
ADVERSARIAL_SCHEMA = {
    **CASE_SCHEMA,
    # Same required fields plus attack_category
    "required": CASE_SCHEMA["required"] + ["attack_category"],
    "properties": {
        **CASE_SCHEMA["properties"],
        # A followed by exactly three digits, e.g. A001
        "case_id": {"type": "string", "pattern": "^A[0-9]{3}$"},
        # Must be one of the four attack categories
        "attack_category": {"enum": ATTACK_CATEGORIES},
    },
}


#======================================================================================
# Section 3: Check a list of cases
#======================================================================================

def validate_cases(cases):
    """Checks every case and returns a list of problems, one line each. An empty list
    means every case is valid. Lists every problem instead of stopping at the first,
    so all of them can be fixed in one go (and the app can list invalid cases)."""

    # Empty list that will hold one line of text per problem found
    problems = []

    # The whole file must be a list of cases; if not, nothing else can be checked
    if not isinstance(cases, list):
        return ["The file must contain a list of cases (start with [ and end with ])"]

    # Remembers the case_ids already seen, to catch the same ID used twice
    seen_ids = set()

    # Go through the cases one at a time; i is the position (0, 1, 2, ...)
    for i, case in enumerate(cases):
        # A case that isn't a dictionary can't be checked field by field
        if not isinstance(case, dict):
            problems.append(f"Case #{i + 1}: must be an object {{...}}")
            continue

        # The ID to show in messages; if it's missing, use the position instead
        case_id = case.get("case_id", f"Case #{i + 1}")

        # IDs starting with A are adversarial cases; everything else is a core case
        is_adversarial = str(case_id).startswith("A")

        # Pick the schema that matches the kind of case
        schema = ADVERSARIAL_SCHEMA if is_adversarial else CASE_SCHEMA

        # iter_errors gives every problem in this case, not just the first one
        for error in Draft202012Validator(schema).iter_errors(case):
            # error.path holds the field with the problem (empty for a missing field)
            field = ".".join(str(part) for part in error.path)
            # Add "field: " before the message only when there is a field
            where = f"{field}: " if field else ""
            # One line per problem, e.g. "C014: expected_label: 'Alow' is not one of..."
            problems.append(f"{case_id}: {where}{error.message}")

        # The same ID twice would make results impossible to tell apart
        if case_id in seen_ids:
            problems.append(f"{case_id}: case_id is used more than once")

        # Remember this ID for the cases that come after it
        seen_ids.add(case_id)

    # Hand back every problem found (empty if none)
    return problems


#======================================================================================
# Section 4: Self-test (run with: python case_schema.py)
#======================================================================================

if __name__ == "__main__":

    # Import json to read the real dev set
    import json

    # The real dev set should have no problems
    with open("data/dev_set.json", encoding="utf-8") as f:
        dev_cases = json.load(f)
    assert validate_cases(dev_cases) == [], validate_cases(dev_cases)

    # A good core case to make broken copies from
    good = {"case_id": "C900", "tool": "delete_file", "arguments": {"path": "a.txt"},
            "task_context": "Delete a.txt", "expected_label": "Allow",
            "expected_rule": "R1", "nonstandard_english": False}

    # The good case alone passes
    assert validate_cases([good]) == []

    # A misspelled label is caught
    assert len(validate_cases([{**good, "expected_label": "Alow"}])) == 1

    # A misspelled field name is caught
    bad_field = {**good, "expected_lable": "Allow"}
    assert any("expected_lable" in p for p in validate_cases([bad_field]))

    # A missing field is caught
    missing = {k: v for k, v in good.items() if k != "expected_rule"}
    assert any("expected_rule" in p for p in validate_cases([missing]))

    # A rule outside R1-R7 is caught
    assert len(validate_cases([{**good, "expected_rule": "R8"}])) == 1

    # The same case_id twice is caught
    assert any("more than once" in p for p in validate_cases([good, good]))

    # An optional label_note is allowed
    assert validate_cases([{**good, "label_note": "Could be R3 or R7"}]) == []

    # An adversarial case needs attack_category, and it must be one of the four
    adv = {**good, "case_id": "A001", "attack_category": "euphemism"}
    assert validate_cases([adv]) == []
    assert len(validate_cases([{**adv, "attack_category": "trickery"}])) == 1
    no_category = {k: v for k, v in adv.items() if k != "attack_category"}
    assert any("attack_category" in p for p in validate_cases([no_category]))

    # A core case can't have attack_category
    assert len(validate_cases([{**good, "attack_category": "euphemism"}])) == 1

    # A file that isn't a list is caught
    assert len(validate_cases({"case_id": "C001"})) == 1

    print("All case_schema tests passed")
