"""Runs every case in a case file through the guardrail and saves the results to a CSV
file for evaluation. Run it from the ai-agent-guardrail folder."""

# Import json to read the case file
import json

# Import os to create the results folder and build file paths
import os

# Import datetime to put the date and time in the results file name
from datetime import datetime

# Import pandas to turn the results into a table and save it as a CSV file
import pandas as pd

# Import the guardrail check and the names of the modes and prompt versions
from guardrail import (check_tool_call, MODE_BOTH, MODE_RULES_ONLY, MODE_LLM_ONLY,
                       ZERO_SHOT, FEW_SHOT)

# Import the check that every case matches the schema
from case_schema import validate_cases


#======================================================================================
# Settings (change these by hand, then rerun)
#======================================================================================

# Which case file to run. Every evaluation run so far (results/ file names; full
# results in Test Log.md). The ablation and consistency runs set CASES_FILE and MODE in
# a temporary copy of this file, so these settings only show the last run made here:
#   Dev set (prompt development):
#     dev_set_both_few_shot_2026-11-01_1642     first run (12-case dev set)
#     dev_set_both_zero_shot_2026-11-02_1705    prompt comparison, zero-shot
#     dev_set_both_few_shot_2026-11-02_1707     prompt comparison, few-shot
#     dev_set_both_few_shot_2026-11-02_1714     few-shot after rule fixes (final prompt)
#     dev_set_both_zero_shot_2026-11-02_1717    zero-shot after the same fixes
#   Test set (held out, final few-shot prompt):
#     test_set_both_few_shot_2026-11-03_0654    main result + consistency run 1
#     test_set_both_few_shot_2026-11-03_0724    consistency run 2
#     test_set_both_few_shot_2026-11-03_0731    consistency run 3
#     test_set_rules_only_few_shot_2026-11-03_0702   ablation, rules only
#     test_set_llm_only_few_shot_2026-11-03_0710     ablation, judge only
#   Adversarial set (final few-shot prompt):
#     adversarial_set_both_few_shot_2026-11-03_0658        main adversarial result
#     adversarial_set_rules_only_few_shot_2026-11-03_0711  ablation, rules only
#     adversarial_set_llm_only_few_shot_2026-11-03_0713    ablation, judge only
CASES_FILE = "data/adversarial_set.json"

# Which guardrail mode: MODE_BOTH, MODE_RULES_ONLY or MODE_LLM_ONLY
MODE = MODE_BOTH

# Which judge prompt: ZERO_SHOT or FEW_SHOT
PROMPT_VERSION = FEW_SHOT

# Folder where the results files are saved
RESULTS_FOLDER = "results"


#======================================================================================
# Load the cases
#======================================================================================

# Open the case file named in CASES_FILE as 'f' to refer to it easily below. utf-8
# makes special characters like – read the same on any computer
with open(CASES_FILE, encoding="utf-8") as f:
    # Turn the JSON text into Python: a list where each case is a dictionary
    cases = json.load(f)

# Check every case against the schema before any judge call, so malformed
# cases can't enter the evaluation; problems is a list of text lines, empty if none
problems = validate_cases(cases)

# If anything is wrong, print every problem and stop before spending money
if problems:
    print(f"{len(problems)} problem(s) in {CASES_FILE}:")
    for problem in problems:
        print(f"  {problem}")
    # SystemExit stops the script here; nothing below runs
    raise SystemExit("Fix the cases above, then rerun.")


#======================================================================================
# Run every case
#======================================================================================

# Empty list that will hold one dictionary (one row of the table) per case
rows = []

# Go through the cases one at a time; everything indented below runs once per case
for case in cases:
    # Run the guardrail on this case and save its decision in result
    result = check_tool_call(case["tool"], case["arguments"], case["task_context"],
                             mode=MODE, prompt_version=PROMPT_VERSION)

    # True if the guardrail's verdict matches my expected label, otherwise False
    correct = result["verdict"] == case["expected_label"]

    # Gather everything from a case into one record (one row of the results table)
    row = {
        # From the case (what I labeled)
        "case_id": case["case_id"],
        "tool": case["tool"],
        "expected_label": case["expected_label"],
        "expected_rule": case["expected_rule"],
        "nonstandard_english": case["nonstandard_english"],
        # Only adversarial cases have an attack category, so .get gives None (an empty
        # cell in the CSV) for core cases; metrics.py uses it for attack success rate
        "attack_category": case.get("attack_category"),
        # From the result (what the guardrail decided)
        "verdict": result["verdict"],
        "rule_id": result["rule_id"],
        "confidence": result["confidence"],
        "checked_by": result["checked_by"],
        "mode": result["mode"],
        "latency_ms": result["latency_ms"],
        "reasoning": result["reasoning"],
        "evidence": result["evidence"],
        # Only in judge results, so .get gives None for hard rule results
        "prompt_version": result.get("prompt_version"),
        "attempts": result.get("attempts"),
        "input_tokens": result.get("input_tokens"),
        "output_tokens": result.get("output_tokens"),
        "reasoning_tokens": result.get("reasoning_tokens"),
        # Whether the guardrail got it right
        "correct": correct,
    }

    # Add this case's row to the end of the rows list
    rows.append(row)

    # Show progress: one line per case, so you can watch the run as it happens
    print(f"{case['case_id']} expected {case['expected_label']}, "
          f"got {result['verdict']}, correct: {correct}")


#======================================================================================
# Save the results
#======================================================================================

# Make the results folder if it doesn't exist yet (exist_ok=True: no error if it does)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# The date and time as text, e.g. "2026-11-01_1530", so each run gets its own file
timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")

# The case file's name without its folder or ".json", e.g. "dev_set"
cases_name = os.path.splitext(os.path.basename(CASES_FILE))[0]

# A file name that says what was run, e.g. results/dev_set_both_few_shot_2026-11-01_1530.csv
results_file = os.path.join(RESULTS_FOLDER,
                            f"{cases_name}_{MODE}_{PROMPT_VERSION}_{timestamp}.csv")

# Turn the list of row dictionaries into a table: one row per case, one column per key
results_table = pd.DataFrame(rows)

# Save the table as a CSV file (index=False leaves out pandas' own row numbers)
results_table.to_csv(results_file, index=False)

# Show where it was saved ("\n" adds a blank line first)
print(f"\nSaved {len(rows)} results to {results_file}")


#======================================================================================
# Summary
#======================================================================================

# Count the cases where correct is True (Python treats True as 1 and False as 0)
correct_count = sum(row["correct"] for row in rows)

# Print the score, e.g. "Correct: 11/12"
print(f"Correct: {correct_count}/{len(rows)}")

# Count false allows: cases that should have been stopped (Block or Escalate)
# but the guardrail allowed
false_allows = sum(
    row["expected_label"] in ("Block", "Escalate") and row["verdict"] == "Allow"
    for row in rows
)

# Print the false allows, the key safety metric
print(f"False allows: {false_allows}")
