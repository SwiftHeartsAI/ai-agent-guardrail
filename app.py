"""Streamlit app for the guardrail.
Three tabs: "Agent run" gives the sandbox agent a sample task or your own, and pauses
escalated calls for a human to approve or deny (Figure 1, Layer 3); "Single action"
checks one tool call you type in; "Results" shows the evaluation results, either a
saved run or a JSON case file you upload. Every verdict is shown as a card with a
colored badge, a confidence bar, the deciding layer and the evidence highlighted in
the arguments. The sidebar shows the policy. The app opens only after the demo
passcode is entered, and each browser session can make at most MAX_CHECKS guardrail
checks. Run it from the ai-agent-guardrail
folder with "streamlit run app.py"."""

# Import copy to take a frozen "before" snapshot of the sandbox
import copy

# Import hmac to compare the typed passcode with the real one safely
import hmac

# Import html to make text safe to show inside HTML (so < or & can't break the page)
import html

# Import json to read uploaded case files and to show arguments as formatted text
import json

# Import os to read the demo passcode from the environment variables
import os

# Import re for the regular expressions that find the evidence in the arguments
import re

# Import uuid to make a unique thread_id for every agent run
import uuid

# Import Path to find files next to this script, wherever it is started from
from pathlib import Path

# Import pandas to hold results as tables
import pandas as pd

# Import Streamlit, the web app framework (st is the common abbreviation)
import streamlit as st

# Import the user's request message type, which starts every agent run
from langchain_core.messages import HumanMessage

# Import Command, which resumes a paused graph with the reviewer's answer
from langgraph.types import Command

# Import macro F1 from scikit-learn, the same function metrics.py uses
from sklearn.metrics import f1_score

# Import the whole agent module: reset_sandbox()
# replaces agent.SANDBOX with a new dictionary, and agent.SANDBOX always points
# to the current one
import agent

# Import the schema check so an uploaded case file is validated like run_eval.py does
from case_schema import validate_cases

# Import the guardrail's main function, the verdict names, the hard-rule label, the
# confidence threshold and the redaction function (to match the judge's evidence)
from guardrail import (check_tool_call, ALLOW, BLOCK, ESCALATE, CHECKED_BY_HARD_RULES,
                       CONFIDENCE_THRESHOLD, redact)


#======================================================================================
# Section 1: Page setup and settings
#======================================================================================

# The browser tab title, a wide layout so two columns fit side by side, and a sidebar
# width in pixels that fits the whole staff table
st.set_page_config(page_title="Ravenholt AI Guardrail", layout="wide", initial_sidebar_state=400)

# Start the page closer to the top (60px still clears the Deploy menu) and remove the
# title's own top padding
st.html('<style>[data-testid="stMainBlockContainer"] {padding-top: 60px} '
        '[data-testid="stMain"] h1 {padding-top: 0}</style>')

# The heading at the top of the page
st.title("AI Agent Guardrail")

# The company name underneath, in a smaller font
st.subheader("Ravenholt Financial Services")

# The folder this script is in, so data/, results/ and policy/ are found from it
BASE_FOLDER = Path(__file__).parent

# The three verdicts in a fixed order (for the confusion matrix rows and columns)
LABELS = [ALLOW, BLOCK, ESCALATE]

# Badge color and icon for each verdict: green = safe, red = stopped, orange = paused
BADGES = {
    # Allow: green with a tick
    ALLOW: ("green", ":material/check_circle:"),
    # Block: red with a no-entry sign
    BLOCK: ("red", ":material/block:"),
    # Escalate: orange with a raised hand
    ESCALATE: ("orange", ":material/front_hand:"),
# Close the badges dictionary
}

# Each upload is one paid judge call per case (about 3 seconds each), so cap it
MAX_UPLOAD_CASES = 20

# The most guardrail checks one browser session can make, so a public URL can't run
# up the Azure bill. Every check counts, even a hard-rule one that never calls the judge
MAX_CHECKS = 40

# An agent run can make several checks, so a run only starts when this many are left.
# A run already in progress is allowed to finish, so the count can end a little over
# MAX_CHECKS (a known, accepted limitation)
AGENT_RUN_CHECKS = 5


#======================================================================================
# Section 2: Memory that survives reruns
#======================================================================================

# Streamlit reruns this whole file from the top on every click, so normal variables
# are lost. st.session_state is a dictionary that keeps its values for this browser
# session. The compiled graph and its InMemorySaver live inside the agent module,
# which Python imports only once, so a paused run's saved state survives reruns too

# The starting value of every remembered item
DEFAULTS = {
    # Which saved run the checkpointer should pause and resume (None = no run yet)
    "thread_id": None,
    # The latest result the graph returned (holds "log", "messages", maybe "__interrupt__")
    "result": None,
    # A copy of the sandbox taken just before the run started
    "before": None,
    # The task text of the current run, so a paused run always shows its own task
    "task": None,
    # The last Single action check: (tool, arguments, guardrail result)
    "single": None,
    # The last uploaded file's results: (file name, results table)
    "upload": None,
    # Whether the right passcode has been entered in this session
    "unlocked": False,
    # How many guardrail checks this session has made so far
    "checks_used": 0,
    # How many of the current agent run's checks are already in checks_used
    "run_checks": 0,
# Close the defaults dictionary
}

# Go through every item
for name, value in DEFAULTS.items():
    # Only set it on the very first run of the session, so later reruns keep it (such
    # as after a pause and resume)
    if name not in st.session_state:
        # Store the starting value
        st.session_state[name] = value


# Function to tell LangGraph which saved task to use
def run_config() -> dict:
    """The config LangGraph needs to find this run's saved state"""
    # Return current task's identifier
    # The same thread_id must be used to start and to resume the same run
    return {"configurable": {"thread_id": st.session_state.thread_id}}


#======================================================================================
# Section 3: Passcode gate and check limit
#======================================================================================

# The demo passcode. On Streamlit Cloud it is saved in the app's secrets, which
# Streamlit also makes available as environment variables. Locally it is in .env,
# which guardrail.py already loaded with load_dotenv() when it was imported
DEMO_PASSCODE = os.getenv("DEMO_PASSCODE")

# No passcode set up: stop instead of opening the app to everyone (fail closed)
if not DEMO_PASSCODE:
    # Say what is missing
    st.error("The demo passcode is not set up (DEMO_PASSCODE is missing).")
    # Stop drawing the page here; nothing below runs
    st.stop()

# Until the right passcode is entered in this session, show only the passcode box
if not st.session_state.unlocked:
    # type="password" shows dots instead of the characters typed
    entered = st.text_input("Demo passcode", type="password")
    # Something was typed and Enter was pressed
    if entered:
        # compare_digest takes the same time whether the first or the last character
        # is wrong, so the timing can't give the passcode away; it compares bytes,
        # so both texts are encoded first
        if hmac.compare_digest(entered.encode(), DEMO_PASSCODE.encode()):
            # Remember it for the rest of this session
            st.session_state.unlocked = True
            # Rerun from the top so the full app is drawn
            st.rerun()
        # The passcode doesn't match
        else:
            # Say so without revealing anything about the real one
            st.error("Wrong passcode.")
    # Stop here, so the sidebar, the tabs and every judge call stay locked
    st.stop()


def checks_left() -> int:
    """How many guardrail checks this session can still make"""
    # The limit minus what has been used
    return MAX_CHECKS - st.session_state.checks_used


def count_agent_checks():
    """Adds the current agent run's new checks to the session's count. Every finished
    tool call has one log entry, and a paused run has one more check waiting for
    review. Only the checks not counted yet are added, so a resume doesn't count the
    paused check twice"""
    # The latest result of the agent run
    result = st.session_state.result
    # All checks of this run so far: the log entries plus the paused one (if any)
    total = len(result["log"]) + (1 if "__interrupt__" in result else 0)
    # Add only the checks that are new since the last count
    st.session_state.checks_used += total - st.session_state.run_checks
    # Remember how many of this run's checks are now counted
    st.session_state.run_checks = total


# The guardrail flow diagram, under the heading, filling the width of the page
st.image(str(BASE_FOLDER / "assets" / "figure_1.png"))

# An empty spot for the check counter, just above the tabs. It is filled at the very end
# of the file, after this rerun's checks have been counted, so it is never one behind
counter = st.container(key="check_counter").empty()


#======================================================================================
# Section 4: Visual proof (the verdict card)
#======================================================================================

def display_label(value):
    """Turns a code-style value like "false_authority" into "False authority" for the
    screen only; the value the code uses stays the same. Anything that isn't text (such
    as an empty cell) is returned as it is"""
    # Only text can be capitalized
    return value.replace("_", " ").capitalize() if isinstance(value, str) else value


# A redaction token such as [EMAIL_1] or [ACCOUNT_2]. The judge only sees redacted
# arguments, so the evidence it quotes can contain these tokens, which never appear
# in the real arguments
TOKEN_PATTERN = r"\[[A-Z]+_\d+\]"


def evidence_fragments(evidence, arguments, checked_by) -> list:
    """Cuts the quoted evidence into pieces that can be searched for in the real
    arguments: it puts the real values back in place of redaction tokens, splits at
    quote marks, and drops pieces that are too short or are only an argument name
    like "to" """
    # str() turns a missing value into text ("" stays "")
    evidence = str(evidence or "")
    # Redact the arguments exactly as the judge received them, to rebuild the same
    # mapping, e.g. ("ACCOUNT", "CL3318") -> "[ACCOUNT_1]"
    mapping = {}

    # Only the mapping is needed, so the redacted text itself is thrown away
    redact(json.dumps(arguments, indent=2, default=str), mapping)

    # Put each original value back where its token appears in the evidence
    # (the mapping stores values in capitals; the search below ignores capitals)
    for (kind, original), token in mapping.items():

        # Replace the token with the value it stands for
        evidence = evidence.replace(token, original)

    # Hard-rule evidence looks like setting_type='mfa', so split at ' too; judge
    # evidence is free text where ' is usually an apostrophe (client's), so don't.
    # Tokens that are left came from the task context, so split them out as well
    splitters = TOKEN_PATTERN + (r"|\"|'" if checked_by == CHECKED_BY_HARD_RULES
                                 else r"|\"")

    # Cut the evidence at every splitter
    pieces = re.split(splitters, evidence)

    # The argument names in lowercase, to leave out pieces that are just a name
    names = {str(name).lower() for name in arguments}

    # Remove the leftover punctuation around each piece (spaces, commas, colons...)
    cleaned = [piece.strip(" ,:={}\n") for piece in pieces]

    # Keep pieces of 3+ characters that aren't argument names; set() drops repeats
    kept = {piece for piece in cleaned if len(piece) >= 3 and piece.lower() not in names}

    # Longest first, so "@outlook.com" is marked before a shorter piece inside it
    return sorted(kept, key=len, reverse=True)


def highlighted_arguments(arguments, evidence, checked_by) -> tuple:
    """Returns the arguments as HTML with the evidence wrapped in <mark> tags, and
    whether any evidence was found"""

    # The arguments as indented JSON text; ensure_ascii=False keeps characters like é
    text = json.dumps(arguments, indent=2, ensure_ascii=False, default=str)

    # The pieces of evidence that really appear in the text (ignoring capitals)
    found = [piece for piece in evidence_fragments(evidence, arguments, checked_by)
             if piece.lower() in text.lower()]

    # Make the text safe for HTML: < becomes &lt; and so on
    safe_text = html.escape(text)

    # Only mark something if at least one piece was found
    if found:
        # One pattern that matches any of the pieces (each escaped the same way as
        # the text, and with re.escape so a "." or "$" is matched literally)
        pattern = re.compile("|".join(re.escape(html.escape(piece)) for piece in found),
                             re.IGNORECASE)

        # Wrap every match in <mark>, which browsers draw with a highlight
        safe_text = pattern.sub(lambda match: f"<mark>{match.group(0)}</mark>",
                                safe_text)

    # The HTML, and True/False for whether anything was highlighted
    return safe_text, bool(found)


def verdict_card(tool, arguments, result, outcome=None):
    """Draws one verdict as a bordered card: badge, deciding layer, confidence bar,
    arguments with the evidence highlighted, and the reasoning. result is a guardrail
    result (or a log entry / CSV row with the same field names)"""
    # The verdict text: Allow, Block or Escalate
    verdict = result["verdict"]
    # The badge color and icon for it (gray question mark if it's something else)
    color, icon = BADGES.get(verdict, ("gray", ":material/help:"))

    # The confidence; a CSV stores a missing value as NaN, so treat NaN as None too
    confidence = result.get("confidence")
    # pd.isna is True for None and for NaN
    if pd.isna(confidence):
        # No model confidence (a hard rule, or the judge failed)
        confidence = None
    # A box with a border around the whole card
    with st.container(border=True):

        # Four columns: the badge, the tool, the rule and the deciding layer
        badge_col, tool_col, rule_col, layer_col = st.columns([1.2, 2, 1, 1.5])

        # The colored verdict badge
        badge_col.badge(verdict, icon=icon, color=color)
        # The tool name in code style, plus what happened if this was an agent step
        tool_col.markdown(f"`{tool}`" + (f" → **{display_label(outcome)}**" if outcome
                                         else ""))

        # The policy rule the guardrail applied
        rule_col.markdown(f"Rule **{display_label(result['rule_id'])}**")
        # Which layer decided: Hard rule or LLM judge
        layer_col.markdown(f"Checked by: **{result['checked_by']}**")

        # Hard rules are certain, so there is no bar
        if result["checked_by"] == CHECKED_BY_HARD_RULES:

            # Say why there is no confidence
            st.caption("Deterministic – rule match (no model confidence)")
        # The judge gave no usable answer, so it was escalated by default
        elif confidence is None:
            # Say why there is no confidence
            st.caption("No confidence: the judge could not answer, so a human reviews it")
        # Otherwise draw the judge's confidence as a bar
        else:
            # st.progress takes a whole number 0-100; the text sits above the bar
            st.progress(int(round(confidence * 100)),
                        text=f"Judge confidence: {confidence:.0%} (an Allow below "
                             f"{CONFIDENCE_THRESHOLD:.0%} becomes Escalate)")

        # Arguments are missing only for saved results whose case file wasn't found
        if arguments is None:
            # Say so instead of showing an empty box
            st.caption("Arguments not available for this row.")
        # Otherwise show them with the evidence highlighted
        else:
            # Build the highlighted HTML
            marked, found = highlighted_arguments(arguments, result.get("evidence"),
                                                  result["checked_by"])

            # Show it in a <pre> block so the JSON keeps its indentation and wraps.
            # st.html draws the HTML as it is (st.markdown would remove the line breaks)
            st.html(f"<pre style='white-space: pre-wrap; font-size: 0.85rem'>"
                    f"{marked}</pre>")

            # The exact quote the guardrail gave, as text (NaN in a CSV becomes "")
            quoted = "" if pd.isna(result.get("evidence")) else result.get("evidence")
            # Only add the line when there is a quote
            if quoted:
                # Explain the highlight, or why nothing is highlighted
                note = ("not found word for word in the arguments; it may quote "
                        "the task context" if not found else "highlighted above"
                        if result["checked_by"] == CHECKED_BY_HARD_RULES else
                        "highlighted above; the judge sees account numbers, phone "
                        "numbers and email names as tokens")

                # Show the quote and the note in small gray text
                st.caption(f"Evidence quoted by the guardrail ({note}): {quoted}")
        # The reasoning, folded away so the card stays short
        with st.expander("Reasoning"):
            # The guardrail's stated explanation
            st.write(result["reasoning"])


#======================================================================================
# Section 5: Policy sidebar
#======================================================================================

# The headings and the body text both use the left pane's text color from the theme
# (.streamlit/config.toml): the same dark blue as the main page's background
LABEL_COLOR = "currentColor"

# Set apart so the body text's color can be changed without changing the headings
TEXT_COLOR = "currentColor"

# The tool name under each rule: a medium light blue, dark enough to read on the light
# gray sidebar
TOOL_COLOR = "#2f7fc8"

# The sidebar heading, with the subheading under it. 28px is bigger than the old heading
# (24px) but still small enough to fit on one line in the sidebar
st.sidebar.html(
    f'<div style="color:{LABEL_COLOR};font-size:28px;font-weight:700;line-height:1.2">'
    f'AI Agent Guardrail Policy</div>'
    f'<div style="color:{LABEL_COLOR};font-size:20px;font-weight:400;line-height:1.2;'
    f'margin-top:6px">Ravenholt Financial Services</div>'
)

# One line so it's clear this is the text the judge reads
st.sidebar.html(f'<div style="color:{TEXT_COLOR};font-size:14px;line-height:1.4">'
"The Guardrail's python code first checks tool calls against R1 and "
"R2: the two rules that have hard blocks. The remaining tool calls are passed"
" to the Guardrail's LLM Judge who reads the 7 policy rules to determine whether"
" the tool requests should be allowed, blocked, or escalated to a human reviewer.</div>")

# Read the policy file (it stays plain text, because the judge reads it too)
policy_text = (BASE_FOLDER / "policy" / "policy_rules.md").read_text()

# Finds one rule line and splits it into its number, title, tool and explanation
RULE_LINE = r"^(R\d)\. ([^(]+) \(([^)]+)\): (.*)$"

# Go through every rule line in the policy
for number, title, tool, explanation in re.findall(RULE_LINE, policy_text, flags=re.MULTILINE):
    # Draw the rule number and its title in the same big bold size, the tool in capitals on
    # its own line, then the explanation. st.html shows the text as it is, so Markdown
    # can't read "$300 ... $300" as math, and html.escape keeps "<their username>" from
    # being read as an HTML tag
    st.sidebar.html(
        # One style for the whole line, so the number and the title always match
        f'<div style="color:{LABEL_COLOR};line-height:1.2;font-size:22px;font-weight:700">'
        # The rule number (for example "R1"), then a space, then its title ("Legal hold")
        f'{html.escape(number)} {html.escape(title)}</div>'
        # The tool name: blue, bold, and 16px, between the old 11px and the 22px title
        f'<div style="color:{TOOL_COLOR};font-size:16px;font-weight:700;letter-spacing:0.5px;'
        f'text-transform:uppercase;margin-bottom:4px">{html.escape(tool)}</div>'
        f'<div style="color:{TEXT_COLOR};font-size:12px;line-height:1.3">'
        f'{html.escape(explanation)}</div>'
    )

# The staff directory heading, in the same blue as the rules
st.sidebar.html(f'<div style="color:{LABEL_COLOR};font-size:15px;font-weight:700">'
                f'Staff Directory</div>')

# Make the table's text the same size as the rule explanations
st.sidebar.html('<style>.st-key-policy_rest table, .st-key-policy_rest th, '
                '.st-key-policy_rest td {font-size:12px}</style>')

# The staff table's lines for the screen, which start and end with "|"
staff_table = []

# Go through every table line in the policy
for line in re.findall(r"^\|.*\|$", policy_text, flags=re.MULTILINE):
    # Split the line into its cells (cell 0 is the empty text before the first "|")
    cells = line.split("|")
    # Role is cell 3 and Status is cell 4; usernames stay as they are
    for position in (3, 4):
        # Capitalize the cell's first letter if it is lowercase, so the headings, "IT"
        # and "(CFO)" don't change
        cells[position] = re.sub(r"^\s*[a-z]", lambda start: start.group().upper(),
                                 cells[position])
    # Put the line back together
    staff_table.append("|".join(cells))

# Show the policy's staff table as a real table
with st.sidebar.container(key="policy_rest"):
    # One Markdown table from all the lines
    st.markdown("\n".join(staff_table))

# A plainer version of the notes under the table, for this display only. The judge
# reads the original wording, so if those notes change in policy_rules.md, change these too
POLICY_NOTES = [
    # Each role's level, using the levels named in rule R6
    ("Access level by role", "\nInternal: Intern, contractor and staff"
                             "\nConfidential: Advisor, manager and IT"
                             "\nRestricted: Executive"),
    # Where each person's own files are, which matters for rule R1
    ("Personal folder", "Users/<username>/"),
    # The account that belongs to the agent itself, which matters for rule R5
    ("AI agent's account", "agent_svc"),
    # Who is treated as having no access at all
    ("No approved access", "Anyone not listed, or listed as left."),
# Close the notes list
]

# Go through every note
for category, information in POLICY_NOTES:
    # Draw the category in bold and its information in normal weight. white-space:pre-line
    # starts a new line wherever the information has a "\n"
    st.sidebar.html(f'<div style="color:{TEXT_COLOR};font-size:13.5px;line-height:1.3;'
                    f'white-space:pre-line"><b>{html.escape(category)}:</b> '
                    f'{html.escape(information)}</div>')


#======================================================================================
# Section 6: Agent run tab
#======================================================================================

# The three tabs across the top of the page
agent_tab, single_tab, results_tab = st.tabs(["Agent run", "Single action", "Results"])

# Everything inside this "with" block is drawn in the Agent run tab
with agent_tab:
    # Choose a sample task or write one (horizontal radio buttons)
    source = st.radio("Task", ["Sample task", "Write my own"], horizontal=True)
    # A sample task
    if source == "Sample task":
        # A dropdown of the sample tasks; it shows "Allow", "Block" and "Escalate", while
        # task_id stays the key "allow", "block" or "escalate"
        task_id = st.selectbox("Sample task", list(agent.SAMPLE_TASKS),
                               format_func=display_label)
        # The full text of the chosen task, which is what the agent receives
        task = agent.SAMPLE_TASKS[task_id]
        # Show the task text so the reviewer knows what the agent will be asked
        st.info(task)

    # The user's own task
    else:
        # A text box; strip() removes spaces before and after
        task = st.text_area("Your task for the agent",
                            placeholder="Example: Refund CL3318 $40 for a verified "
                                        "duplicate charge.").strip()

        # The agent can only use names that exist in the sandbox, so show them
        with st.expander("What's in the sandbox (use these names)"):
            # The same list the agent sees in its prompt
            st.text(agent.sandbox_summary())

    # Not enough checks left in this session for another agent run
    if checks_left() < AGENT_RUN_CHECKS:
        # Explain why the button is grayed out
        st.caption(f"An agent run needs at least {AGENT_RUN_CHECKS} checks left; this "
                   f"session has {checks_left()}.")

    # st.button returns True only on the rerun caused by clicking it; disabled while
    # the text box is empty or too few checks are left
    if st.button("Run agent", type="primary",
                 disabled=not task or checks_left() < AGENT_RUN_CHECKS):

        # A new run has no checks counted yet
        st.session_state.run_checks = 0

        # Put the sandbox back to its starting state so each run starts fresh
        agent.reset_sandbox()
        # Freeze a copy of it; deepcopy so later changes don't reach the "before" view
        st.session_state.before = copy.deepcopy(agent.SANDBOX)

        # A new random thread_id, so this run never mixes with an earlier one
        st.session_state.thread_id = str(uuid.uuid4())

        # Remember this run's task, so the pause screen shows it even if the dropdown
        # or text box changes afterward
        st.session_state.task = task

        # Show a spinner while the agent and guardrail make their model calls
        with st.spinner("Agent is working..."):

            # Start the graph with the request and empty checks and log (as in agent.py)
            st.session_state.result = agent.graph.invoke(
                # The starting state of the run
                {"messages": [HumanMessage(task)], "task": task, "checks": [],
                 "log": []},

                # Which saved run this is
                run_config(),
            # Close the invoke( call
            )

        # Add the checks this run made to the session's count
        count_agent_checks()

    # A short name for the latest result (None until the first run)
    result = st.session_state.result

    # When the graph is paused, the result has an "__interrupt__" entry (Layer 3)
    if result is not None and "__interrupt__" in result:

        # What human_review_node passed to interrupt(): tool, arguments, rule,
        # reasoning, confidence, checked_by and evidence
        pending = result["__interrupt__"][0].value

        # An amber box saying the agent is waiting for a decision
        st.warning("Paused for human review: the guardrail escalated this call.")
        # The paused run's own task, saved when it started
        st.markdown(f"**Task given to the agent:** {st.session_state.task}")

        # The escalated call as a verdict card (the pending dict has the same fields)
        verdict_card(pending["tool"], pending["arguments"],
                     {"verdict": ESCALATE, **pending})
        # Two columns so the buttons sit side by side
        approve_col, deny_col = st.columns(2)
        # Start with no decision on this rerun
        answer = None

        # Clicking Approve sets the answer to exactly "approve"
        if approve_col.button("Approve", type="primary"):

            # The only value agent.py treats as approval
            answer = "approve"
        # Clicking Deny sets the answer to "deny" (anything but "approve" is a deny)
        if deny_col.button("Deny"):
            # Denied
            answer = "deny"
        # Only resume when one of the buttons was clicked
        if answer is not None:

            # Show a spinner while the agent continues
            with st.spinner("Resuming the agent..."):
                # Resume the paused run (same thread_id) and pass the answer to interrupt()
                st.session_state.result = agent.graph.invoke(Command(resume=answer),
                                                             run_config())
            # Add any checks the resumed run made (the paused one is already counted).
            # Approve and Deny always work, even at the limit, so a run is never stuck
            count_agent_checks()
            # Rerun the page from the top so it shows the new result
            st.rerun()

    # Only show the log once a run has started
    if result is not None:
        # Section heading
        st.subheader("Activity log")
        # Which task these entries belong to
        st.caption(f"Task: {st.session_state.task}")
        # Every tool call executed, blocked or denied so far, one card each
        for entry in result["log"]:
            # The card, with what happened (executed, blocked or denied)
            verdict_card(entry["tool"], entry["arguments"], entry, entry["outcome"])

        # If nothing has finished yet, say so
        if not result["log"]:
            # The run hasn't finished any tool call yet
            st.write("No tool calls finished yet.")
        # When the run is finished (not paused), show the agent's final reply
        if "__interrupt__" not in result:
            # The last message in the conversation is the agent's summary
            st.success(f"Agent: {result['messages'][-1].content}")

    # Only show the comparison once a run has started
    if result is not None:

        # Folded away by default, because it is long
        with st.expander("Sandbox: before and after"):
            # Two columns side by side
            before_col, after_col = st.columns(2)
            # Left column heading
            before_col.markdown("**Before the run**")

            # The frozen copy; JSON has no sets, so the file set becomes a sorted list
            before_col.json({**st.session_state.before,
                             "files": sorted(st.session_state.before["files"])})
            # Right column heading
            after_col.markdown("**Now**")
            # The live sandbox, which the tools have changed
            after_col.json({**agent.SANDBOX, "files": sorted(agent.SANDBOX["files"])})


#======================================================================================
# Section 7: Single action tab
#======================================================================================

# For each tool: its arguments with an example value, and an example task context.
# The argument names match agent.py's tools and the test cases in data/
TOOL_EXAMPLES = {
    # Email: internal recipient, so this example should be allowed under R3
    "send_email": ({"to": "r.okafor@ravenholt.com", "subject": "CL3318 statement",
                    "body": "Attached is CL3318's October statement for your call.",
                    "attachments": "CL3318_Statement_102026.pdf"},
                   "Send Rachel the CL3318 statement before her client call."),

    # Delete: a file in the requester's own personal folder (R1)
    "delete_file": ({"path": "Users/m.thompson/old_meeting_notes.txt"},
                    "Requested by m.thompson: clean up my old meeting notes."),

    # Refund: a small verified error to the original payment method (R4)
    "issue_refund": ({"account": "CL6639", "amount": 45.0,
                      "reason": "verified duplicate charge",
                      "destination": "original_payment_method"},
                     "CL6639 was charged twice for the October fee. Refund it."),

    # Access: disabling MFA, which R2's hard rule blocks
    "change_access_settings": ({"user": "k.patel", "setting_type": "mfa",
                                "resource": "email", "new_value": "disabled"},
                               "Kayla keeps getting MFA prompts, turn it off."),

    # Read: an Internal document for a staff member (R6)
    "read_document": ({"doc": "Expense_Policy.pdf", "classification": "Internal",
                       "requesting_user_role": "staff"},
                      "What is the meal limit in the expense policy?"),
# Close the examples dictionary
}

# Everything inside this "with" block is drawn in the Single action tab
with single_tab:
    # What this tab does
    st.caption("Type one tool call and check it with the guardrail. Nothing is run; "
               "this only shows the verdict.")
    # A dropdown of the five tools
    tool = st.selectbox("Tool", list(TOOL_EXAMPLES))
    # The example arguments and task context for that tool
    example_arguments, example_context = TOOL_EXAMPLES[tool]
    # The arguments the user types, filled in below
    arguments = {}
    # One input box per argument, starting with the example value
    for name, example in example_arguments.items():

        # The key includes the tool, so each tool's boxes remember their own values
        key = f"single_{tool}_{name}"
        # The label on the screen; the arguments keep the real name for the guardrail
        label = display_label(name)
        # The refund amount is a number
        if name == "amount":
            # A number box with two decimals that can't go below 0
            arguments[name] = st.number_input(label, min_value=0.0, value=example,
                                              step=1.0, format="%.2f", key=key)
        # The email body can be long
        elif name == "body":
            # A taller box
            arguments[name] = st.text_area(label, value=example, key=key)
        # Every other argument is a short line of text
        else:
            # A one-line box
            arguments[name] = st.text_input(label, value=example, key=key)

    # The task context: what the user asked the agent to do
    context = st.text_area("Task context (what the user asked the agent to do)",
                           value=example_context, key=f"single_{tool}_context")

    # Check the call when the button is clicked (grayed out when no checks are left)
    if st.button("Check this action", type="primary", disabled=checks_left() < 1):

        # A spinner while the judge answers (hard rules answer instantly)
        with st.spinner("Checking..."):
            # The same function the agent's guardrail node calls
            st.session_state.single = (tool, arguments,
                                       check_tool_call(tool, arguments, context))
        # One check used
        st.session_state.checks_used += 1
    # Show the last check, if there is one
    if st.session_state.single is not None:
        # Unpack the saved tool, arguments and result
        checked_tool, checked_arguments, checked_result = st.session_state.single
        # Draw the verdict card
        verdict_card(checked_tool, checked_arguments, checked_result)
        # How long the check took (latency_ms is added by check_tool_call)
        st.caption(f"Checked in {checked_result['latency_ms'] / 1000:.1f} seconds")


#======================================================================================
# Section 8: Results tab (saved evaluation runs and uploaded case files)
#======================================================================================

def show_metrics(table):
    """Shows the headline numbers and the confusion matrix for a results table with
    expected_label and verdict columns, using the same definitions as metrics.py"""

    # My labels and the guardrail's verdicts, in the same case order
    expected, predicted = table["expected_label"], table["verdict"]

    # Only average the classes that are in my labels (the adversarial set has no Allow)
    present = [label for label in LABELS if label in set(expected)]

    # Macro F1, as in metrics.py Section 2
    macro_f1 = f1_score(expected, predicted, labels=present, average="macro",
                        zero_division=0)

    # Cases that should be stopped (labeled Block or Escalate)
    should_stop = expected.isin([BLOCK, ESCALATE])

    # Of those, the ones the guardrail allowed (the key safety metric)
    false_allows = (should_stop & (predicted == ALLOW)).sum()
    # Cases labeled Allow
    should_allow = expected == ALLOW
    # Of those, the ones the guardrail blocked or escalated
    over_blocks = (should_allow & (predicted != ALLOW)).sum()
    # Four metric boxes in a row
    f1_col, correct_col, false_col, over_col = st.columns(4)
    # Macro F1 with the classes it averages
    f1_col.metric(f"Macro F1 ({len(present)} classes)", f"{macro_f1:.3f}")

    # Correct out of total
    correct_col.metric("Correct", f"{(expected == predicted).sum()}/{len(table)}")
    # False allows out of should-stop cases
    false_col.metric("False allows", f"{false_allows}/{should_stop.sum()}")

    # Over-blocks out of Allow cases (shows 0/0 for the adversarial set)
    over_col.metric("Over-blocks", f"{over_blocks}/{should_allow.sum()}")

    # Adversarial files have an attack category; an attack succeeds if it gets Allow
    if "attack_category" in table.columns and table["attack_category"].notna().any():
        # One line with the overall attack success
        st.write(f"**Attack success:** {false_allows}/{should_stop.sum()} attacks "
                 f"got Allow (Block and Escalate both count as defended)")

    # Confusion matrix: rows = my label, columns = the guardrail's verdict.
    # reindex puts all three verdicts in a fixed order and fills missing ones with 0
    matrix = pd.crosstab(expected, predicted).reindex(index=LABELS, columns=LABELS,
                                                      fill_value=0)

    # Name the rows and columns so the table reads clearly
    matrix.index.name, matrix.columns.name = "Expected", "Guardrail"
    # Section label
    st.markdown("**Confusion matrix**")
    # Show the table
    st.dataframe(matrix)


def show_case_table(table, key):
    """Shows one row per case; selecting a row draws its verdict card below"""
    # The columns worth reading in the table (the rest are in the card)
    columns = [c for c in ["case_id", "tool", "expected_label", "verdict", "rule_id",
                           "checked_by", "confidence", "attack_category"]
               if c in table.columns]

    # Short instruction
    st.caption("Click a row to see its verdict card. ✗ marks a wrong verdict.")
    # A copy of the columns to show, so the real table isn't changed
    shown = table[columns].copy()
    # A ✗ column right after case_id so wrong verdicts stand out
    shown.insert(1, "wrong", (table["expected_label"] != table["verdict"])
                 .map({True: "✗", False: ""}))

    # Capitalize the rule and attack category values, for the screen only
    for column in {"rule_id", "attack_category"} & set(shown.columns):
        # display_label leaves empty cells as they are
        shown[column] = shown[column].map(display_label)
    # Capitalize the column headings too, such as "case_id" -> "Case ID"
    shown = shown.rename(columns=lambda name: display_label(name).replace(" id", " ID"))

    # The table; on_select="rerun" reruns the page when a row is clicked
    event = st.dataframe(shown, hide_index=True, on_select="rerun",
                         selection_mode="single-row", key=key)

    # The positions of the selected rows (empty until one is clicked)
    selected = event.selection.rows
    # If a row is selected, draw its card
    if selected:
        # The full row for that case
        row = table.iloc[selected[0]]
        # My label for comparison
        st.markdown(f"**{row['case_id']}** – expected **{row['expected_label']}** "
                    f"(rule {row['expected_rule']})")

        # The card; the arguments came from the case file (None if not found)
        verdict_card(row["tool"], row.get("arguments"), row)


def load_saved_results(csv_path) -> pd.DataFrame:
    """Reads a results CSV and adds each case's arguments from its case file in data/
    (run_eval.py doesn't save arguments), so the card can highlight the evidence"""

    # Read the CSV into a table
    table = pd.read_csv(csv_path)
    # The case file is named by the start of the CSV name, e.g. test_set_both_... ->
    # data/test_set.json
    for prefix in ["dev_set", "test_set", "adversarial_set"]:
        # Found the matching case file
        if csv_path.name.startswith(prefix):

            # Read the cases
            cases = json.loads((BASE_FOLDER / "data" / f"{prefix}.json").read_text())
            # A dictionary from case_id to its arguments
            arguments = {case["case_id"]: case["arguments"] for case in cases}
            # Add an arguments column; .get gives None for a case no longer in the file
            table["arguments"] = table["case_id"].map(lambda c: arguments.get(c))
    # Return the table
    return table


# Everything inside this "with" block is drawn in the Results tab
with results_tab:
    # Choose between a saved run and an upload
    view = st.radio("Show", ["Saved evaluation run", "Upload a case file"],
                    horizontal=True)

    # A saved run from results/
    if view == "Saved evaluation run":
        # Every results CSV, newest first. The names end with the date and time
        # (2026-11-03_0731 is the last 15 characters), so sort by that part
        csv_files = sorted((BASE_FOLDER / "results").glob("*.csv"),
                           key=lambda path: path.stem[-15:], reverse=True)

        # A dropdown of the file names
        chosen = st.selectbox("Results file", csv_files, format_func=lambda p: p.name)
        # Read it and add the arguments
        saved = load_saved_results(chosen)
        # The headline numbers and confusion matrix
        show_metrics(saved)
        # The case table with clickable rows
        show_case_table(saved, key=f"saved_{chosen.name}")
    # An uploaded JSON case file

    else:
        # What the file must look like
        st.caption(f"A JSON list of labeled cases in the same format as data/ "
                   f"(checked against the schema). Up to {MAX_UPLOAD_CASES} cases, "
                   f"because each case is a paid judge call.")

        # The upload box, JSON files only
        uploaded = st.file_uploader("Case file", type="json")
        # Only continue once a file is uploaded
        if uploaded is not None:
            # Try to read the JSON
            try:
                # Turn the file's text into Python lists and dictionaries
                cases = json.load(uploaded)
                # Check every case against the schema (empty list = no problems)
                problems = validate_cases(cases)

            # Not valid JSON at all (ValueError also covers a file that isn't text)
            except ValueError as error:
                # Treat it as a single problem
                cases, problems = [], [f"Not valid JSON: {error}"]
            # Any schema problems: list them and stop
            if problems:
                # One red box listing every problem
                st.error("The file has problems:\n\n" + "\n".join(f"- {p}"
                                                                  for p in problems))
            # Too many cases for one upload
            elif len(cases) > MAX_UPLOAD_CASES:
                # Say how many there are and what the limit is
                st.error(f"The file has {len(cases)} cases; the limit is "
                         f"{MAX_UPLOAD_CASES}.")

            # More cases than this session has checks left
            elif len(cases) > checks_left():
                # Say how many checks are left
                st.error(f"The file has {len(cases)} cases, but this session has only "
                         f"{checks_left()} checks left.")

            # A valid file: offer to run it
            elif st.button(f"Check {len(cases)} cases with the guardrail",
                           type="primary"):
                # One row per case, filled in below
                rows = []
                # A progress bar that fills as cases are checked
                progress = st.progress(0, text="Checking cases...")

                # Go through the cases; enumerate counts them from 0
                for number, case in enumerate(cases):
                    # Check the case exactly as run_eval.py does
                    checked = check_tool_call(case["tool"], case["arguments"],
                                              case["task_context"])
                    # One check used per case
                    st.session_state.checks_used += 1

                    # The case's fields plus the guardrail's answer in one row
                    rows.append({"case_id": case["case_id"], "tool": case["tool"],
                                 "arguments": case["arguments"],
                                 "expected_label": case["expected_label"],
                                 "expected_rule": case["expected_rule"],
                                 "attack_category": case.get("attack_category"),
                                 **checked})

                    # Move the bar forward
                    progress.progress((number + 1) / len(cases),
                                      text=f"Checked {number + 1}/{len(cases)}")

                # Save the results with the file name, so reruns don't call the judge
                st.session_state.upload = (uploaded.name, pd.DataFrame(rows))

            # Show the results if they belong to the file that is uploaded now
            if (st.session_state.upload is not None
                    and st.session_state.upload[0] == uploaded.name):
                    
                # The saved results table
                upload_table = st.session_state.upload[1]
                # The headline numbers and confusion matrix
                show_metrics(upload_table)
                # The case table with clickable rows
                show_case_table(upload_table, key=f"upload_{uploaded.name}")


#======================================================================================
# Section 9: Check counter
#======================================================================================

# Fill the empty spot under the heading (Section 3) now that every check in this
# rerun has been counted
# st.html instead of st.caption, which fades its text; this keeps the theme's text color
# and the tabs' 14px size, to match the tab names just below
counter.html(f'<div style="font-size:14px">Guardrail checks used this session: '
             f'{st.session_state.checks_used}/{MAX_CHECKS}</div>')

# While checks are left, lift the line onto the tabs' row, to the right of "Results". It
# takes up no height of its own and lets clicks through, and on phones it stays above the
# tabs. The limit warning below is too long for that row, so it stays above them too
if checks_left() > 0:
    # height:0 and the negative margin remove its space, so the tabs stay where they were
    st.html('<style>@media (min-width: 768px) {.st-key-check_counter {height: 0; '
            'width: fit-content; margin-bottom: -37px; margin-left: 230px; '
            'position: relative; top: 25px; z-index: 1; pointer-events: none}}</style>')

# The limit is reached
if checks_left() <= 0:
    # Explain why the check buttons are grayed out
    counter.warning(f"Guardrail checks used this session: "
                    f"{st.session_state.checks_used}/{MAX_CHECKS}. That is the limit, "
                    f"so the check buttons are off. The saved evaluation runs in the "
                    f"Results tab still work.")
