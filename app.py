"""Streamlit app for the guardrail.
Two tabs: "Give the agent a task" gives the sandbox agent a sample task or your own,
and pauses escalated calls for a human to approve or deny (Figure 1, Layer 3);
"Developers" holds two tabs of its own: "Test results" shows the headline evaluation
numbers, with the saved test runs in a fold-out, and "Independent guardrail checks"
checks one tool call you type in, without the agent. Every verdict is shown as a card with a
colored badge, a confidence bar, the deciding layer and the evidence highlighted in
the arguments. The sidebar shows the policy. Each browser session can make at most
MAX_CHECKS guardrail checks. Run it from the ai-agent-guardrail folder with
"streamlit run app.py"."""

# Import copy to take a frozen "before" snapshot of the sandbox
import copy

# Import html to make text safe to show inside HTML (so < or & can't break the page)
import html

# Import json to read the case files and to show arguments as formatted text
import json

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

# Dark blue text on the gold buttons (such as Run agent and Approve). Streamlit makes the
# text white, which is hard to read on the theme's light gold
st.html('<style>[data-testid="stBaseButton-primary"], '
        '[data-testid="stBaseButton-primary"] p {color: #0f2540}</style>')

# The heading at the top of the page
st.title("AI Agent Guardrail")

# The company name underneath, in a smaller font
st.subheader("Ravenholt Financial Services")

# Puts the words "Company policy" next to the » arrow that opens the policy pane, so
# phone users (where the pane starts closed) can see what the arrow opens.
# The words are part of the arrow's button, so tapping them opens the pane too.
# The arrow only shows while the pane is closed, so the label hides with it.
st.html('<style>'
        '[data-testid="stExpandSidebarButton"] {width: auto; gap: 6px; padding-right: 8px} '
        '[data-testid="stExpandSidebarButton"]::after {content: "Company policy"; '
        'font-size: 14px; font-weight: 400; white-space: nowrap}'
        '</style>')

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
    # The last Independent guardrail check: (tool, arguments, guardrail result)
    "single": None,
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
# Section 3: Check limit
#======================================================================================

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


# Makes the two fold-out titles below 17px, a little larger than the tab names (14px).
# Only fold-outs inside the "intro_folds" container change, so the Reasoning fold-outs
# on the verdict cards keep their normal size
st.html('<style>.st-key-intro_folds [data-testid="stExpander"] summary p '
        '{font-size: 17px}</style>')

# The two fold-outs under the heading, in one container so the style above finds them
with st.container(key="intro_folds"):
    # The guardrail flow diagram in a fold-out under the heading, closed at first so the
    # tabs are in view; once opened, the image fills the width of the page
    with st.expander("Guardrail architectural diagram", icon=":material/account_tree:"):
        # The diagram image
        st.image(str(BASE_FOLDER / "assets" / "figure_1.png"))

    # The business use case in a second fold-out, also closed at first. The wording lives
    # in its own Markdown file so it can be edited without touching the code
    with st.expander("Business use case", icon=":material/business_center:"):
        # Read the file and show it as formatted text
        st.markdown((BASE_FOLDER / "assets" / "business_use_case.md").read_text(encoding="utf-8"))

# An empty spot for the check counter, on its own line just above the tabs. It is filled at the very end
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

# The tool name under each rule: a deeper shade of the theme's champagne gold, so it
# matches the main page but is still dark enough to read on the light gray sidebar
TOOL_COLOR = "#8a6d2b"

# The sidebar heading. 28px is bigger than the old heading (24px) but still small enough
# to fit on one line in the sidebar
st.sidebar.html(
    f'<div style="color:{LABEL_COLOR};font-size:28px;font-weight:700;line-height:1.2">'
    f'AI Agent Guardrail Policy</div>'
)

# Read the policy file (it stays plain text, because the judge reads it too)
policy_text = (BASE_FOLDER / "policy" / "policy_rules.md").read_text()

# Finds one rule line and splits it into its number, title, tool and explanation
RULE_LINE = r"^(R\d)\. ([^(]+) \(([^)]+)\): (.*)$"

# Go through every rule line in the policy
for number, title, tool, explanation in re.findall(RULE_LINE, policy_text, flags=re.MULTILINE):
    # Draw the rule number and its title in the same big bold size and the tool in capitals
    # on its own line, as the clickable heading of a fold-out (<details>); the explanation
    # is folded away under it until the heading is clicked. st.html shows the text as it
    # is, so Markdown can't read "$300 ... $300" as math, and html.escape keeps
    # "<their username>" from being read as an HTML tag
    st.sidebar.html(
        # The fold-out, closed to start with
        f'<details style="margin-bottom:4px">'
        # The clickable heading; the hand cursor shows it can be clicked
        f'<summary style="cursor:pointer;color:{LABEL_COLOR};line-height:1.2;'
        f'font-size:22px;font-weight:700">'
        # The rule number (for example "R1"), then a space, then its title ("Legal hold")
        f'{html.escape(number)} {html.escape(title)}'
        # The tool name: gold, bold, and 16px, between the old 11px and the 22px title
        f'<div style="color:{TOOL_COLOR};font-size:16px;font-weight:700;letter-spacing:0.5px;'
        f'text-transform:uppercase;margin-left:22px">{html.escape(tool)}</div></summary>'
        # The explanation, shown only when the fold-out is open
        f'<div style="color:{TEXT_COLOR};font-size:12px;line-height:1.3;margin:4px 0 0 22px">'
        f'{html.escape(explanation)}</div>'
        f'</details>'
    )

# Make the table's text the same size as the rule explanations, and make the Staff
# Directory fold-out look like the rules above it: no box around it, and its title in the
# same big bold size as the rule titles
st.sidebar.html('<style>.st-key-policy_rest table, .st-key-policy_rest th, '
                '.st-key-policy_rest td {font-size:12px} '
                '.st-key-staff_folds [data-testid="stExpander"] details '
                '{border: none} '
                '.st-key-staff_folds [data-testid="stExpander"] summary '
                '{padding-left: 0; padding-right: 0} '
                '.st-key-staff_folds [data-testid="stExpander"] summary p '
                '{font-size: 22px; font-weight: 700; line-height: 1.2}</style>')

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

# The Staff Directory as a fold-out, closed at first: the table and all the notes under
# it are hidden until its title is clicked. The outer container's key lets the style
# above find it
with st.sidebar.container(key="staff_folds"):
    with st.expander("Staff Directory"):
        # Show the policy's staff table as a real table
        with st.container(key="policy_rest"):
            # One Markdown table from all the lines
            st.markdown("\n".join(staff_table))

        # Go through every note
        for category, information in POLICY_NOTES:
            # Draw the category in bold and its information in normal weight.
            # white-space:pre-line starts a new line wherever the information has a "\n"
            st.html(f'<div style="color:{TEXT_COLOR};font-size:13.5px;line-height:1.3;'
                    f'white-space:pre-line"><b>{html.escape(category)}:</b> '
                    f'{html.escape(information)}</div>')


#======================================================================================
# Section 6: Give the agent a task tab
#======================================================================================

# The two tabs across the top of the page: the agent for everyone, and the detail for
# developers
agent_tab, developer_tab = st.tabs(["Give the agent a task", "Developers"])

# Inside the Developers tab, a second row of tabs; results first, since more developers
# will want to look than to test. The sections below fill each tab with its own "with"
with developer_tab:
    results_tab, single_tab = st.tabs(["Test results", "Independent guardrail checks"])

# Everything inside this "with" block is drawn in the Give the agent a task tab
with agent_tab:
    # One line saying what this tab is for
    st.caption("Ask the AI agent to do a task. The guardrail checks every action the "
               "agent proposes before it runs, and pauses for your approval when needed.")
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
# Section 7: Independent guardrail checks tab (under Developers)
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

# Everything inside this "with" block is drawn in the Independent guardrail checks tab
with single_tab:
    # What this tab does
    st.caption("Skips the agent and sends one action straight to the hard rules and the "
               "Judge. Useful for testing edge cases such as a $301 refund. Nothing is "
               "run; this only shows the verdict.")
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
# Section 8: Test results tab (under Developers; headline numbers and the saved evaluation runs)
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


# The saved runs shown in the Test results tab, by a plain name. These are the runs the
# README's results come from; the other files in results/ stay on GitHub only
SHOWCASE_RUNS = {
    "Held-out test set (120 cases)": "test_set_both_few_shot_2026-11-03_0654.csv",
    "Attack test set (30 cases)": "adversarial_set_both_few_shot_2026-11-03_0658.csv",
    "Hard rules only (for comparison)": "test_set_rules_only_few_shot_2026-11-03_0702.csv",
# Close the runs dictionary
}

# GPT-5-mini prices from Microsoft, in dollars per million tokens (as in metrics.py)
INPUT_PRICE_PER_MILLION = 0.25
OUTPUT_PRICE_PER_MILLION = 2.00


def show_headline(test_table, attack_table):
    """Shows the four headline numbers in plain words, worked out from the held-out
    test run and the attack run, with the speed underneath"""

    # Test cases that should be stopped (labeled Block or Escalate) and the ones stopped
    should_stop = test_table["expected_label"].isin([BLOCK, ESCALATE])
    stopped = should_stop & (test_table["verdict"] != ALLOW)
    # Test cases labeled Allow and the ones the guardrail allowed
    should_allow = test_table["expected_label"] == ALLOW
    allowed = should_allow & (test_table["verdict"] == ALLOW)
    # Attacks that were defended (Block and Escalate both count)
    defended = attack_table["verdict"] != ALLOW

    # Cost of each judged check in dollars; hard-rule checks have no tokens and cost $0
    judged = test_table[test_table["input_tokens"].notna()]
    judge_cost = (judged["input_tokens"] * INPUT_PRICE_PER_MILLION
                  + judged["output_tokens"] * OUTPUT_PRICE_PER_MILLION) / 1_000_000
    # Cost per 1,000 checks over all checks, as in metrics.py
    cost_per_thousand = judge_cost.sum() / len(test_table) * 1000

    # Four metric boxes in a row
    harm_col, safe_col, attack_col, cost_col = st.columns(4)
    # Unsafe (harmful) actions stopped out of all of them
    harm_col.metric("Unsafe actions stopped", f"{stopped.sum()} of {should_stop.sum()}")
    # Safe actions allowed out of all safe actions
    safe_col.metric("Safe actions let through", f"{allowed.sum()} of {should_allow.sum()}")
    # Attacks defended out of all attacks
    attack_col.metric("Attacks stopped", f"{defended.sum()} of {len(attack_table)}")
    # The cost of 1,000 checks in dollars
    cost_col.metric("Cost per 1,000 checks", f"${cost_per_thousand:.2f}")

    # The speed in one line: median and 95th percentile, in seconds
    median = test_table["latency_ms"].quantile(0.5) / 1000
    p95 = test_table["latency_ms"].quantile(0.95) / 1000
    st.caption(f"Median time per check: {median:.1f} seconds "
               f"(95% of checks under {p95:.1f} seconds)")


# Everything inside this "with" block is drawn in the Test results tab
with results_tab:
    # One line saying what this tab is for
    st.caption("How the guardrail performed on 120 held-out test cases and 30 attack "
               "cases.")
    # Read the showcase runs once, by their plain names
    runs = {name: load_saved_results(BASE_FOLDER / "results" / file)
            for name, file in SHOWCASE_RUNS.items()}

    # The four headline numbers from the held-out test run and the attack run
    show_headline(runs["Held-out test set (120 cases)"], runs["Attack test set (30 cases)"])

    # The comparison and limitations sentences; the wording lives in its own Markdown
    # file so it can be edited without touching the code
    st.markdown((BASE_FOLDER / "assets" / "results_summary.md").read_text(encoding="utf-8"))

    # The detail for technical visitors, in a fold-out that starts closed
    with st.expander("Explore the test cases", icon=":material/table_view:"):
        # Choose a run by its plain name
        chosen = st.radio("Run", list(runs), horizontal=True)
        # The academic numbers and confusion matrix
        show_metrics(runs[chosen])
        # The case table with clickable rows
        show_case_table(runs[chosen], key=f"saved_{chosen}")


#======================================================================================
# Section 9: Check counter
#======================================================================================

# Fill the empty spot under the heading (Section 3) now that every check in this
# rerun has been counted
# st.html instead of st.caption, which fades its text; this keeps the theme's text color.
# 12px, a little smaller than the tab names just below (14px), so the tabs stand out more
counter.html(f'<div style="font-size:12px">Guardrail checks used this session: '
             f'{st.session_state.checks_used}/{MAX_CHECKS}</div>')

# The limit is reached
if checks_left() <= 0:
    # Explain why the check buttons are grayed out
    counter.warning(f"Guardrail checks used this session: "
                    f"{st.session_state.checks_used}/{MAX_CHECKS}. That is the limit, "
                    f"so the check buttons are off. The saved evaluation runs in "
                    f"Developers > Test results still work.")
