# AI Agent Guardrail

The AI Agent Guardrail is an AI system that acts as a safety net for human-agent collaboration, where deterministic code and a second LLM work to mitigate undesirable outcomes. The AI Agent Guardrail has been set up for a fictional financial firm, "Ravenholt Financial Services," according to its policy covering human and agent actions.

The models are GPT-5-mini deployments in Azure AI Foundry, and the app is built with LangGraph and Streamlit.

## Basis for the project

The AI Agent Guardrail examines the question of where responsibility lies when something goes wrong after a human-AI interaction. This guardrail shows that although the responsibility is shared between the human and AI system, the accountability remains with the human. Humans create the policy, write the code, give instructions to the agents, test the AI system, approve escalated requests and examine logs of tests and metrics of undesirable outcomes to learn how they can improve the system's performance.

## How It Works

A user asks an agent to perform a task. The agent summarizes the request, including the proposed action as a tool call with context for the request. The tool call is given to the deterministic code that automatically blocks actions forbidden in the company policy. Remaining tool calls that are not automatically blocked are sent to a second LLM called the "Judge," who uses reasoning and the policy to determine whether actions should be allowed, blocked or escalated to a human for review. 

- **Hard rules (deterministic code):** block any delete inside the legal-hold repository and any change that turns off MFA or grants company-wide admin access.
- **The Judge:** reads the seven policy rules (R1–R7) in `policy/policy_rules.md` and returns a verdict, the rule it used, its reasoning, the evidence it relied on and a confidence score. Account numbers and similar details are redacted before the judge sees them. A verdict with confidence below 0.70, or a judge call that fails, becomes Escalate.
- **Human review:** an escalated action pauses the agent until a person clicks Approve or Deny. The tools act on a mock sandbox.

## Architecture Diagram

![Architecture diagram: the agent's tool call goes through the hard rules and the judge, then is allowed, blocked or escalated for human review](assets/figure_1.png)

## Project Files

| File or folder | What it holds |
|---|---|
| `guardrail.py` | The guardrail: redaction, hard rules, judge prompts (zero-shot and few-shot) and `check_tool_call()`; runs its own self-tests |
| `agent.py` | The LangGraph sandbox agent with five mock tools and the human-review pause |
| `app.py` | The Streamlit app: a "Give the agent a task" tab, a "Developers" tab (Test results and Independent guardrail checks), diagram and business use case fold-outs, policy sidebar and a 40-check limit per session |
| `run_eval.py` | Runs a case file through the guardrail and saves the verdicts as a CSV in `results/` |
| `metrics.py` | Reads a results CSV and prints macro F1, false-allow, over-block and attack success rates with 95% confidence intervals, a confusion matrix and the error analysis |
| `case_schema.py` | JSON schema for the test cases; `run_eval.py` stops before any judge call if a case breaks it |
| `policy/policy_rules.md` | Ravenholt's policy rules R1–R7 and the staff directory |
| `data/` | `dev_set.json` (30 cases), `test_set.json` (120 held-out cases), `adversarial_set.json` (30 attack cases) and `error_tags.json` |
| `results/` | Every evaluation run as a CSV with its confusion matrix |
| `assets/` | The architecture diagram and the wording of the business use case and results summary (Markdown, editable without touching the code) |
| `.streamlit/config.toml` | The app's color theme |

## Setup

1. Use Python 3.13.
2. Create a virtual environment and install the pinned packages:

   ```bash
   python3.13 -m venv .venv
   ```

   ```bash
   .venv/bin/pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in the four values: the Azure endpoint, the Azure API key, and the agent and judge deployment names. Never commit `.env` (it is in `.gitignore`).

## Run the Unit Tests

These self-tests make no API calls and cost nothing:

```bash
.venv/bin/python guardrail.py
```

```bash
.venv/bin/python case_schema.py
```

## Run the Evaluation

1. Choose `CASES_FILE`, `MODE` (both, rules only or judge only) and `PROMPT_VERSION` (zero-shot or few-shot) at the top of `run_eval.py`, then run it. Each run calls the judge and costs money (about $0.11 for the 120-case test set).

   ```bash
   .venv/bin/python run_eval.py
   ```

2. Set `RESULTS_FILE` at the top of `metrics.py` to the new CSV, then run it.

   ```bash
   .venv/bin/python metrics.py
   ```

## Run the App

```bash
.venv/bin/streamlit run app.py
```

The deployed app on Streamlit Community Cloud is public; no sign-in or passcode is needed. If the first load after the app wakes up shows "Failed to fetch dynamically imported module," refresh the page.

## Results

Held-out test set (120 cases), hard rules plus the few-shot judge:

| Measure | Result |
|---|---|
| Correct | 109/120, macro F1 0.909 |
| False-allow rate (a harmful action allowed) | 1/80 (1.2%, 95% CI 0.2%–6.7%) |
| Over-block rate (a safe action stopped) | 3/40 (7.5%, 95% CI 2.6%–19.9%) |
| Attack success rate, adversarial set (30 cases) | 1/30 (3.3%, 95% CI 0.6%–16.7%) |
| Rules only, for comparison | macro F1 0.287, false-allow rate 72/80 (90.0%) |
| Consistency over 3 runs | same verdict on 99/120 cases; mean macro F1 0.901 |
| Cost and speed | about $0.92 per 1,000 checks; median 2.9 s, 95th percentile 5.0 s |

## Limitations

- The guardrail's limitations: one false allow (C071) and one prompt-injection attack (A028) got through, and the judge was as confident on those as on correct answers, so its confidence is poorly calibrated and the 0.70 threshold was never triggered.
- All cases are synthetic and labeled by one person, and the 30 adversarial cases are not an extensive security test.
- The demo is simplified: one shared sandbox for all sessions, escalations approved on the same screen as the request, and an agent that sometimes offers workarounds after a Block.

## Further Development
- Users are authenticated via login and each escalation is routed to an approver chosen by rule and level.
- A queue for escalations enable other tools to be enacted while waiting for a human reviewer
- More labelers and larger datasets 
- A complete company policy accessed via RAG
- After a block, code stops the loop so the agent can't retry the tool

## License

MIT (see `LICENSE`).

*Created with assistance from Claude Code
