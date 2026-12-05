#### The problem

Ravenholt Financial Services would like AI agents to take on routine work such as issuing refunds, sending client emails, file clean-up and simple access changes. However, a wrong action could lead to harmful consequences such as deletion of files under legal hold, client data sent to the wrong recipient or weakened security. The firm wanted 100% guarantee that specific harmful actions such as giving someone admin access without human approval could never occur and that every action an AI agent takes is in line with its specific company policy.

#### The solution

Every action the agent proposes is checked before it runs. Hard rules in code block what the policy never allows. A second LLM, the Judge, weighs every other action against policy. The policy used in this system is a sample of a wider company policy comprised of seven rules: R1–R7. Anything the Judge is uncertain about pauses for a person to approve or deny.

#### Who benefits

- **Compliance and risk teams:** every decision is logged with the rule, reasoning and evidence behind it.
- **Operations staff:** routine requests go through without needing live human approval.
- **Managers:** only consequential cases are forwarded to them.

#### Results on 120 held-out test cases

- Harmful actions allowed: 1.2% 
- Safe actions stopped: 7.5%
- Cost and speed: about $0.92 per 1,000 checks, with a median of 2.9 seconds

#### Accountability

The system ensures humans retain control. People write the policy, review escalations and use the logs to improve the system. Harmful actions are never let through in code, and every decision is weighed against a company's own policy.

*Ravenholt Financial Services is a fictional company created for this demo.*
