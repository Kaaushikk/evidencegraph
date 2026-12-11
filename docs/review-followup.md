# Follow-up review: three revised answer keys

Historical review prompt: the user approved the follow-up reports on December 10, 2026.
The final answers incorporate their wording caveats and stronger dev-15 evidence.
See `evaluations/development-expanded-v2.json` and `evaluations/review-followup.json`
for the approved version. The prompt below is preserved as review history.

Copy the prompt below into Claude or Gemini. No paper upload is needed for this excerpt-based pass. Read its table, check the evidence, and return your own agreement or uncertainty by question ID.

---

Review these three revised expected answers against only the supplied evidence.
Check whether each correction resolves the earlier problem. Distinguish source facts from logical comparisons and limits of inference. Do not assume ReAct lacks all cross-trial adaptation or that every ReAct action is retrieval.
Return a three-row table: ID | Supported / Partly supported / Contradicted / Insufficient context | Explanation | Remaining correction.
Do not mark this as human approval. State if fuller context is needed.

## dev-11

Question: How do ReAct's thought-action-observation trajectories differ from Reflexion's use of feedback across attempts?

Revised expected answer:
- On reasoning-focused tasks, ReAct interleaves thoughts, actions and observations within a task-solving trajectory.
- Reflexion keeps reflective feedback in episodic memory to influence subsequent trials without updating model weights.
- The contrast is between within-trajectory step structure and feedback carried across trials; these mechanisms are not mutually exclusive, and the excerpt does not establish that ReAct lacks other forms of adaptation.

Source evidence:
- react, PDF page 3: https://arxiv.org/pdf/2210.03629v3#page=3
> For the tasks where reasoning is of primary importance (Figure 1(1)), we alternate the generation of thoughts and actions so that the task-solving trajectory consists of multiple thought-action-observation steps.

- reflexion, PDF page 1: https://arxiv.org/pdf/2303.11366v4#page=1
> We propose Reflexion, a novel framework to reinforce language agents not by updating weights, but instead through linguistic feedback. Concretely, Reflexion agents verbally reflect on task feedback signals, then maintain their own reflective text in an episodic memory buffer to induce better decision-making in subsequent trials.

## dev-14

Question: Why does FiD's improvement with more passages not establish that all long-context models use evidence equally well at every position?

Revised expected answer:
- FiD reports improvement as the number of retrieved passages increases in its experiments.
- Lost in the Middle reports that the investigated models often perform better with relevant information at the beginning or end than in the middle of long contexts.
- Passage count and evidence position are different variables studied in different experimental setups. A passage-count gain does not establish position independence or a guarantee for every long-context model.

Source evidence:
- fid, PDF page 2: https://arxiv.org/pdf/2007.01282v2#page=2
> In particular, we show that the performance of our method signiﬁcantly improves when the number of retrieved passages increases.

- lost-in-the-middle, PDF page 1: https://arxiv.org/pdf/2307.03172v3#page=1
> In particular, we observe that performance is often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts, even for explicitly long-context models.

## dev-15

Question: How do IRCoT and ReAct each connect intermediate reasoning with information gathering?

Revised expected answer:
- For multi-step reasoning, retrieval can guide the next reasoning step, which can inform what to retrieve next in IRCoT.
- On reasoning-focused tasks, ReAct interleaves thoughts, actions and observations. Its actions can interface with and gather information from external sources such as knowledge bases or environments.
- IRCoT explicitly connects reasoning with retrieval; ReAct connects reasoning with task-specific actions and observations. Not every ReAct action is a retrieval call.

Source evidence:
- ircot, PDF page 3: https://arxiv.org/pdf/2212.10509v2#page=3
> for multi-step reasoning, retrieval can help guide the next reasoning step, which in turn can inform what to retrieve next.

- react, PDF page 3: https://arxiv.org/pdf/2210.03629v3#page=3
Use the shared ReAct page-3 excerpt shown under dev-11 above.

- react, PDF page 1: https://arxiv.org/pdf/2210.03629v3#page=1
> actions allow it to interface with and gather additional information from external sources such as knowledge bases or environments.
