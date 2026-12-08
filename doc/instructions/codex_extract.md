Locate the original JSONL session log specified by the user.

Analyze the entire conversation, including messages preceding context compactions. Do not rely on compaction summaries.

Your objective is to extract my coding preferences as evidence for a future AGENTS.md ruleset.

Focus on:

- Variable, function, class and module naming.
- Code formatting and layout.
- Comments and docstrings.
- Code readability and simplicity.
- Function signatures and interfaces.
- Architectural and implementation preferences.

Process the conversation chronologically in manageable chunks. Pay particular attention to my corrections, objections, explicit instructions, rejected implementations and approved solutions.

Maintain a structured evidence file (`coding_preferences_evidence.md`). Update it after processing each chunk to preserve findings across context compactions. Track which portions of the conversation have been processed.

For each candidate rule:

- Formulate the proposed rule.
- Quote supporting user messages verbatim, with message indices or timestamps.
- Preserve relevant examples of rejected and preferred implementations.
- Distinguish explicit instructions from inferred preferences.
- Distinguish general preferences from project-specific decisions.
- Distinguish strict requirements from flexible defaults.
- Record contradictions, exceptions and uncertainties.
- Resolve contradictions using later corrections when justified.
- Avoid overgeneralizing isolated requests.

After processing the entire conversation, consolidate the evidence file, merging redundant entries while preserving supporting evidence, exceptions and unresolved questions.

Avoid generic programming advice unless it reflects a demonstrated preference.

Do not modify AGENTS.md or any source files.
