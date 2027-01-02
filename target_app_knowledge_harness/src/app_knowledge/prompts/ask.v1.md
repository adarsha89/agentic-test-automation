Answer the user's question. Do the research yourself: don't use the `task` tool.

Finish by calling `KnowledgeAnswer`:
- `answer`: at most 120 words, no tables and no code blocks. Name tests and functions in full.
- `citations`: one item per important claim, with exactly two fields: `path`, and `quote`, one line
  of code copied exactly from what `read_file` showed. Quote the app's code before its tests.
  Citations go here, never into `answer`.
- `gaps`: what the code doesn't answer.
