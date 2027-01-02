---
name: trace-a-behaviour
description: Trace one user-visible behaviour from page to database, with the tests that cover it. Use for "how does X work", "what happens when the user does X" and "what breaks if X changes".
---

1. `search_graph` with kind="Route" for the page or action, then `describe_entity` on the route.
2. Follow HANDLED_BY to the function. `describe_entity` shows its CALLS, RENDERS and REDIRECTS_TO.
3. Follow CALLS to the functions with READS or WRITES to find the tables.
4. `find_impact` on the function that holds the rule. Rows of kind Test are its coverage.
5. `read_file` on each function you will cite.
