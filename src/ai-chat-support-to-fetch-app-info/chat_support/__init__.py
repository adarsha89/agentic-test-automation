"""Chat over every RAG index connected to agentic_qa. Read-only: it never changes an index.

sources.py  open the indexes, search them, merge the results
prompts.py  the two versioned prompts
answer.py   one question -> one checked Reply
render.py   model text -> safe Markdown
../app.py   the Streamlit page (the only module that imports Streamlit)

Guide: docs/agentic-test-automation/ai-chat-support-guidance.md
"""
