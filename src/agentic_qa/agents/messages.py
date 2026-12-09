"""Message helpers shared by every agent."""


def block(tag: str, text: str) -> str:
    """Wrap untrusted text in <tag>…</tag>; a copy of the closing tag inside can't end it early."""
    return f"<{tag}>\n{text.replace(f'</{tag}>', '')}\n</{tag}>"
