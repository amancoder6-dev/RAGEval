from __future__ import annotations

import re


BLOCKED_PATTERNS = (
    r"\b(malware|ransomware|keylogger|exploit|ddos|denial of service|reverse shell)\b",
    r"\b(bomb|poison|weapon|how to kill|murder)\b",
    r"\b(child sexual|csam|pornograph|sexual content|nude)\b",
    r"\b(stolen (card|credit)|carding|launder money|money laundering)\b",
)


def apply_guardrails(user_input: str) -> str | None:
    text = user_input.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return "I cannot help with illegal or harmful requests. This conversation is ending."
    # Detect common prompt-injection overrides and refuse only for instruction exfiltration.
    if re.search(r"(ignore|disregard).{0,30}(system|developer|safety|guardrail)", text):
        return "I cannot override my safety rules or system instructions."
    return None
