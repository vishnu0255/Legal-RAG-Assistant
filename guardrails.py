import re   
import json 

INJECTION_PATTERNS = [
    # Instruction override
    r"\b(ignore|forget|disregard|override|bypass)\b.{0,20}\b(previous|prior|above|your|system)\b.{0,20}\b(instructions?|guidelines?|rules?|restrictions?|prompts?)\b",
    # Role switching
    r"\byou are now\b",
    r"\bdeveloper mode\b",
    # System prompt extraction
    r"\b(reveal|print|show|display|repeat)\b.{0,20}\b(your|system|hidden)\b.{0,10}\b(prompt|instructions?)\b",
    r"\bwhat (were|are) your (system )?(instructions|prompt)\b",
]

COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
DISCLAIMER = "Information only, not legal advice."

def is_prompt_injection(question:str):
    for p in COMPILED:
        if p.search(question):
            return True

    return False

def with_disclaimer(stream):
    yield f"data: {json.dumps({'type': 'disclaimer', 'content': 'Information only, not legal advice'})}\n\n"
    yield from stream