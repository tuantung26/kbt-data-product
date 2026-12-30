"""Keep original inputs while making verbose screenshots an explicit option."""
import json
from pathlib import Path

from shein_verdicts import accepted, checked_attempts


def full_evidence_enabled(root):
    try:
        return json.loads((Path(root)/'runtime_control.json').read_text(encoding='utf-8-sig')).get('evidence_level')=='full'
    except (OSError, json.JSONDecodeError):
        return False


def save_outcome_image(events, attempt, seen_codes, full=False):
    checks=checked_attempts(events).get(attempt, [])
    final=checks[-1] if checks else None
    code=str(final.get('code')) if final else 'no_final_response'
    save=bool(full or final and accepted(final) or code not in seen_codes)
    seen_codes.add(code)
    return save
