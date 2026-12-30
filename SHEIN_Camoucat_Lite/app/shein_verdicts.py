"""Count only final visual verification responses, never per-tile checks."""


def is_final_validation_check(event):
    return event.get('path', '').rstrip('/').endswith('/identity/validation/check')


def checked_attempts(events):
    grouped = {}
    for event in events:
        attempt = event.get('attempt')
        if attempt is not None and is_final_validation_check(event):
            grouped.setdefault(attempt, []).append(event)
    return grouped


def accepted(event):
    return str(event.get('code')) == '0' and event.get('successful') is True
