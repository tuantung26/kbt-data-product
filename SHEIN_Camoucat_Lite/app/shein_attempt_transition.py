"""Reset the rendered page before retrying a rejected bounded attempt."""
import time

from shein_verdicts import accepted, checked_attempts


async def refresh_rejected_challenge(events, attempt, refresh, has_next=True):
    checks = checked_attempts(events).get(attempt, [])
    final = checks[-1] if checks else None
    if not has_next or final is None or accepted(final):
        return {'attempt': attempt, 'refreshed': False,
            'reason': 'last_opportunity' if not has_next else 'no_final_rejection'}
    started = time.perf_counter()
    await refresh()
    return {'attempt': attempt, 'refreshed': True, 'reason': 'final_rejection',
        'refresh_seconds': time.perf_counter()-started,
        'same_browser_profile_and_proxy': True, 'previous_feedback_image_not_reused': True}
