"""Wait for an attributed final verdict or product readiness without fixed delay."""
import asyncio
import time

from shein_verdicts import accepted,checked_attempts


async def wait_for_validation_result(events,attempt,product_ready,signal,timeout=15.,poll_interval=.25,stop=None):
    if attempt is None or timeout<0 or poll_interval<=0:
        raise ValueError('An attributed attempt, nonnegative timeout and positive polling interval are required')
    started=time.monotonic();deadline=started+timeout;final=None
    def result(outcome):
        return {'attempt':attempt,'outcome':outcome,'wait_seconds':time.monotonic()-started,
                'final_code':str(final.get('code')) if final else None,
                'final_accepted':accepted(final) if final else False,
                'product_visibility_required_for_pass':True}
    while True:
        # Clear before inspecting events, so a response arriving during the DOM
        # check wakes this iteration rather than being lost before await.
        signal.clear()
        if stop is not None and stop():return result('stopped')
        checks=checked_attempts(events).get(attempt,[])
        final=checks[-1] if checks else None
        if final is not None and not accepted(final):return result('final_rejected')
        if await product_ready():return result('product_ready')
        remaining=deadline-time.monotonic()
        if remaining<=0:
            return result('accepted_waiting_for_product' if final is not None and accepted(final) else 'no_final_response')
        try:await asyncio.wait_for(signal.wait(),timeout=min(poll_interval,remaining))
        except TimeoutError:pass
