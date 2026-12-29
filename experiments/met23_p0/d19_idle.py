"""Pace only read-only status checks. Never retry submission or storage writes."""
import time
from .d16_long import PREVIOUS
from .p1_dispatch import check

def query(fn, *args, **kw):
    for attempt in range(5):
        try:
            return fn(*args, **kw)
        except Exception as exc:
            response = getattr(exc, 'response', None)
            if attempt == 4 or getattr(response, 'status_code', None) not in (429, 502, 503, 504):
                raise
            value = response.headers.get('Retry-After', '')
            delay = max(15 * 2**attempt, int(value) if value.isdigit() else 0)
            if delay > 300:
                raise
            print('D19_BACKOFF', response.status_code, delay, flush=True)
            time.sleep(delay)

def idle(api):
    def recent():
        rows = query(api.kernels_list, mine=True, sort_by='dateRun', page_size=30)
        refs = [k.ref for k in rows if k.ref.startswith('mathewzhou/')]
        check(bool(refs))
        return refs
    refs = recent()
    for ref in dict.fromkeys([PREVIOUS] + refs[::-1]):
        time.sleep(1.25)
        state = query(api.kernels_status, ref).status.name
        check(state in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'))
    check(recent() == refs)
