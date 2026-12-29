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

def cpu_only(api, ref):
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    req = ApiGetKernelRequest()
    req.user_name, req.kernel_slug = ref.split('/')
    with api.build_kaggle_client() as client:
        m = query(client.kernels.kernels_api_client.get_kernel, req).metadata
    check(m.ref == ref and m.current_version_number > 0)
    return not (m.enable_gpu or m.enable_tpu) and m.machine_shape.lower() in ('none', '', 'cpu')

def idle(api, *, cpu_job=False):
    """Keep one MET23 session, allowing other projects' CPU notebooks."""
    def recent():
        rows = query(api.kernels_list, mine=True, sort_by='dateRun', page_size=30)
        refs = [k.ref for k in rows if k.ref.startswith('mathewzhou/')]
        check(bool(refs))
        return refs
    refs = recent()
    seen = set()
    other_cpu = 0
    for _ in range(3):
        for ref in dict.fromkeys([PREVIOUS] + refs[::-1]):
            if ref in seen:
                continue
            time.sleep(1.25)
            state = query(api.kernels_status, ref).status.name
            seen.add(ref)
            if state in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'):
                continue
            check(state in ('QUEUED', 'RUNNING'))
            check(not ref.startswith('mathewzhou/met23-'))
            check(cpu_only(api, ref))
            other_cpu += 1
        refs = recent()
        if set(refs) <= seen:
            check(not cpu_job or other_cpu < 5)
            print('D19_OTHER_CPU', other_cpu, flush=True)
            return
    raise ValueError('Unstable session inventory')
