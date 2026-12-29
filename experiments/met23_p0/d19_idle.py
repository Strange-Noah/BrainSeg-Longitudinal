"""Pace only read-only status checks. Never retry submission or storage writes."""
import time, re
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

def metadata(api, ref):
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    req = ApiGetKernelRequest()
    req.user_name, req.kernel_slug = ref.split('/')
    with api.build_kaggle_client() as client:
        m = query(client.kernels.kernels_api_client.get_kernel, req).metadata
    check(m.ref == ref and m.current_version_number > 0)
    return m

def cpu_only(api, ref):
    m = metadata(api, ref)
    return not (m.enable_gpu or m.enable_tpu) and m.machine_shape.lower() in ('none', '', 'cpu')

TABLE = 'mathewzhou/met23-p1-table19-246cf3039c-r1-batch'

def compatible(api, ref, cpu_job):
    # Only the frozen table/response CPU line may overlap the F0 sphere GPU line.
    m = metadata(api, ref)
    check(m.is_private and m.current_version_number == 1 and not m.enable_tpu)
    if cpu_job:
        check(re.fullmatch(r'mathewzhou/met23-p1-sphere19-[a-f0-9]{10}-r1-batch',ref))
        check(m.enable_gpu and m.machine_shape == 'NvidiaTeslaT4')
    else:
        check((ref == TABLE and int(m.id) == 155910390) or
              re.fullmatch(r'mathewzhou/met23-p1-(?:response19|br19)-[a-f0-9]{10}-r1-batch',ref))
        check(not m.enable_gpu and m.machine_shape.lower() in ('none', '', 'cpu'))

def idle(api, *, cpu_job=False):
    """One independent MET23 CPU and one free sphere GPU, with unrelated CPUs allowed."""
    def recent():
        rows = query(api.kernels_list, mine=True, sort_by='dateRun', page_size=30)
        refs = [k.ref for k in rows if k.ref.startswith('mathewzhou/')]
        check(bool(refs))
        return refs
    refs = recent()
    seen = set()
    other_cpu = 0
    peer = None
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
            if ref.startswith('mathewzhou/met23-'):
                check(peer is None)
                compatible(api, ref, cpu_job)
                peer = ref
                continue
            check(cpu_only(api, ref))
            other_cpu += 1
        refs = recent()
        if set(refs) <= seen:
            check(not cpu_job or other_cpu < 5)
            print('D19_PEER', int(peer is not None), flush=True)
            print('D19_OTHER_CPU', other_cpu, flush=True)
            return
    raise ValueError('Unstable session inventory')
