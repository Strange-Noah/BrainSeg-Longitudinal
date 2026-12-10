"""First Notebook cell. Uses independent scoped grants and only the stdlib."""
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request

_probe_lock = threading.Lock()
_probe_slot = None
_probe_sent = set()


def _probe_call(url, method, payload=None):
    headers = {'If-None-Match': '*', 'Content-Type': 'application/json'} if method == 'PUT' else {}
    request = urllib.request.Request(url, data=payload, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=12) as response:
        return response.read()


def _probe_write(slot, stage, detail):
    payload = json.dumps({
        'attempt_id': slot['id'], 'stage': stage, 'unix_time': time.time(), 'detail': detail,
    }, sort_keys=True, separators=(',', ':')).encode()
    urls = slot['events'][stage]
    _probe_call(urls['put'], 'PUT', payload)
    if _probe_call(urls['get'], 'GET') != payload:
        raise ValueError('Diagnostic receipt readback mismatch')
    return hashlib.sha256(payload).hexdigest()


def prompt_probe(stage, detail=None):
    global _probe_slot
    with _probe_lock:
        if stage in _probe_sent:
            return
        if _probe_slot is None:
            if stage != 'CELL_STARTED':
                raise RuntimeError('Diagnostic startup cell is required')
            for slot in PROBE_SLOTS:
                try:
                    digest = _probe_write(slot, stage, detail)
                except urllib.error.HTTPError as error:
                    if error.code == 412:
                        continue
                    raise RuntimeError(f'Diagnostic startup HTTP {error.code}') from None
                except (OSError, ValueError) as error:
                    raise RuntimeError(f'Diagnostic startup {type(error).__name__}') from None
                _probe_slot = slot
                break
            if _probe_slot is None:
                raise RuntimeError('All diagnostic attempt slots have been used')
        else:
            try:
                digest = _probe_write(_probe_slot, stage, detail)
            except urllib.error.HTTPError as error:
                raise RuntimeError(f'Diagnostic {stage} HTTP {error.code}') from None
            except (OSError, ValueError) as error:
                raise RuntimeError(f'Diagnostic {stage} {type(error).__name__}') from None
        _probe_sent.add(stage)
        print(f'METSEG_DIAGNOSTIC {stage} {_probe_slot["id"]} {digest}', flush=True)


prompt_probe('CELL_STARTED', {'mode': PROBE_MODE, 'execution_id': PROBE_EXECUTION})
