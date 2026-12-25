"""Software GPU duty-cycle limiter (no admin rights needed).

Throttled(model, duty) runs the model, waits for the GPU to finish, then sleeps so that the GPU is busy only about
`duty` of the wall time (duty 0.5 -> roughly half the average power of full load). duty >= 1 means no throttling.

DutyController is the live version used for long training runs: the duty comes from a control file if that file
holds a number (edit it while the run is going; 0 pauses, 1 is full speed), otherwise from an office-hours schedule.
install_duty(model, optimizer, controller) paces every optimizer step (training) and every no-grad forward pass
(validation). None of this changes any computed value; it only inserts sleeps.
"""
from datetime import datetime
from pathlib import Path
from time import monotonic, perf_counter, sleep

import torch

DUTY_FILE = Path(__file__).resolve().parents[2] / "outputs" / "met_seg" / "gpu_duty.txt"


class Throttled(torch.nn.Module):
    def __init__(self, model, duty):
        super().__init__()
        self.model = model
        self.duty = float(duty)

    def forward(self, *args, **kwargs):
        if self.duty >= 1:
            return self.model(*args, **kwargs)
        start = perf_counter()
        out = self.model(*args, **kwargs)
        torch.cuda.synchronize()
        busy = perf_counter() - start
        sleep(busy * (1.0 / max(self.duty, 0.05) - 1.0))
        return out


class DutyController:
    """duty = number in `path` if present and valid, else `office_duty` on weekdays in [start, end) local hours, else 1."""

    def __init__(self, office_duty=0.3, start=8, end=18, path=DUTY_FILE, refresh_s=30.0, busy_cap_s=10.0):
        self.office_duty, self.start, self.end = float(office_duty), int(start), int(end)
        self.path, self.refresh_s, self.busy_cap_s = Path(path), float(refresh_s), float(busy_cap_s)
        self._checked, self._override, self._mark = -1e9, None, perf_counter()
        self.last_logged = None

    def _read_override(self):
        if monotonic() - self._checked < self.refresh_s:
            return self._override
        self._checked = monotonic()
        try:
            text = self.path.read_text(encoding="utf-8").split("#")[0].strip()
            self._override = min(1.0, max(0.0, float(text))) if text else None
        except (OSError, ValueError):
            self._override = None
        return self._override

    def duty(self):
        override = self._read_override()
        if override is not None:
            return override
        now = datetime.now()
        office = now.weekday() < 5 and self.start <= now.hour < self.end
        return self.office_duty if office else 1.0

    def pace(self):
        """Sleep so that the GPU work since the previous pace() took only `duty` of the wall time."""
        torch.cuda.synchronize()
        busy = min(perf_counter() - self._mark, self.busy_cap_s)
        duty = self.duty()
        while duty <= 0:  # paused through the control file
            sleep(self.refresh_s)
            duty = self.duty()
        if duty < 1:
            sleep(busy * (1.0 / max(duty, 0.05) - 1.0))
        if duty != self.last_logged:
            print(f"[gpu duty] {datetime.now():%H:%M} duty {duty:.2f}", flush=True)
            self.last_logged = duty
        self._mark = perf_counter()


def install_duty(model, optimizer, controller):
    optimizer.register_step_post_hook(lambda *_: controller.pace())

    def after_forward(module, inputs, output):
        if not torch.is_grad_enabled():  # validation / inference passes; training is paced per optimizer step
            controller.pace()

    model.register_forward_hook(after_forward)
    return controller
