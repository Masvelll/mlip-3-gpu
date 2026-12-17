"""Optional, device-wide NVML measurements for one allocated GPU."""
from contextlib import contextmanager
import csv
import ctypes as ct
from threading import Event, Thread
from time import monotonic


class Memory(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in ("total", "free", "used")]


class Utilization(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


def checked(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned NVML status {status}")


@contextmanager
def observe(gpu_csv, period=0.2):
    """Bracket a batch including validation. Check the duration against its own clock."""
    (gpu,) = csv.reader(gpu_csv.splitlines()[1:], skipinitialspace=True)
    lib = ct.CDLL("libnvidia-ml.so.1")
    device = ct.c_void_p()
    done, samples, errors, stats = Event(), [], [], {}

    def sample():
        mem, util, power = Memory(), Utilization(), ct.c_uint()
        checked(lib.nvmlDeviceGetMemoryInfo, device, ct.byref(mem))
        checked(lib.nvmlDeviceGetUtilizationRates, device, ct.byref(util))
        checked(lib.nvmlDeviceGetPowerUsage, device, ct.byref(power))
        samples.append((monotonic(), mem.used, util.gpu, power.value / 1000))

    def monitor():
        try:
            while not done.wait(period):
                sample()
        except Exception as exc:
            errors.append(exc)

    def energy():
        reading = ct.c_ulonglong()
        rc = lib.nvmlDeviceGetTotalEnergyConsumption(device, ct.byref(reading))
        if rc == 3:  # NVML_ERROR_NOT_SUPPORTED
            return None
        if rc:
            raise RuntimeError(f"GPU energy counter returned NVML status {rc}")
        return reading.value

    checked(lib.nvmlInit_v2)
    try:
        checked(lib.nvmlDeviceGetHandleByUUID, gpu[2].encode("ascii"), ct.byref(device))
        start = energy()
        sample()
        thread = Thread(target=monitor)
        thread.start()
        try:
            yield stats
        finally:
            done.set()
            thread.join()
        sample()
        end = energy()
        if errors:
            raise errors[0]
    finally:
        checked(lib.nvmlShutdown)
    dt = samples[-1][0] - samples[0][0]

    def integral(col):
        return sum((b[0]-a[0]) * (a[col]+b[col]) / 2 for a,b in zip(samples, samples[1:]))

    joules = integral(3) if start is None else (end - start) / 1000
    stats.update(window_s=dt, joules=joules, watts=joules/dt, samples=len(samples),
                 source="sampled" if start is None else "counter",
                 max_used_MiB=max(row[1] for row in samples)/2**20, gpu_pct=integral(2)/dt)
