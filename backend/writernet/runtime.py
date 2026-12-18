"""Conservative CPU thread defaults; overridable for local hardware."""
import os
import threading

_lock = threading.Lock()
_configured = False

def configure_torch(torch):
    global _configured
    with _lock:
        if _configured:
            return
        available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        threads = max(1, int(os.getenv('WRITERNET_CPU_THREADS', str(min(4, available)))))
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # another consumer may already have started parallel work
        _configured = True
