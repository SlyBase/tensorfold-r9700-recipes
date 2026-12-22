"""Pin TensorFold's n-gram table in RAM via mmap(MAP_SHARED, PROT_READ) + mlock(2).

Prevents ZFS arc_prune and prompt-cache anon pressure from evicting the table
by moving its pages into LRU_UNEVICTABLE. Requires LimitMEMLOCK=infinity and
lxc.prlimit.memlock: unlimited on unprivileged LXC hosts.
"""
import ctypes
import errno
import mmap
import os
import resource
import signal
import sys
import threading
import time

CHUNK_BYTES = 256 << 20
MAP_FAILED = ctypes.c_void_p(-1).value


def load_libc():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mlock.restype = ctypes.c_int
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    return libc


def main():
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} PATH")
    path = sys.argv[1]
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    libc = load_libc()
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size <= 0:
            sys.exit(f"ngram-pin: empty file: {path}")
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
        if not addr or addr == MAP_FAILED:
            err = ctypes.get_errno()
            sys.exit(f"ngram-pin: mmap failed for {path}: {os.strerror(err)}")

    try:
        t0 = time.monotonic()
        for off in range(0, size, CHUNK_BYTES):
            if stop.is_set():
                return
            chunk = min(CHUNK_BYTES, size - off)
            if libc.mlock(ctypes.c_void_p(addr + off), chunk) != 0:
                err = ctypes.get_errno()
                soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                hint = (
                    f" (RLIMIT_MEMLOCK soft={soft}, hard={hard}; "
                    "check lxc.prlimit.memlock: unlimited and LimitMEMLOCK=infinity)"
                    if err in (errno.ENOMEM, errno.EPERM)
                    else ""
                )
                sys.exit(f"ngram-pin: mlock failed at {off >> 20}/{size >> 20} MiB: {os.strerror(err)}{hint}")
        print(f"ngram-pin: locked {size >> 20} MiB in {time.monotonic() - t0:.1f} s", flush=True)
        stop.wait()
    finally:
        libc.munmap(ctypes.c_void_p(addr), size)


if __name__ == "__main__":
    main()
