"""Keep TensorFold's mmapped n-gram table in the page cache: wait until the server answers, then read one byte of
every page of the table through a mapping.

Why: on ZFS the engine's own read-ahead (pread) fills the ARC, not the Linux page cache that the engine's mmap
uses, and the weights load evicts a warm-up done before start. Cold rows then cost major page faults on every new
prompt (BetterBench 0.6.1 prefill 2K: 2,529 -> 9,256 tok/s, 8K: 5,252 -> 11,136 tok/s on the R9700 LXC).

Usage: ngram-warm.py URL TABLE [TIMEOUT_S]   e.g. ngram-warm.py http://127.0.0.1:8080 /path/to/models/.../ngram_embedding.safetensors
"""
import mmap
import sys
import time
import urllib.request


def wait_up(url, timeout_s):
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(2)
    return False


def touch(path):
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ) as m:
        s = 0
        for i in range(0, len(m), mmap.PAGESIZE):
            s += m[i]
        return len(m)


if __name__ == "__main__":
    url, table = sys.argv[1], sys.argv[2]
    timeout_s = float(sys.argv[3]) if len(sys.argv) > 3 else 300
    if not wait_up(url, timeout_s):
        sys.exit(f"ngram-warm: {url} did not answer within {timeout_s:.0f} s")
    t = time.time()
    n = touch(table)
    print(f"ngram-warm: {n >> 20} MiB in page cache after {time.time() - t:.1f} s")
