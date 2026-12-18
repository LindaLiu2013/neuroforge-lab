"""Linux-only static inspection of two plain integer lists. Never unpickle."""

import ctypes as c
import json
import pickletools
import resource
import sys


def isolate():
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x50001))
    if not ctx:
        raise RuntimeError("seccomp unavailable")
    for name in b"read write close fstat lseek brk mmap munmap mremap mprotect madvise futex exit exit_group rt_sigreturn".split():
        nr = lib.seccomp_syscall_resolve_name(name)
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):
            raise RuntimeError("seccomp rule")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp load")


def inspect(stream):
    ops = iter(pickletools.genops(stream))
    ids = {}
    for op, key, _ in ops:
        if not isinstance(key, str) or key not in (
            "frame_id_list",
            "mocap_frame_id_list",
        ):
            continue
        token = next(ops)[0].name
        if token in ("MEMOIZE", "BINPUT", "LONG_BINPUT"):
            token = next(ops)[0].name
        if key in ids or token != "EMPTY_LIST":
            raise ValueError("unexpected field")
        values = ids[key] = []
        for code, value, _ in ops:
            if code.name in ("MEMOIZE", "BINPUT", "LONG_BINPUT", "MARK"):
                continue
            if code.name in ("APPENDS", "APPEND"):
                if code.name == "APPEND" or len(values) % 1000:
                    break
                continue
            if (
                code.name not in ("BININT", "BININT1", "BININT2")
                or len(values) >= 100000
            ):
                raise ValueError(code.name)
            values.append(value)
        if len(ids) == 2:
            return ids
    raise ValueError("missing ID lists")


if __name__ == "__main__":
    isolate()
    print(json.dumps(inspect(sys.stdin.buffer)))
