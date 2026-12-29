"""Linux-only launcher for local scoring. Deny network sockets and connections for this job and its children."""

import os
import sys


def restrict_network():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("The local-only launcher requires Linux with libseccomp")
    import ctypes as ct
    import errno

    lib = ct.CDLL("libseccomp.so.2")
    p = ct.c_void_p
    lib.seccomp_init.argtypes = [ct.c_uint32]
    lib.seccomp_init.restype = p
    lib.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ct.c_int
    lib.seccomp_rule_add.argtypes = [p, ct.c_uint32, ct.c_int, ct.c_uint]
    lib.seccomp_rule_add.restype = ct.c_int
    lib.seccomp_load.argtypes = [p]
    lib.seccomp_load.restype = ct.c_int
    lib.seccomp_release.argtypes = [p]
    ctx = lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("Network restriction unavailable")
    for name in (
        b"socket",
        b"connect",
        b"bind",
        b"listen",
        b"accept",
        b"accept4",
        b"io_uring_setup",
    ):
        number = lib.seccomp_syscall_resolve_name(name)
        if (
            number < 0
            or lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0) != 0
        ):
            raise RuntimeError(f"Could not disable {name}")
    if lib.seccomp_load(ctx) != 0:
        raise RuntimeError("Cannot load local-only rules")
    lib.seccomp_release(ctx)
    import socket

    for fam in [socket.AF_INET, socket.AF_INET6]:
        try:
            socket.socket(fam).close()
        except PermissionError:
            continue
        raise RuntimeError("Network socket unexpectedly available, aborting")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        DO_NOT_TRACK="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )


if __name__ == "__main__":
    restrict_network()
    print(
        "Outbound connections disabled. Local data only.", file=sys.stderr, flush=True
    )
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
