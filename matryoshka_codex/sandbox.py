"""Run this project with Landlock filesystem restrictions and no network sockets."""

import ctypes as ct
import errno
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PYTHON = Path(sys.executable).resolve()
READ = (1 << 0) | (1 << 2) | (1 << 3)


class Ruleset(ct.Structure):
    _fields_ = [('fs', ct.c_uint64), ('net', ct.c_uint64)]


class PathRule(ct.Structure):
    _pack_ = 1
    _fields_ = [('access', ct.c_uint64), ('parent_fd', ct.c_int32)]


def restrict():
    libc = ct.CDLL(None, use_errno=True)

    def syscall(*args):
        result = libc.syscall(*args)
        if result < 0:
            error = ct.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    abi = syscall(444, 0, 0, 1)
    if abi < 4:
        raise RuntimeError('Landlock ABI 4 or newer is required')
    fs_mask = (1 << (16 if abi >= 5 else 15)) - 1
    rules = Ruleset(fs_mask, 3)
    fd = syscall(444, ct.byref(rules), ct.sizeof(rules), 0)

    def allow(path, access):
        if path.exists():
            handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access, handle)
                syscall(445, fd, 1, ct.byref(rule), 0)
            finally:
                os.close(handle)

    for path in ('/usr', '/lib', '/lib64', '/etc', '/sys'):
        allow(Path(path), READ)
    allow(Path('/proc/cpuinfo'), 1 << 2)
    allow(PYTHON.parent.parent, READ)
    for path in ('/dev/null', '/dev/urandom', '/dev/random', '/dev/zero'):
        allow(Path(path), (1 << 1) | (1 << 2))
    allow(ROOT, fs_mask)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        error = ct.get_errno()
        raise OSError(error, os.strerror(error))
    syscall(446, fd, 0)
    os.close(fd)

    seccomp = ct.CDLL('libseccomp.so.2')
    seccomp.seccomp_init.argtypes = [ct.c_uint32]
    seccomp.seccomp_init.restype = ct.c_void_p
    seccomp.seccomp_rule_add.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    seccomp.seccomp_load.argtypes = [ct.c_void_p]
    seccomp.seccomp_release.argtypes = [ct.c_void_p]
    context = seccomp.seccomp_init(0x7fff0000)
    if not context:
        raise RuntimeError('Could not create network filter')
    for name in (b'socket', b'connect'):
        number = seccomp.seccomp_syscall_resolve_name(name)
        if seccomp.seccomp_rule_add(context, 0x00050000 | errno.EPERM, number, 0) != 0:
            raise RuntimeError('Could not configure network filter')
    if seccomp.seccomp_load(context) != 0:
        raise RuntimeError('Could not apply network filter')
    seccomp.seccomp_release(context)


def main():
    (ROOT / 'scratch' / 'tmp').mkdir(parents=True, exist_ok=True)
    restrict()
    os.chdir(ROOT)
    if len(sys.argv) == 3 and sys.argv[1] == '--check':
        try:
            with open(sys.argv[2], 'rb'):
                raise RuntimeError('External file was accessible')
        except OSError as exc:
            if exc.errno != errno.EACCES:
                raise
        import socket
        try:
            socket.socket()
        except PermissionError:
            pass
        else:
            raise RuntimeError('Socket creation was accessible')
        (ROOT / 'scratch' / 'isolation_check.txt').write_text('External file and socket access blocked.\n')
        print('External file access and network sockets blocked. Local output access available.')
        return
    for name in ('PYTHONPATH', 'PYTHONHOME', 'LD_PRELOAD'):
        os.environ.pop(name, None)
    os.environ.update(TMPDIR=str(ROOT / 'scratch' / 'tmp'), HOME=str(ROOT),
                      __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
                      LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
                      MESA_SHADER_CACHE_DISABLE='true', LP_NUM_THREADS='12', OPENBLAS_NUM_THREADS='1')
    os.execv(PYTHON, [str(PYTHON), str(ROOT / 'render.py'), *sys.argv[1:]])


if __name__ == '__main__':
    main()
