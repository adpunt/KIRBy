"""Private files written by the Papers pretraining workers."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat


def _directories(path, *, create):
    """Check each component before creating or entering the next one."""
    for folder in (*reversed(path.parents), path):
        try:
            info = folder.lstat()
        except FileNotFoundError:
            if not create:
                return False
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError:
                # Another worker may have created this level.
                pass
            info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f'Expected a private pretraining directory at {folder}')
    return True


def directory(path):
    """Check the output directory and create missing parents without following links."""
    path = Path(path)
    _directories(path, create=True)
    return path


def has_directory(path):
    """An absent build directory is safe. A dangling link is not."""
    return _directories(Path(path), create=False)


def _regular(path, info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f'Expected a private pretraining file at {path}')


def file(path):
    """Validate a private output or restart file without creating anything."""
    path = Path(path)
    if has_directory(path.parent):
        try:
            info = path.lstat()
        except FileNotFoundError:
            return path
        _regular(path, info)
    return path


def _verify(path, fd):
    info = os.fstat(fd)
    _regular(path, info)
    if not os.path.samestat(info, file(path).lstat()):
        raise ValueError(f'Pretraining file changed while opening or locking {path}')


def open_file(path, mode):
    """Verify the open file before reading or truncating a previous attempt."""
    path = file(path)

    def opener(name, flags):
        flags_safe = (flags & ~os.O_TRUNC) | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(name, flags_safe, 0o600)
        try:
            _verify(path, fd)
            if flags & os.O_TRUNC:
                os.ftruncate(fd, 0)
        except BaseException:
            os.close(fd)
            raise
        return fd

    return open(path, mode, opener=opener)


@contextmanager
def locked(path):
    """Wait for the worker that owns this private lock, then check its identity again."""
    path = Path(path)
    directory(path.parent)
    with open_file(path, 'a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _verify(path, lock.fileno())
        yield
