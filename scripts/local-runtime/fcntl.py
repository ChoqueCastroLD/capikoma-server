"""fcntl's flock on Windows, for the pipeline's lock files (the local runtime puts it in site-packages; Linux has the real one).

A lock is the file's first byte, held by msvcrt.locking: shared locks are exclusive here, which only makes readers wait.
"""
import msvcrt
import os
import time

LOCK_SH = 1
LOCK_EX = 2
LOCK_NB = 4
LOCK_UN = 8


def flock(fd, op):
    fd = fd if isinstance(fd, int) else fd.fileno()
    at = os.lseek(fd, 0, os.SEEK_CUR)
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        if op & LOCK_UN:
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if op & LOCK_NB:
                    raise BlockingIOError(11, 'locked')
                time.sleep(0.05)
    finally:
        os.lseek(fd, at, os.SEEK_SET)
