"""Advisory single-writer locks for dataset downloads."""
try:
    from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
except ImportError:
    import msvcrt

    LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4

    def flock(fd, operation):
        import os
        position = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            mode = msvcrt.LK_UNLCK if operation == LOCK_UN else msvcrt.LK_NBLCK
            msvcrt.locking(fd, mode, 1)
        finally:
            os.lseek(fd, position, os.SEEK_SET)
