from sys import platform
from typing import Any
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import threading
from itertools import repeat
from queue import Empty, Queue


if platform == 'darwin':
    try:
        mp.set_start_method('fork')
    except RuntimeError:
        pass


def cpu_count():
    return mp.cpu_count()



class ResourceThreadPool:

    def __init__(self, poolsize: int = cpu_count(), per_thread_resources: list[Any] | None = None):
        if poolsize < 1:
            raise ValueError("poolsize must be at least 1")
        self._poolsize = poolsize
        if per_thread_resources is None:
            raise ValueError("per_thread_resources must be a list of resources equal in length to poolsize")
        if len(per_thread_resources) != poolsize:
            raise ValueError("per_thread_resources must be a list of length equal to poolsize")

        self._resource_queue = Queue()
        for resource in per_thread_resources:
            self._resource_queue.put(resource)
        self._thread_local = threading.local()

        self._executor = ThreadPoolExecutor(
            max_workers=poolsize,
            initializer=self._per_thread_init,
        )


    def __enter__(self):
        return self
    

    def __exit__(self, exc_type, exc_value, traceback):
        self._executor.shutdown(wait=True)


    def _per_thread_init(self):
        try:
            self._thread_local.resource = self._resource_queue.get_nowait()
        except Empty as exc:
            raise RuntimeError("No per-thread resource available") from exc


    def func_wrapper(self, args):
        func, args = args[0], args[1:]
        if not hasattr(self._thread_local, "resource"):
            raise RuntimeError("Thread resource was not initialized")
        args = (self._thread_local.resource, *args)
        return func(*args)


    def map(self, func, *args):
        if len(args) == 0:
            raise ValueError("ResourceThreadPool.map requires at least one iterable")
        return list(self._executor.map(self.func_wrapper, zip(repeat(func), *args)))
