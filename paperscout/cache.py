"""A small in-memory cache shared by every visitor."""

import threading
import time
from collections import OrderedDict
from concurrent.futures import Future

from . import config


class Cache:
    """Keeps the most recently used values for a while. If two visitors need the same value at once, it is made once."""

    def __init__(self, size: int):
        self.size = size
        self._lock = threading.Lock()
        self._items: OrderedDict = OrderedDict()  # key -> (time made, value)
        self._making: dict = {}

    def get(self, key, make, keep=lambda value: True):
        """The stored value, or the result of make(). Errors, and values that fail `keep`, are not stored."""
        with self._lock:
            made, value = self._items.get(key, (0, None))
            if key in self._items and time.time() - made < config.CACHE_SECONDS:
                self._items.move_to_end(key)
                return value
            waiting = self._making.get(key)
            if waiting is None:
                future = self._making[key] = Future()
        if waiting is not None:
            return waiting.result()
        try:
            value = make()
        except BaseException as error:
            with self._lock:
                self._making.pop(key, None)
            future.set_exception(error)
            raise
        with self._lock:
            if keep(value) and config.CACHE_SECONDS:
                self._items[key] = (time.time(), value)
                self._items.move_to_end(key)
                while len(self._items) > self.size:
                    self._items.popitem(last=False)
            self._making.pop(key, None)
        future.set_result(value)
        return value

    def has(self, key) -> bool:
        with self._lock:
            return key in self._items and time.time() - self._items[key][0] < config.CACHE_SECONDS

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
