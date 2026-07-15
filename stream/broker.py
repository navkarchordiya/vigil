"""
Phase 2: Streaming backbone — a Kafka-style partitioned log, minimal but real.

WHY BUILD THIS INSTEAD OF JUST IMPORTING KAFKA?
The interview value is in understanding the semantics. This broker
implements the three ideas every streaming interview probes:

1. PARTITIONING BY KEY. Messages with the same key (user_id) always land
   in the same partition, so one consumer sees ALL of a user's activity
   in order. Without this, sliding-window features per user would be
   scattered across consumers and computed wrong. This is the single most
   important design decision in the pipeline.

2. OFFSETS + MANUAL COMMIT = AT-LEAST-ONCE. A consumer reads, processes,
   THEN commits its offset. If it crashes mid-processing, the message is
   redelivered after restart — never silently lost. The cost: possible
   duplicates, which is why the processor must be IDEMPOTENT (Phase 3).
   (Commit-before-process would give at-most-once: no duplicates, but
   crashes lose messages. Exactly-once requires atomically committing
   offset + side effects together — much harder; we do at-least-once +
   idempotent processing, which is the standard industry pattern.)

3. BOUNDED QUEUES = BACKPRESSURE. If consumers fall behind, produce()
   blocks rather than letting memory grow without limit. Slow consumers
   slow the producer — the system degrades gracefully instead of dying.

The API mirrors Redis Streams / Kafka closely enough that swapping in a
real broker is a ~50 line change (see BrokerInterface).
"""

from __future__ import annotations

import threading
import zlib
from dataclasses import dataclass
from typing import Optional


@dataclass
class Message:
    partition: int
    offset: int
    key: str
    value: dict


class PartitionedBroker:
    def __init__(self, n_partitions: int = 8, max_len_per_partition: int = 100_000):
        self.n = n_partitions
        self.max_len = max_len_per_partition
        self._logs: list[list[Message]] = [[] for _ in range(self.n)]
        self._locks = [threading.Condition() for _ in range(self.n)]
        # committed offsets: group -> partition -> next offset to read
        self._commits: dict[str, list[int]] = {}
        self._gc_floor = [0] * self.n  # offsets below this are truncated

    # ---------------------------------------------------------- producing --
    def partition_for(self, key: str) -> int:
        # crc32, not hash(): Python's hash() is salted per-process, which
        # would route the same user to different partitions across restarts.
        return zlib.crc32(key.encode()) % self.n

    def produce(self, key: str, value: dict, timeout: float = 5.0) -> Message:
        p = self.partition_for(key)
        cond = self._locks[p]
        with cond:
            # BACKPRESSURE: block while partition is full
            def has_room():
                return len(self._logs[p]) < self.max_len
            if not cond.wait_for(has_room, timeout=timeout):
                raise TimeoutError(f"partition {p} full — consumers too slow")
            offset = self._gc_floor[p] + len(self._logs[p])
            msg = Message(p, offset, key, value)
            self._logs[p].append(msg)
            cond.notify_all()
            return msg

    # ---------------------------------------------------------- consuming --
    def _ensure_group(self, group: str):
        if group not in self._commits:
            self._commits[group] = [0] * self.n

    def poll(self, group: str, partition: int, max_records: int = 100,
             timeout: float = 0.1) -> list[Message]:
        """Read from last committed offset. Re-polling before commit
        returns the same records — that's what makes redelivery work."""
        self._ensure_group(group)
        cond = self._locks[partition]
        with cond:
            start = self._commits[group][partition]
            def available():
                return self._gc_floor[partition] + len(self._logs[partition]) > start
            cond.wait_for(available, timeout=timeout)
            lo = max(start, self._gc_floor[partition])
            idx = lo - self._gc_floor[partition]
            return self._logs[partition][idx: idx + max_records]

    def commit(self, group: str, partition: int, offset: int):
        """Mark everything up to and including `offset` as processed."""
        self._ensure_group(group)
        with self._locks[partition]:
            self._commits[group][partition] = max(
                self._commits[group][partition], offset + 1)
            self._maybe_gc(partition)
            self._locks[partition].notify_all()

    def lag(self, group: str) -> int:
        self._ensure_group(group)
        return sum(
            self._gc_floor[p] + len(self._logs[p]) - self._commits[group][p]
            for p in range(self.n)
        )

    # --------------------------------------------------------------- gc ---
    def _maybe_gc(self, p: int):
        """Truncate records all groups have committed (like Kafka retention)."""
        if not self._commits:
            return
        floor = min(c[p] for c in self._commits.values())
        drop = floor - self._gc_floor[p]
        if drop > 1000:  # amortize
            self._logs[p] = self._logs[p][drop:]
            self._gc_floor[p] = floor
