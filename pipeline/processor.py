"""
The stream processor: consumes from the broker, featurizes, scores,
raises alerts, feeds the drift monitor, and triggers retraining.

IDEMPOTENCY (the partner of at-least-once delivery): the broker may
redeliver a message after a crash-before-commit. We keep a bounded set of
seen txn_ids per partition; duplicates are skipped. Result: at-least-once
delivery + idempotent processing = effectively-once OUTCOMES, which is
the standard production pattern (true exactly-once needs transactional
offset+effect commits).

LATENCY is measured per transaction (feature computation + model score),
because in payments the fraud decision sits inside the authorization
path — the p99 of THIS number is what a payments company cares about.
"""

from __future__ import annotations

import time
import numpy as np
from collections import deque

from pipeline.features import FeatureEngine, FEATURE_NAMES
from pipeline.model import FraudModel, DriftMonitor, champion_challenger
from stream.broker import PartitionedBroker


class Processor:
    def __init__(self, broker: PartitionedBroker, model: FraudModel,
                 group: str = "fraud-scorer", alert_threshold: float = 0.5,
                 drift_monitor: DriftMonitor | None = None,
                 retrain_buffer: int = 20000):
        self.broker = broker
        self.model = model
        self.group = group
        self.alert_threshold = alert_threshold
        self.engine = FeatureEngine()
        self.drift = drift_monitor
        self.alerts: list[dict] = []
        self.latencies_us: list[float] = []
        self.seen: list[deque] = [deque(maxlen=50_000) for _ in range(broker.n)]
        self.seen_sets: list[set] = [set() for _ in range(broker.n)]
        # labeled ring buffer for retraining (labels are 'delayed' —
        # in the experiment we reveal them after a lag)
        self.labeled_X: deque = deque(maxlen=retrain_buffer)
        self.labeled_y: deque = deque(maxlen=retrain_buffer)
        self.retrain_events: list[dict] = []

    # ------------------------------------------------------------ dedupe --
    def _is_dup(self, partition: int, txn_id: str) -> bool:
        s = self.seen_sets[partition]
        if txn_id in s:
            return True
        dq = self.seen[partition]
        if len(dq) == dq.maxlen:
            s.discard(dq[0])
        dq.append(txn_id)
        s.add(txn_id)
        return False

    # ----------------------------------------------------------- process --
    def drain_partition(self, partition: int, batch: int = 500) -> int:
        """Process one batch from a partition. Returns records handled."""
        msgs = self.broker.poll(self.group, partition, max_records=batch)
        if not msgs:
            return 0
        for m in msgs:
            txn = m.value
            if self._is_dup(partition, txn["txn_id"]):
                continue
            t0 = time.perf_counter()
            x = self.engine.process(txn)
            score = self.model.score(x) if self.model.trained else 0.0
            self.latencies_us.append((time.perf_counter() - t0) * 1e6)
            if score >= self.alert_threshold:
                self.alerts.append({"txn_id": txn["txn_id"], "score": score,
                                    "fraud_type": txn.get("fraud_type")})
            if self.drift:
                self.drift.observe(x)
            # delayed label arrival is simulated by the experiment harness
            txn["_features"] = x
            txn["_score"] = score
        # commit AFTER processing the whole batch (at-least-once)
        self.broker.commit(self.group, partition, msgs[-1].offset)
        return len(msgs)

    def drain_all(self) -> int:
        return sum(self.drain_partition(p) for p in range(self.broker.n))

    # ------------------------------------------------------ label + drift --
    def add_labels(self, X: list[list[float]], y: list[int]):
        self.labeled_X.extend(X)
        self.labeled_y.extend(y)

    def maybe_retrain(self) -> dict | None:
        """Called periodically. If drift detected, run champion/challenger."""
        if not self.drift:
            return None
        verdict = self.drift.check()
        if not verdict["drifted"]:
            return None
        X = np.asarray(self.labeled_X)
        y = np.asarray(self.labeled_y)
        new_model, report = champion_challenger(self.model, X, y)
        report["psi_top"] = sorted(verdict["psi"].items(),
                                   key=lambda kv: -kv[1])[:3]
        self.model = new_model
        if report.get("promoted"):
            self.drift.promote_current_to_reference()
        self.retrain_events.append(report)
        return report

    # ------------------------------------------------------------ metrics --
    def latency_percentiles(self) -> dict:
        if not self.latencies_us:
            return {}
        a = np.asarray(self.latencies_us)
        return {f"p{q}": round(float(np.percentile(a, q)), 1)
                for q in (50, 95, 99)}
