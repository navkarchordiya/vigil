"""Tests for the streaming pipeline. Each verifies a semantic guarantee
the system's correctness depends on — know what breaks if each fails."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stream.broker import PartitionedBroker
from pipeline.features import FeatureEngine, FEATURE_NAMES
from pipeline.model import psi, FraudModel, DriftMonitor


class TestBroker:
    def test_same_key_same_partition(self):
        b = PartitionedBroker(n_partitions=8)
        ps = {b.partition_for("user-42") for _ in range(100)}
        assert len(ps) == 1, "key routing must be deterministic"

    def test_order_preserved_within_partition(self):
        b = PartitionedBroker(n_partitions=4)
        for i in range(50):
            b.produce("alice", {"i": i})
        msgs = b.poll("g", b.partition_for("alice"), max_records=50)
        assert [m.value["i"] for m in msgs] == list(range(50))

    def test_redelivery_before_commit(self):
        """The heart of at-least-once: uncommitted reads repeat."""
        b = PartitionedBroker(n_partitions=1)
        b.produce("k", {"i": 0})
        first = b.poll("g", 0)
        again = b.poll("g", 0)          # crash-before-commit simulation
        assert [m.offset for m in first] == [m.offset for m in again]
        b.commit("g", 0, first[-1].offset)
        assert b.poll("g", 0, timeout=0.01) == []

    def test_independent_consumer_groups(self):
        b = PartitionedBroker(n_partitions=1)
        b.produce("k", {"i": 0})
        b.commit("g1", 0, 0)
        assert b.poll("g1", 0, timeout=0.01) == []
        assert len(b.poll("g2", 0)) == 1, "g2 has its own offsets"

    def test_backpressure_blocks_producer(self):
        b = PartitionedBroker(n_partitions=1, max_len_per_partition=5)
        for i in range(5):
            b.produce("k", {"i": i})
        import pytest
        with pytest.raises(TimeoutError):
            b.produce("k", {"i": 99}, timeout=0.05)


class TestFeatureEngine:
    def _txn(self, ts, user="u1", amount=100.0, device="d1",
             city="Indore", category="groceries", payee="m1"):
        return {"txn_id": f"t{ts.timestamp()}", "timestamp": ts.isoformat(),
                "user_id": user, "payee_id": payee, "amount": amount,
                "category": category, "city": city, "device_id": device}

    def test_velocity_counts_window(self):
        e = FeatureEngine()
        t0 = datetime(2026, 3, 2, 10, 0)
        for k in range(4):
            x = e.process(self._txn(t0 + timedelta(seconds=30 * k)))
        # 4th txn sees 3 predecessors in both windows
        i5, i1h = FEATURE_NAMES.index("velocity_5m"), FEATURE_NAMES.index("velocity_1h")
        assert x[i5] == 3.0 and x[i1h] == 3.0
        # 2 hours later, window is empty again
        x = e.process(self._txn(t0 + timedelta(hours=2)))
        assert x[i1h] == 0.0

    def test_zscore_flags_outlier_amount(self):
        e = FeatureEngine()
        t0 = datetime(2026, 3, 2, 10, 0)
        for k in range(20):
            e.process(self._txn(t0 + timedelta(minutes=k), amount=100.0 + k))
        x = e.process(self._txn(t0 + timedelta(minutes=30), amount=20000.0))
        z = x[FEATURE_NAMES.index("amount_zscore")]
        assert z >= 5.0, f"20k after ~100s must be extreme, got z={z}"

    def test_new_device_and_city_mismatch(self):
        e = FeatureEngine()
        t0 = datetime(2026, 3, 2, 10, 0)
        for k in range(10):
            e.process(self._txn(t0 + timedelta(minutes=k)))
        x = e.process(self._txn(t0 + timedelta(minutes=20),
                                device="attacker", city="Delhi"))
        assert x[FEATURE_NAMES.index("new_device")] == 1.0
        assert x[FEATURE_NAMES.index("city_mismatch")] == 1.0

    def test_no_self_leakage(self):
        """Features must describe the world BEFORE the txn (else the txn
        explains itself and training metrics are a lie)."""
        e = FeatureEngine()
        t0 = datetime(2026, 3, 2, 10, 0)
        x = e.process(self._txn(t0, device="d-first"))
        assert x[FEATURE_NAMES.index("velocity_1h")] == 0.0
        assert x[FEATURE_NAMES.index("new_device")] == 0.0  # no baseline yet


class TestDrift:
    def test_psi_zero_for_same_distribution(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
        assert psi(a, b) < 0.05

    def test_psi_large_for_shifted_distribution(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 1, 5000), rng.normal(1.5, 1, 5000)
        assert psi(a, b) > 0.25

    def test_monitor_fires_on_injected_shift(self):
        rng = np.random.default_rng(0)
        names = ["f0", "f1"]
        m = DriftMonitor(names, window=2000, threshold=0.25)
        m.set_reference(rng.normal(0, 1, (2000, 2)).tolist())
        for row in rng.normal((2.0, 0.0), 1, (2000, 2)):
            m.observe(list(row))
        v = m.check()
        assert v["drifted"] and v["psi"]["f0"] > 0.25 > v["psi"]["f1"]


class TestModel:
    def test_model_separates_synthetic_fraud(self):
        rng = np.random.default_rng(0)
        X0 = rng.normal(0, 1, (3000, 4))
        X1 = rng.normal(2, 1, (150, 4))
        X = np.vstack([X0, X1])
        y = np.array([0] * 3000 + [1] * 150)
        idx = rng.permutation(len(y))
        X, y = X[idx], y[idx]
        m = FraudModel().train(X[:2500], y[:2500])
        assert m.evaluate(X[2500:], y[2500:])["auc"] > 0.9
