"""Tests for the UPI simulator.

These are not toy tests — each one verifies a STATISTICAL PROPERTY that
the downstream fraud detector depends on. If a test here fails, the whole
project's premise breaks. Be ready to explain each in interviews.
"""

import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator.generator import (
    DriftConfig,
    MERCHANT_CATEGORIES,
    Transaction,
    UPISimulator,
)

START = datetime(2026, 3, 2, 0, 0, 0)  # a plain Monday, no salary/festival


def make_txns(n=20000, **kwargs) -> list[Transaction]:
    sim = UPISimulator(seed=7, **kwargs)
    return list(sim.stream(START, n))


class TestBasicIntegrity:
    def test_count_and_uniqueness(self):
        txns = make_txns(5000)
        assert len(txns) == 5000
        assert len({t.txn_id for t in txns}) == 5000, "txn ids must be unique"

    def test_amounts_positive_and_skewed(self):
        txns = make_txns(20000)
        amounts = [t.amount for t in txns if not t.is_fraud]
        assert min(amounts) >= 1.0
        mean = sum(amounts) / len(amounts)
        median = sorted(amounts)[len(amounts) // 2]
        # Log-normal signature: mean well above median (right skew)
        assert mean > 1.3 * median, (
            f"expected right-skewed amounts, got mean={mean:.0f} "
            f"median={median:.0f}"
        )

    def test_timestamps_nondecreasing_for_legit_flow(self):
        txns = make_txns(3000, fraud_rate=0.0)
        for a, b in zip(txns, txns[1:]):
            assert b.timestamp >= a.timestamp


class TestBehavioralRealism:
    def test_overnight_trough(self):
        txns = make_txns(30000, fraud_rate=0.0)
        by_hour = Counter(t.timestamp.hour for t in txns)
        overnight = sum(by_hour[h] for h in (2, 3, 4)) / 3
        evening = sum(by_hour[h] for h in (18, 19, 20)) / 3
        assert evening > 3 * overnight, (
            "evening volume should dwarf 2-4am volume"
        )

    def test_habit_dominates_category_choice(self):
        sim = UPISimulator(seed=7, fraud_rate=0.0, n_users=50)
        txns = list(sim.stream(START, 30000))
        by_user_cat = {}
        for t in txns:
            by_user_cat.setdefault(t.user_id, Counter())[t.category] += 1
        # For users with enough activity, their top-3 categories should
        # cover most of their spending — this is the 'normal' that
        # deviation features will measure against.
        checked = 0
        for user, cats in by_user_cat.items():
            total = sum(cats.values())
            if total < 200:
                continue
            top3 = sum(c for _, c in cats.most_common(3))
            assert top3 / total > 0.6
            checked += 1
        assert checked > 5, "test needs several active users to be meaningful"

    def test_salary_day_boost(self):
        sim = UPISimulator(seed=7, fraud_rate=0.0)
        normal_day = list(sim.stream(datetime(2026, 3, 10, 9), 5000))
        sim2 = UPISimulator(seed=7, fraud_rate=0.0)
        salary_day = list(sim2.stream(datetime(2026, 3, 1, 9), 5000))
        avg = lambda ts: sum(t.amount for t in ts) / len(ts)
        assert avg(salary_day) > 1.1 * avg(normal_day)


class TestFraudInjection:
    def test_fraud_present_and_labeled(self):
        txns = make_txns(40000, fraud_rate=0.004)
        fraud = [t for t in txns if t.is_fraud]
        assert 0 < len(fraud) < 0.05 * len(txns)
        assert all(t.fraud_type is not None for t in fraud)
        kinds = {t.fraud_type for t in fraud}
        assert {"ACCOUNT_TAKEOVER", "CARD_TESTING"} <= kinds

    def test_takeover_signature(self):
        txns = make_txns(60000, fraud_rate=0.006)
        takeovers = [t for t in txns if t.fraud_type == "ACCOUNT_TAKEOVER"]
        legit = [t for t in txns if not t.is_fraud]
        assert takeovers, "need takeover samples"
        avg_f = sum(t.amount for t in takeovers) / len(takeovers)
        avg_l = sum(t.amount for t in legit) / len(legit)
        assert avg_f > 5 * avg_l, "takeovers must be high-value outliers"

    def test_card_testing_signature(self):
        txns = make_txns(60000, fraud_rate=0.006)
        probes = [t for t in txns if t.fraud_type == "CARD_TESTING"]
        assert probes
        assert max(t.amount for t in probes) <= 15.0
        # probes arrive in rapid bursts: consecutive gaps of seconds
        by_time = sorted(probes, key=lambda t: t.timestamp)
        gaps = [
            (b.timestamp - a.timestamp).total_seconds()
            for a, b in zip(by_time, by_time[1:])
        ]
        assert sorted(gaps)[len(gaps) // 2] < 60


class TestDriftHook:
    def test_drift_changes_takeover_amounts(self):
        drift_at = START + timedelta(days=1)
        sim = UPISimulator(
            seed=7, fraud_rate=0.008,
            drift=DriftConfig(start_time=drift_at,
                              takeover_amount_factor=0.4,
                              takeover_odd_hours=False),
        )
        txns = list(sim.stream(START, 70000))
        pre = [t.amount for t in txns
               if t.fraud_type == "ACCOUNT_TAKEOVER" and t.timestamp < drift_at]
        post = [t.amount for t in txns
                if t.fraud_type == "ACCOUNT_TAKEOVER" and t.timestamp >= drift_at]
        assert pre and post, "need takeovers on both sides of drift point"
        avg = lambda xs: sum(xs) / len(xs)
        assert avg(post) < 0.65 * avg(pre), (
            "post-drift takeovers should be markedly smaller — this is the "
            "adaptation our detector must catch"
        )


class TestDeterminism:
    def test_same_seed_same_stream(self):
        a = [t.txn_id for t in make_txns(2000)]
        b = [t.txn_id for t in make_txns(2000)]
        assert a == b, "seeded runs must be reproducible for benchmarking"
