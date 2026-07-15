"""
Phase 3: Sliding-window feature engine.

CORE IDEA: a single transaction is rarely provable fraud; PATTERNS are.
This engine maintains per-user state (recent transactions, known devices,
amount history) and converts each incoming transaction into a numeric
feature vector that captures "how unusual is this, for THIS user, right now?"

Each feature exists to catch a specific fraud archetype from the simulator:

  velocity_5m, velocity_1h   -> CARD_TESTING (rapid bursts)
  amount_zscore              -> ACCOUNT_TAKEOVER (values far above habit)
  new_device, city_mismatch  -> ACCOUNT_TAKEOVER (attacker's phone, city)
  odd_hour                   -> ACCOUNT_TAKEOVER (3am transfers)
  p2p_burst_ratio            -> MERCHANT_COLLUSION / TAKEOVER (transfer rings)
  payee_novelty              -> TAKEOVER/COLLUSION (money to strangers)

DESIGN NOTES (interview material):
- State is per-user and every transaction for a user arrives at the same
  consumer (broker partitions by user_id) — so no cross-consumer
  coordination or locks are needed. Partitioning choice enables the
  feature design. This is the answer to "how does this scale?": add
  partitions + consumers; state shards along with the keys.
- Windows use deques with timestamp eviction: O(1) amortized per event.
- Welford's online algorithm gives running mean/std of amounts in O(1)
  memory — no storing full history per user.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

FEATURE_NAMES = [
    "amount_log", "amount_zscore", "velocity_5m", "velocity_1h",
    "new_device", "city_mismatch", "odd_hour", "p2p_burst_ratio",
    "payee_novelty", "seconds_since_last",
]


@dataclass
class _UserState:
    recent: deque = field(default_factory=deque)       # (ts, category, payee)
    devices: set = field(default_factory=set)
    cities: dict = field(default_factory=dict)          # city -> count
    payees: set = field(default_factory=set)
    n: int = 0                                          # Welford
    mean: float = 0.0
    m2: float = 0.0
    last_ts: datetime | None = None

    def update_amount(self, x: float):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0

    def home_city(self) -> str | None:
        return max(self.cities, key=self.cities.get) if self.cities else None


class FeatureEngine:
    def __init__(self):
        self.users: dict[str, _UserState] = {}

    def process(self, txn: dict) -> list[float]:
        """Compute features for txn, THEN absorb it into state.
        Order matters: features must describe the world *before* this
        transaction, else the transaction explains itself (leakage)."""
        u = self.users.setdefault(txn["user_id"], _UserState())
        ts = datetime.fromisoformat(txn["timestamp"])

        # ---- evict expired window entries ----
        cutoff = ts - timedelta(hours=1)
        while u.recent and u.recent[0][0] < cutoff:
            u.recent.popleft()

        five_min_ago = ts - timedelta(minutes=5)
        velocity_5m = sum(1 for t, _, _ in u.recent if t >= five_min_ago)
        velocity_1h = len(u.recent)

        amount = txn["amount"]
        z = (amount - u.mean) / u.std if u.n > 5 and u.std > 0 else 0.0

        new_device = 0.0 if txn["device_id"] in u.devices else 1.0
        if u.n == 0:
            new_device = 0.0  # first ever txn: no baseline, don't penalize

        home = u.home_city()
        city_mismatch = 1.0 if (home and txn["city"] != home) else 0.0
        odd_hour = 1.0 if ts.hour in (1, 2, 3, 4, 5) else 0.0

        recent_p2p = sum(1 for _, c, _ in u.recent if c == "p2p_transfer")
        p2p_burst_ratio = (recent_p2p / velocity_1h) if velocity_1h else 0.0

        payee_novelty = 0.0 if txn["payee_id"] in u.payees else 1.0
        gap = (ts - u.last_ts).total_seconds() if u.last_ts else 3600.0
        seconds_since_last = min(gap, 3600.0)

        features = [
            math.log1p(amount), min(max(z, -10), 10),
            float(velocity_5m), float(velocity_1h),
            new_device, city_mismatch, odd_hour,
            p2p_burst_ratio, payee_novelty, seconds_since_last,
        ]

        # ---- absorb txn into state (after featurization) ----
        u.recent.append((ts, txn["category"], txn["payee_id"]))
        u.devices.add(txn["device_id"])
        u.cities[txn["city"]] = u.cities.get(txn["city"], 0) + 1
        u.payees.add(txn["payee_id"])
        u.update_amount(amount)
        u.last_ts = ts
        return features
