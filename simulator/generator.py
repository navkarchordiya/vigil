"""
LedgerStream Phase 1: UPI Transaction Simulator
================================================
Generates a realistic stream of UPI-style payment transactions with
labeled fraud, so the downstream pipeline (Phase 2+) has ground truth
to be evaluated against.

Design decisions (interview-relevant — know these):

1. WHY SIMULATE instead of using only a public dataset?
   Public fraud datasets (IEEE-CIS, PaySim) are static snapshots. Our
   fraud-detection system's headline feature is CONCEPT DRIFT handling,
   which requires control over WHEN and HOW fraud patterns change.
   A simulator gives us that control knob. (We still validate the ML
   model against a public dataset later, so results aren't circular.)

2. WHY LOG-NORMAL amounts?
   Real payment amounts are heavily right-skewed: many small chai/auto
   payments, few large rent/electronics payments. Log-normal captures
   this with two intuitive parameters (median scale, spread). A normal
   distribution would produce negative amounts and no long tail.

3. TEMPORAL REALISM:
   - Hourly curve: low volume 1am-6am, lunch and evening peaks.
   - Salary-day effect: volumes and amounts jump on the 1st and around
     the 7th of each month (common Indian salary credit dates).
   - Festival spikes: configurable dates (e.g., Diwali) with a volume
     multiplier and a shift toward shopping categories.

4. FRAUD ARCHETYPES (each produces a different statistical signature —
   this is what our features must catch):
   - ACCOUNT_TAKEOVER: sudden burst of high-value transfers from a
     hijacked account, often at odd hours, to new payees.
   - CARD_TESTING: rapid sequence of tiny payments probing whether a
     stolen credential works, before a big hit.
   - MERCHANT_COLLUSION: repeated mid-size payments cycling between a
     small set of accounts to launder money.

5. DRIFT HOOK:
   `DriftConfig` lets a later phase say "after timestamp T, account-
   takeover amounts drop 60% and move to normal hours" — i.e., fraudsters
   adapt. The detector that was tuned on old patterns will decay; our
   drift monitor must catch this. This single knob is what turns a
   tutorial project into a research demonstration.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterator, Optional

# ---------------------------------------------------------------------------
# Static reference data
# ---------------------------------------------------------------------------

MERCHANT_CATEGORIES = {
    # category: (weight in normal traffic, median amount INR, spread sigma)
    "groceries":      (0.22, 320.0, 0.70),
    "food_delivery":  (0.16, 280.0, 0.55),
    "transport":      (0.14, 120.0, 0.60),
    "recharge_bills": (0.13, 400.0, 0.65),
    "p2p_transfer":   (0.12, 900.0, 1.10),
    "shopping":       (0.10, 1500.0, 1.00),
    "entertainment":  (0.06, 350.0, 0.60),
    "healthcare":     (0.04, 800.0, 0.90),
    "travel":         (0.03, 3500.0, 0.95),
}

CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
    "Kolkata", "Pune", "Indore", "Jaipur", "Ahmedabad",
]

# Relative transaction volume by hour of day (index 0 = midnight).
# Shape: overnight trough, morning rise, lunch bump, evening peak.
HOURLY_VOLUME = [
    0.15, 0.08, 0.05, 0.04, 0.05, 0.10,  # 00-05
    0.25, 0.45, 0.70, 0.85, 0.90, 1.00,  # 06-11
    1.00, 0.90, 0.80, 0.75, 0.80, 0.95,  # 12-17
    1.00, 1.00, 0.95, 0.80, 0.55, 0.30,  # 18-23
]

SALARY_DAYS = {1, 7}          # day-of-month volume/amount boost
SALARY_MULTIPLIER = 1.6
FESTIVAL_MULTIPLIER = 2.2


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass
class Transaction:
    txn_id: str
    timestamp: datetime
    user_id: str
    payee_id: str
    amount: float
    category: str
    city: str
    device_id: str
    is_fraud: bool
    fraud_type: Optional[str]  # None | ACCOUNT_TAKEOVER | CARD_TESTING | MERCHANT_COLLUSION

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["timestamp"] = self.timestamp.isoformat()
        return d


@dataclass
class UserProfile:
    """A synthetic customer with stable habits — the 'normal' that fraud violates."""
    user_id: str
    home_city: str
    device_id: str
    spend_scale: float                    # personal multiplier on amounts
    active_hours: tuple[int, int]         # habitual window (start, end)
    favorite_categories: list[str]


@dataclass
class DriftConfig:
    """After `start_time`, fraud behavior mutates. Used in Phase 5 to
    demonstrate detection of concept drift."""
    start_time: datetime
    takeover_amount_factor: float = 0.4    # fraudsters go smaller to hide
    takeover_odd_hours: bool = False       # they move into normal hours
    takeover_same_device: bool = True      # malware on victim's own phone
    card_testing_gap_seconds: float = 60.0 # they slow down probing
    card_testing_amounts: tuple = (20.0, 90.0)  # probes blend into small buys


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class UPISimulator:
    def __init__(
        self,
        n_users: int = 2000,
        fraud_rate: float = 0.004,
        festival_dates: Optional[set] = None,
        drift: Optional[DriftConfig] = None,
        seed: int = 42,
    ):
        if not 0.0 <= fraud_rate < 0.5:
            raise ValueError("fraud_rate must be in [0, 0.5)")
        self.rng = random.Random(seed)
        self.fraud_rate = fraud_rate
        self.festival_dates = festival_dates or set()
        self.drift = drift
        self.users = [self._make_user() for _ in range(n_users)]
        self._pending_fraud_burst: list[Transaction] = []


    def _hex(self, n: int) -> str:
        """Seeded hex id — uuid4 would break run-to-run reproducibility,
        which our drift replay experiments depend on."""
        return "".join(self.rng.choice("0123456789abcdef") for _ in range(n))

    # ------------------------------------------------------------- users --
    def _make_user(self) -> UserProfile:
        cats = list(MERCHANT_CATEGORIES)
        weights = [MERCHANT_CATEGORIES[c][0] for c in cats]
        favorites = self.rng.choices(cats, weights=weights, k=3)
        start = self.rng.randint(6, 12)
        return UserProfile(
            user_id=f"U{self._hex(10)}",
            home_city=self.rng.choice(CITIES),
            device_id=f"D{self._hex(10)}",
            spend_scale=self.rng.lognormvariate(0.0, 0.35),
            active_hours=(start, min(23, start + self.rng.randint(10, 15))),
            favorite_categories=favorites,
        )

    # ----------------------------------------------------------- helpers --
    def _volume_multiplier(self, ts: datetime) -> float:
        m = HOURLY_VOLUME[ts.hour]
        if ts.day in SALARY_DAYS:
            m *= SALARY_MULTIPLIER
        if ts.date() in self.festival_dates:
            m *= FESTIVAL_MULTIPLIER
        return m

    def _sample_amount(self, category: str, user: UserProfile, ts: datetime) -> float:
        _, median, sigma = MERCHANT_CATEGORIES[category]
        mu = math.log(median)
        amount = self.rng.lognormvariate(mu, sigma) * user.spend_scale
        if ts.day in SALARY_DAYS:
            amount *= 1.25  # people spend bigger right after salary
        return round(max(1.0, amount), 2)

    def _drift_active(self, ts: datetime) -> bool:
        return self.drift is not None and ts >= self.drift.start_time

    # ------------------------------------------------------ legit traffic --
    def _legit_transaction(self, ts: datetime) -> Transaction:
        user = self.rng.choice(self.users)
        # 80% of spending stays within favorite categories (habit),
        # 20% explores — this ratio is what makes 'deviation' a signal.
        if self.rng.random() < 0.8:
            category = self.rng.choice(user.favorite_categories)
        else:
            cats = list(MERCHANT_CATEGORIES)
            category = self.rng.choices(
                cats, weights=[MERCHANT_CATEGORIES[c][0] for c in cats]
            )[0]
        if self.festival_dates and ts.date() in self.festival_dates:
            if self.rng.random() < 0.4:
                category = "shopping"
        return Transaction(
            txn_id=f"T{self._hex(32)}",
            timestamp=ts,
            user_id=user.user_id,
            payee_id=f"M{self.rng.randint(1, 5000):05d}",
            amount=self._sample_amount(category, user, ts),
            category=category,
            city=user.home_city if self.rng.random() < 0.93
                 else self.rng.choice(CITIES),
            device_id=user.device_id,
            is_fraud=False,
            fraud_type=None,
        )

    # ------------------------------------------------------ fraud traffic --
    def _fraud_burst(self, ts: datetime) -> list[Transaction]:
        """Create a coherent multi-transaction fraud episode (fraud rarely
        arrives as isolated events — episodes are what window features catch)."""
        kind = self.rng.choices(
            ["ACCOUNT_TAKEOVER", "CARD_TESTING", "MERCHANT_COLLUSION"],
            weights=[0.45, 0.35, 0.20],
        )[0]
        victim = self.rng.choice(self.users)
        drifted = self._drift_active(ts)
        burst: list[Transaction] = []

        if kind == "ACCOUNT_TAKEOVER":
            n = self.rng.randint(3, 6)
            base_amount = self.rng.uniform(8000, 40000)
            if drifted:
                base_amount *= self.drift.takeover_amount_factor
            hour_shift = 0 if (drifted and not self.drift.takeover_odd_hours) \
                else self.rng.choice([2, 3, 4, 23])
            t = ts.replace(hour=hour_shift) if not drifted else ts
            if drifted and self.drift.takeover_same_device:
                device = victim.device_id          # malware on victim's phone
                city = victim.home_city            # no geo anomaly to catch
            else:
                device = f"D{self._hex(10)}"       # attacker's device
                city = self.rng.choice([c for c in CITIES
                                        if c != victim.home_city])
            for i in range(n):
                burst.append(Transaction(
                    txn_id=f"T{self._hex(32)}", timestamp=t,
                    user_id=victim.user_id,
                    payee_id=f"U{self._hex(10)}",   # mule accounts
                    amount=round(base_amount * self.rng.uniform(0.7, 1.3), 2),
                    category="p2p_transfer",
                    city=city,
                    device_id=device,
                    is_fraud=True, fraud_type=kind,
                ))
                t += timedelta(seconds=self.rng.uniform(20, 120))

        elif kind == "CARD_TESTING":
            n = self.rng.randint(8, 15)
            gap = self.drift.card_testing_gap_seconds if drifted \
                else self.rng.uniform(1.0, 5.0)
            t = ts
            for i in range(n):
                burst.append(Transaction(
                    txn_id=f"T{self._hex(32)}", timestamp=t,
                    user_id=victim.user_id,
                    payee_id=f"M{self.rng.randint(1, 5000):05d}",
                    amount=round(self.rng.uniform(
                        *(self.drift.card_testing_amounts if drifted
                          else (1.0, 15.0))), 2),
                    category="recharge_bills",
                    city=victim.home_city,
                    device_id=f"D{self._hex(10)}",
                    is_fraud=True, fraud_type=kind,
                ))
                t += timedelta(seconds=gap * self.rng.uniform(0.6, 1.4))

        else:  # MERCHANT_COLLUSION — cycle funds through a small ring
            ring = [f"U{self._hex(10)}" for _ in range(3)]
            n = self.rng.randint(4, 8)
            t = ts
            for i in range(n):
                burst.append(Transaction(
                    txn_id=f"T{self._hex(32)}", timestamp=t,
                    user_id=victim.user_id if i == 0 else ring[i % 3],
                    payee_id=ring[(i + 1) % 3],
                    amount=round(self.rng.uniform(4000, 9000), 2),
                    category="p2p_transfer",
                    city=victim.home_city,
                    device_id=victim.device_id,
                    is_fraud=True, fraud_type=kind,
                ))
                t += timedelta(minutes=self.rng.uniform(2, 15))

        return burst

    # -------------------------------------------------------------- stream --
    def stream(self, start: datetime, n_transactions: int) -> Iterator[Transaction]:
        """Yield transactions in timestamp order at a realistic mixed rate."""
        ts = start
        produced = 0
        while produced < n_transactions:
            if self._pending_fraud_burst:
                yield self._pending_fraud_burst.pop(0)
                produced += 1
                continue
            # Thin the base Poisson-like arrivals by the volume curve:
            # low-multiplier hours reject more candidate ticks.
            if self.rng.random() > self._volume_multiplier(ts):
                ts += timedelta(seconds=self.rng.expovariate(1 / 2.0))
                continue
            if self.rng.random() < self.fraud_rate:
                self._pending_fraud_burst = self._fraud_burst(ts)
            else:
                yield self._legit_transaction(ts)
                produced += 1
            ts += timedelta(seconds=self.rng.expovariate(1 / 2.0))
