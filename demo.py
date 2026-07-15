"""Run: python3 demo.py — generates a day of traffic and prints what
the fraud detector will be up against."""

import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simulator.generator import UPISimulator

sim = UPISimulator(
    n_users=2000,
    fraud_rate=0.004,
    festival_dates={date(2026, 11, 8)},  # Diwali 2026
    seed=42,
)

txns = list(sim.stream(datetime(2026, 3, 2, 0, 0), 50000))

fraud = [t for t in txns if t.is_fraud]
legit = [t for t in txns if not t.is_fraud]

print(f"generated        : {len(txns):,} transactions")
print(f"time span        : {txns[0].timestamp:%d %b %H:%M} -> "
      f"{max(t.timestamp for t in txns):%d %b %H:%M}")
print(f"fraud            : {len(fraud):,} "
      f"({100*len(fraud)/len(txns):.2f}%)  by type: "
      f"{dict(Counter(t.fraud_type for t in fraud))}")
print(f"avg amount legit : ₹{sum(t.amount for t in legit)/len(legit):,.0f}")
print(f"avg amount fraud : ₹{sum(t.amount for t in fraud)/len(fraud):,.0f}")

print("\nsample legit:")
for t in legit[:3]:
    print(f"  {t.timestamp:%H:%M:%S}  ₹{t.amount:>9,.2f}  "
          f"{t.category:<14} {t.city:<10} user={t.user_id[:8]}")

print("\nsample fraud burst:")
for t in fraud[:5]:
    print(f"  {t.timestamp:%H:%M:%S}  ₹{t.amount:>9,.2f}  "
          f"{t.fraud_type:<18} device={t.device_id[:8]}")

print("\nhourly volume histogram (legit):")
by_hour = Counter(t.timestamp.hour for t in legit)
peak = max(by_hour.values())
for h in range(24):
    bar = "#" * int(40 * by_hour.get(h, 0) / peak)
    print(f"  {h:02d}h {bar}")
