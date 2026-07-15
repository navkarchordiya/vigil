# LedgerStream

Distributed payment stream processor with drift-aware fraud detection,
modeled on Indian UPI transaction patterns.

## Why this project exists

Fraud detectors in production quietly decay: fraudsters adapt, so a model
trained on last quarter's patterns misses this quarter's fraud. LedgerStream
demonstrates the full loop — detect fraud in a live stream, *notice when the
model itself is going stale* (concept drift), and recover via automated
champion/challenger retraining.

## Build phases

| Phase | Component | Status |
|-------|-----------|--------|
| 1 | UPI transaction simulator with labeled fraud + drift hook | ✅ done, 11 tests passing |
| 2 | Streaming backbone (partitioned queue, consumers, idempotency) | ✅ done |
| 3 | Sliding-window feature engine (velocity, z-scores, deviation) | ✅ done |
| 4 | ML scoring service (gradient boosting, class-balanced) | ✅ done |
| 5 | Drift detection + champion/challenger auto-retraining | ✅ done |
| 6 | End-to-end experiment with measured numbers | ✅ done |

## Headline results (`python3 -m experiments.drift_experiment`)

| Phase | Precision | Recall |
|---|---|---|
| Pre-drift (52.7k txns) | 71.1% | 98.5% |
| Decay window — fraudsters adapted (9.3k txns) | 71.7% | **51.7%** |
| Post-retrain (58k txns) | **87.0%** | 78.6% |

Drift detected via delayed-label recall monitoring ~750 min of stream time
after injection; challenger promoted (AP 0.86 vs 0.74). Throughput 969 TPS
single-process; p99 featurize+score latency 924µs; final consumer lag 0.
Recovery is deliberately partial — the drifted takeover (victim's own
device, home city) destroys two top features; see INTERVIEW_PREP.md.

Run everything:
```bash
python3 -m pytest tests/ -q                # 24 tests
python3 -m experiments.drift_experiment    # the flagship demo (~2 min)
```

## Phase 1: the simulator

Run it:
```bash
python3 -m pytest tests/ -q   # 11 tests
python3 demo.py               # generate a day of traffic + stats
```

What it models (and why — the interview matters):

- **Log-normal amounts** — payments are right-skewed: many small, few
  large. Verified by test: mean > 1.3 × median.
- **Hourly volume curve** — overnight trough, lunch and evening peaks.
- **Salary-day effect** — volumes and ticket sizes rise on the 1st/7th.
- **Festival spikes** — configurable dates shift traffic toward shopping.
- **User habit** — each user has favorite categories, a home city, one
  device. Habit is what makes *deviation* an informative fraud signal.
- **Three fraud archetypes**, each with a distinct statistical signature
  the feature engine must catch:
  - `ACCOUNT_TAKEOVER` — burst of high-value transfers, new device,
    wrong city, odd hours.
  - `CARD_TESTING` — rapid tiny probes (₹1–15) seconds apart.
  - `MERCHANT_COLLUSION` — mid-size payments cycling in a small ring.
- **Drift hook** — after a chosen timestamp, fraud behavior mutates
  (e.g., takeover amounts drop 60% and move into normal hours). This is
  the control knob for the Phase 5 drift experiments.

## Design decisions log (defense doc)

1. **Why simulate rather than only use IEEE-CIS/PaySim?** Public datasets
   are static; demonstrating drift *detection* requires controlling when
   and how patterns change. The ML model is still validated against
   public data in Phase 4 so results aren't circular.
2. **Why are fraud episodes bursts, not single events?** Real fraud
   arrives in episodes; single-transaction fraud is nearly undetectable
   without cross-transaction (window) features — which is precisely the
   pipeline capability we want to demonstrate. Note the consequence:
   a 0.4% episode trigger rate yields ~3% fraudulent *transactions*.
3. **Why seeded RNG for IDs instead of `uuid4`?** `uuid4` draws from OS
   entropy, breaking run-to-run reproducibility. Drift experiments need
   identical replays. (Found via a failing determinism test.)
4. **Why Python?** The bottleneck in this system is design, not raw CPU;
   Python maximizes learning speed per hour. Throughput is measured and
   reported honestly in Phase 6.
