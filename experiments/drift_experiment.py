"""
THE FLAGSHIP EXPERIMENT (Phases 5+6).

Storyline demonstrated end to end:
  1. Train a fraud model on 'historical' simulated traffic.
  2. Run live traffic through broker -> features -> model.
  3. Mid-stream, fraudsters ADAPT (drift injected): takeovers shrink 65%
     in value and move into normal hours; card-testing slows down.
  4. Model recall decays on post-drift traffic.
  5. Drift is DETECTED via two complementary monitors:
       - PSI on feature distributions (unsupervised, early warning)
       - recall decay on DELAYED labels (supervised, decisive)
     Key finding baked into this design: population-level PSI is weak
     when only a small subpopulation (3% fraud) changes behavior — this
     is WHY production systems monitor performance with delayed labels
     too. Know this tradeoff; it is senior-engineer material.
  6. Champion/challenger retraining runs; metrics recover.

Run: python3 -m experiments.drift_experiment
"""

from __future__ import annotations

import time
import numpy as np
from collections import deque
from datetime import datetime, timedelta

from simulator.generator import UPISimulator, DriftConfig
from stream.broker import PartitionedBroker
from pipeline.features import FeatureEngine, FEATURE_NAMES
from pipeline.model import FraudModel, DriftMonitor
from pipeline.processor import Processor

START = datetime(2026, 3, 2, 0, 0)
DRIFT_AT = START + timedelta(days=2)
N_TRAIN, N_LIVE, SEED = 60_000, 120_000, 11
WARMUP = 12_000          # txns before drift reference is locked
LABEL_DELAY = 3_000      # txns until a label 'arrives' (chargeback lag)
ALERT_T = 0.5


def recall_at(scores, ys, t=ALERT_T):
    tp = sum(1 for s, y in zip(scores, ys) if y == 1 and s >= t)
    fn = sum(1 for s, y in zip(scores, ys) if y == 1 and s < t)
    return tp / (tp + fn) if tp + fn else None, tp + fn


def precision_at(scores, ys, t=ALERT_T):
    tp = sum(1 for s, y in zip(scores, ys) if y == 1 and s >= t)
    fp = sum(1 for s, y in zip(scores, ys) if y == 0 and s >= t)
    return tp / (tp + fp) if tp + fp else None


def main():
    print("=" * 68)
    print("LedgerStream drift experiment")
    print("=" * 68)

    # ---- 1. offline training on pre-drift traffic -------------------------
    sim_train = UPISimulator(seed=SEED, fraud_rate=0.004)
    eng = FeatureEngine()
    X_tr, y_tr = [], []
    for t in sim_train.stream(START - timedelta(days=3), N_TRAIN):
        X_tr.append(eng.process(t.to_dict()))
        y_tr.append(int(t.is_fraud))
    X_tr, y_tr = np.asarray(X_tr), np.asarray(y_tr)
    model = FraudModel(seed=0).train(X_tr, y_tr)
    print(f"[train ] {N_TRAIN:,} txns, fraud rate {y_tr.mean():.2%}")

    # ---- 2. live pipeline with drifting fraud -----------------------------
    drift_cfg = DriftConfig(start_time=DRIFT_AT, takeover_amount_factor=0.15,
                            takeover_odd_hours=False,
                            card_testing_gap_seconds=60.0)
    sim_live = UPISimulator(seed=SEED + 1, fraud_rate=0.004, drift=drift_cfg)

    broker = PartitionedBroker(n_partitions=8)
    monitor = DriftMonitor(FEATURE_NAMES, window=4000, threshold=0.25)
    proc = Processor(broker, model, drift_monitor=monitor,
                     alert_threshold=ALERT_T)

    scores_ts = []                       # (ts, score, y) for final buckets
    label_q = deque()                    # txns awaiting label arrival
    labeled_scores = deque(maxlen=6000)  # (score, y) with labels, recent
    reference_recall = None
    reference_set = False
    drift_fire = None
    retrain_report = None
    pending = []
    produced = 0
    t0 = time.perf_counter()

    for t in sim_live.stream(START, N_LIVE):
        d = t.to_dict()
        broker.produce(t.user_id, d)
        pending.append((d, int(t.is_fraud)))
        produced += 1
        if produced % 2000:
            continue

        while proc.drain_all():
            pass

        # ---- bookkeeping for everything the processor just scored ----
        still = []
        for d2, y in pending:
            x = d2.get("_features")
            if x is None:
                still.append((d2, y))
                continue
            ts = datetime.fromisoformat(d2["timestamp"])
            scores_ts.append((ts, d2["_score"], y))
            label_q.append((x, d2["_score"], y))
        pending = still

        # ---- delayed labels arrive ----
        while len(label_q) > LABEL_DELAY:
            x, s, y = label_q.popleft()
            proc.add_labels([x], [y])
            labeled_scores.append((s, y))

        # ---- lock drift reference after warm-up ----
        if not reference_set and produced >= WARMUP:
            monitor.set_reference(list(monitor.current))
            monitor.current.clear()
            r, nf = recall_at(*zip(*labeled_scores))
            reference_recall = r
            reference_set = True
            print(f"[warmup] reference locked at {produced:,} txns | "
                  f"baseline recall {r:.1%} on {nf} labeled frauds")
            continue

        # ---- drift detection: recall decay (delayed labels) triggers ----
        # PSI is logged as context; it is NOT the trigger, because (a) it
        # false-alarms while per-user stats warm up and (b) it's weak when
        # only a small subpopulation (~3% fraud) changes. Production
        # pattern: unsupervised monitors page a human; automated
        # retraining keys off measured performance.
        if reference_set and drift_fire is None and len(labeled_scores) > 3000:
            psi_verdict = monitor.check()
            r_cur, nf = recall_at(*zip(*labeled_scores))
            perf_drift = (r_cur is not None and nf >= 25
                          and r_cur < 0.6 * reference_recall)
            if perf_drift:
                drift_fire = d["timestamp"]
                top_psi = sorted(psi_verdict["psi"].items(),
                                 key=lambda kv: -kv[1])[:3]
                trigger = "recall-decay"
                print(f"[drift ] DETECTED ({trigger}) at "
                      f"~{drift_fire[:16]} | recall {r_cur:.1%} vs baseline "
                      f"{reference_recall:.1%} | top PSI: "
                      + ", ".join(f"{k}={v:.3f}" for k, v in top_psi))
                X = np.asarray(proc.labeled_X)
                y_ = np.asarray(proc.labeled_y)
                from pipeline.model import champion_challenger
                proc.model, retrain_report = champion_challenger(
                    proc.model, X, y_)
                print(f"[retrain] challenger AP "
                      f"{retrain_report.get('challenger_ap')} vs champion "
                      f"{retrain_report.get('champion_ap')} -> promoted="
                      f"{retrain_report.get('promoted')}")

    while proc.drain_all():
        pass
    wall = time.perf_counter() - t0

    # ---- 3. results --------------------------------------------------------
    print("-" * 68)
    lat = proc.latency_percentiles()
    print(f"[perf  ] {produced:,} txns in {wall:.1f}s -> "
          f"{produced/wall:,.0f} TPS end-to-end (single process)")
    print(f"[perf  ] per-txn featurize+score latency (us): {lat}")
    print(f"[queue ] final consumer lag: {broker.lag('fraud-scorer')}")
    print("-" * 68)

    fire_ts = datetime.fromisoformat(drift_fire) if drift_fire else None

    def bucket(name, lo, hi):
        w = [(s, y) for ts, s, y in scores_ts if lo <= ts < hi]
        if not w:
            print(f"[{name:<13}] (no data)")
            return
        ss, ys = zip(*w)
        r, nf = recall_at(ss, ys)
        p = precision_at(ss, ys)
        print(f"[{name:<13}] n={len(w):>7,} frauds={nf:>4}  "
              f"precision={p:.1%}  recall={r:.1%}")

    bucket("pre-drift", START, DRIFT_AT)
    if fire_ts:
        bucket("decay window", DRIFT_AT, fire_ts)
        bucket("post-retrain", fire_ts, START + timedelta(days=30))
        gap_min = (fire_ts - DRIFT_AT).total_seconds() / 60
        print(f"[detect] drift-to-detection lag: {gap_min:,.0f} minutes "
              f"of stream time")
    else:
        bucket("post-drift", DRIFT_AT, START + timedelta(days=30))
        print("[detect] drift NOT detected — experiment failed, investigate")
    print("=" * 68)


if __name__ == "__main__":
    main()
