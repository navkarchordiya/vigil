# LedgerStream — Complete Preparation Guide
### Self-contained: lessons from zero, defense doc, 30-question bank, resume bullets.

Rule of the house: nothing goes on your resume until you can answer the
check questions and the [C]ore questions below without looking. Model
answers are provided — write yours first, then compare.

---
# 1. LESSONS (learn in order, ~one per 2–3 hr session)
 — Payments & probability foundations (LedgerStream)

### Lesson 1: How a UPI payment actually works
Your PhonePe tap creates a payment request that flows: app → PSP (payment
service provider) → NPCI's UPI switch → payer's bank (debit) → payee's
bank (credit), with the response returning the same way — all in a few
hundred milliseconds. NPCI is the interoperability layer: it's why a
PhonePe user pays a Paytm merchant seamlessly. The fraud decision must
happen INSIDE this flow (before the debit is authorized), which gives it a
hard latency budget and makes it a streaming problem: batch jobs that run
tonight cannot stop money that left at 2:14 pm.
**Do:** run `python3 demo.py`, look at the hourly histogram, find one
card-testing burst in the output.

### Lesson 2: Why distributions matter (log-normal, Poisson)
Payment amounts are right-skewed: masses of ₹50–500 payments, a thin tail
of ₹50,000 ones. A normal distribution is symmetric and produces negative
values — wrong twice. Log-normal (exp of a normal) is always positive and
right-skewed; its two parameters are intuitive (median scale, spread).
Arrivals: independent random events in time follow a Poisson process, and
the GAPS between them are exponential — that's `expovariate` in the
simulator. Modulating the rate by hour-of-day gives an inhomogeneous
Poisson process, which is exactly what real traffic is.
**Do:** in `test_generator.py`, find the test asserting mean > 1.3 ×
median and explain to yourself why that inequality detects skew.

### Lesson 3: The three frauds and their signatures
Account takeover: attacker controls the account → burst of high-value
transfers to mule accounts, new device, wrong city, odd hours. Card
testing: stolen credentials are probed with tiny payments (₹1–15) seconds
apart — the fraudster is testing, not stealing ₹6; the real hit comes
after a probe succeeds. Merchant collusion: money laundering by cycling
mid-size payments through a small ring of accounts. Each archetype leaves
a different statistical fingerprint — the entire feature engine is a map
from fingerprints to numbers.
**Do:** open `generator.py` `_fraud_burst()` and match each code branch
to its fingerprint.

---

## WEEK 2 — Streaming systems (LedgerStream)

### Lesson 4: Partitioning — the most important idea in this project
A partition is an ordered, append-only log. Route messages by
`hash(key) % n_partitions` and two guarantees follow: (a) all messages for
one key live in one partition, (b) within a partition, order is preserved.
Consequence: give each partition to one consumer and that consumer sees
each user's complete, ordered history — so per-user sliding windows need
no locks and no cross-machine coordination. Scaling = more partitions +
more consumers; the state shards along with the keys. This is the same
idea behind Kafka, Kinesis, and every sharded database; internalize it
once and half of system design interviews open up.
Subtlety: we hash with crc32, not Python's `hash()`, because `hash()` is
salted per process — a restart would reroute users to different
partitions, splitting their history.
**Do:** run `test_same_key_same_partition`, then break it: switch crc32 to
`hash()` and see it still pass in-process — then reason about why it fails
ACROSS processes (the test can't catch it; a comment must).

### Lesson 5: Delivery semantics — at-most, at-least, exactly-once
At-most-once: commit the offset BEFORE processing. Crash mid-process →
message lost forever. At-least-once: process THEN commit. Crash → message
redelivered → possible duplicate. Exactly-once: requires committing the
offset and the processing side-effects in one atomic transaction —
expensive and only possible with transactional sinks. The industry
pattern: at-least-once + IDEMPOTENT processing (dedupe by txn_id) =
effectively-once OUTCOMES. Our broker + processor implement exactly this,
and `test_redelivery_before_commit` is the semantics in executable form.
**Do:** trace what happens if the processor crashes after scoring 300 of a
500-message batch. Answer: all 500 redelivered, 300 skipped by the
seen-set, 200 processed, then commit. Write this trace down.

### Lesson 6: Backpressure
Unbounded queues convert a slow consumer into an out-of-memory crash.
Bounded queues convert it into a slow producer — the system degrades
gracefully. Our `produce()` blocks (then times out) when a partition is
full. Real systems add monitoring on LAG (produced − committed): rising
lag is the first symptom of trouble. Note `broker.lag()` exists and the
experiment prints final lag 0 — that line is proof the pipeline kept up.

### Lesson 7: Welford's online algorithm
To z-score a user's payment you need their historical mean and std — but
storing every past amount per user for millions of users is untenable.
Welford's recurrence updates mean and variance in O(1) time and O(1)
memory per new value, numerically stably:
  n += 1;  d = x − mean;  mean += d/n;  M2 += d·(x − mean);  var = M2/(n−1)
**Do:** verify by hand with values [10, 20, 30]: mean 20, var 100.

---

## WEEK 3 — ML under class imbalance & drift (LedgerStream)

### Lesson 8: Metrics that don't lie at 3% fraud
Accuracy is worthless: "never fraud" scores 97%. Use precision (of my
alerts, how many were real?), recall (of real fraud, how much did I
catch?), and PR-AUC / average precision to compare models across all
thresholds. ROC-AUC is common but optimistic under heavy imbalance —
PR-AUC is the stricter, more honest choice, which is why
champion/challenger compares average precision.
Business framing: precision errors annoy legit customers (blocked lunch);
recall errors lose money. Production systems use score BANDS (pass /
step-up OTP / block), not one threshold.

### Lesson 9: Leakage — the sin that fakes results
If a transaction's own effect is included in its features (e.g., its
amount already inside the user's mean), the feature "predicts" the label
because it contains it. Our engine computes features BEFORE absorbing the
transaction into state, and `test_no_self_leakage` enforces it. Related
sin: random train/test splits on temporal data let the model peek at the
future; always split by time. If you learn one ML-engineering reflex from
this project, make it "where could the label leak in?"

### Lesson 10: Concept drift and how to catch it
Drift = the world changes after training. Two monitor families:
1. Unsupervised (no labels): PSI compares a feature's histogram now vs a
   reference window; >0.25 signals major shift. Fires early but is noisy
   (cold-start false alarms) and WEAK when only a small subpopulation
   changes — 3% fraud shifting barely moves population histograms. We
   hit both failure modes; the git history is the receipts.
2. Supervised (delayed labels): track recall on a sliding labeled window;
   fire when it falls below a fraction of baseline. Decisive but late by
   the label delay.
Production: unsupervised monitors page humans; automated retraining keys
off performance. Then champion/challenger: retrain on recent data,
promote only if the challenger wins on a time-ordered holdout — never
blind promotion.
**Do:** run the experiment, then change `takeover_amount_factor` from
0.15 to 0.6 and PREDICT what happens to the decay window before running.
(Answer to check against: milder decay, later or no detection.)

---


---
# 2. DEFENSE DOC (every decision + check questions with answers)


## A1. The mental model (learn first)

When you tap pay on PhonePe, the request travels app → NPCI's UPI switch →
payer bank → payee bank, and the approve/decline decision happens inside
that flow in a few hundred milliseconds. That's why fraud detection is a
**streaming** problem: by the time a nightly batch query runs, the money is
gone. Second pillar: single transactions are rarely provable fraud —
**patterns** are (₹12k once = rent; ₹12k×5 in 4 minutes from a new device =
takeover). Third pillar: fraudsters read the same detection playbooks banks
do and **adapt** — so every fraud model decays, and a serious system must
notice its own decay. That's concept drift, and it's this project's thesis.

## A2. Component-by-component: what, why, and the trap questions

### The broker (`stream/broker.py`)
- **Partitioning by key**: `crc32(user_id) % n` routes every transaction of
  a user to the same partition → one consumer sees a user's full history in
  order → per-user window features need no cross-consumer coordination.
  This one decision enables the entire feature design and is the answer to
  "how does this scale?" (add partitions; state shards with keys).
  - *Trap:* "Why crc32 and not Python's `hash()`?" — `hash()` is salted
    per process; the same user would route differently after a restart.
- **At-least-once**: consumers read → process → **then** commit the offset.
  Crash before commit ⇒ redelivery, never silent loss. Cost: duplicates,
  handled by idempotent processing (bounded seen-set of txn_ids).
  - *Trap:* "Why not exactly-once?" — true exactly-once needs the offset
    commit and the side effects in one atomic transaction; the standard
    production pattern is at-least-once + idempotency = effectively-once
    outcomes. Say those words.
- **Backpressure**: bounded partitions make `produce()` block when
  consumers lag — graceful degradation instead of memory death.

### The feature engine (`pipeline/features.py`)
Ten features, each aimed at a fraud archetype: velocity_5m/1h (card
testing), amount z-score via **Welford's online algorithm** (takeover —
O(1) memory running mean/std, no stored history), new_device +
city_mismatch + odd_hour (takeover), p2p_burst_ratio (collusion rings),
payee_novelty, seconds_since_last.
- **The leakage rule**: features are computed *before* the transaction is
  absorbed into state — otherwise the transaction explains itself and your
  training metrics are a lie. There's a test that enforces this
  (`test_no_self_leakage`). If an interviewer asks one thing about ML
  engineering, it will be leakage.

### The model + drift (`pipeline/model.py`)
- HistGradientBoosting with `class_weight="balanced"` (fraud ≈ 3% of rows).
- **PSI (Population Stability Index)**: compares feature histograms in a
  reference window vs current window. Industry rules of thumb: <0.10
  stable, 0.10–0.25 moderate, >0.25 major shift. Label-free ⇒ early
  warning, since fraud labels (chargebacks) arrive days late.
- **The finding you must be able to narrate**: population-level PSI is
  *weak* when only a small subpopulation (3% fraud) changes behavior, and
  it *false-alarms* during cold start while per-user statistics warm up
  (we hit both — see git history). Production answer: unsupervised
  monitors page a human; automated retraining keys off **delayed-label
  performance monitoring** (recall on a labeled sliding window). Our
  trigger: current recall < 0.6 × baseline recall.
- **Champion/challenger**: challenger trains on recent labeled data and is
  promoted only if it beats the champion on a **time-ordered** holdout.
  - *Trap:* "Why not a random train/test split?" — random splits leak
    future information into the past; fraud data is temporal.

### The measured story (from `experiments/drift_experiment.py`)
| Phase | Precision | Recall |
|---|---|---|
| Pre-drift (52.7k txns) | 71.1% | 98.5% |
| Decay window (9.3k txns) | 71.7% | **51.7%** |
| Post-retrain (58k txns) | **87.0%** | 78.6% |

Detection lag ≈ 750 minutes of stream time; throughput 969 TPS
single-process; p99 featurize+score latency 924µs. Challenger AP 0.86 vs
champion 0.74 → promoted.
- **Why is recovery partial (78.6%, not 98%)?** Because the drifted
  takeover (malware on the victim's own device, home city, moderate
  amounts) genuinely destroyed two of the strongest features. Partial
  recovery is the honest result — say so proudly, then discuss what
  features you'd add (device behavioral biometrics, payee-graph features).

## A3. Check questions (write answers, then compare)

1. *Why simulate rather than only use a public dataset?* → Demonstrating
   drift **detection** requires controlling when/how fraud changes; static
   datasets can't. (Model validity is a separate concern.)
2. *Trigger rate 0.4% but ~3% of transactions are fraud — bug?* → No:
   fraud arrives as episodes (bursts of 3–15 txns), so episode rate ×
   burst size = transaction rate. Know the difference between the two rates.
3. *Why does a fraudster steal ₹6?* → They aren't stealing ₹6 — card
   testing probes whether a stolen credential works before the real hit.
   Tiny amounts avoid attention and OTP friction thresholds.
4. *Why did uuid4 break determinism?* → It draws OS entropy, ignoring our
   seeded RNG. Determinism matters because drift experiments must replay
   identical streams to compare configurations.
5. *Walk me through what happens if a consumer crashes mid-batch.* →
   Offsets uncommitted ⇒ broker redelivers the batch ⇒ seen-set skips
   already-processed txn_ids ⇒ no double alerts. At-least-once +
   idempotency.
6. *Why monitor recall and not accuracy?* → With 3% fraud, predicting
   "never fraud" is 97% accurate. Precision/recall (and PR-AUC, i.e.
   average precision) are the only honest metrics under class imbalance.

## A4. Likely interview questions (with answer sketches)

1. "Scale this 100×?" — More partitions + consumers (state shards by key);
   move broker to Kafka/Redis Streams (interface already isolated); batch
   model scoring (single-row sklearn predict dominates our p50 of ~570µs);
   feature state to Redis with per-user keys if consumers must be stateless.
2. "What breaks first at high load?" — The Python scoring path; then the
   single-process broker locks. Numbers to quote: 969 TPS now, and *why*.
3. "False positive cost?" — Blocking a legit ₹300 lunch payment costs
   trust; production uses score bands (frictionless / step-up OTP / block),
   not a single threshold. Our 0.5 threshold is a simplification — say so
   before they ask.
4. "How do labels actually arrive in production?" — Customer disputes and
   chargebacks, days to weeks late; that lag is exactly why unsupervised
   monitors (PSI) exist. We simulate a 3,000-txn label delay.
5. "Why HistGradientBoosting, not deep learning?" — Tabular data with 10
   features and delayed labels: GBMs are the industry default (strong,
   fast retraining, calibratable). Deep models earn their cost on
   sequences/graphs — a legitimate extension (mention payee graphs).
6. "Is your simulator realistic?" — Calibrated shapes (log-normal amounts,
   diurnal curve, salary/festival effects) but synthetic; its purpose is
   controlled drift experiments, not economic realism. Best honest answer.
7. "Exactly-once — possible at all?" — Only with transactional sinks
   (Kafka transactions, idempotent writes with dedup keys). Effectively-
   once via idempotency is the pragmatic standard.
8. "Your PSI false-fired. Why?" — Tell the cold-start story (reference
   built from training-run features vs live cold state; then the
   subtler z-score warm-up drift). Interviewers love a debugged war story
   more than a clean run.

---


---
# 3. THE 30-QUESTION BANK ([W]armup / [C]ore / [H]ostile, with traps)


**1. [W] Walk me through the system in 60 seconds.**
Simulator emits UPI-style transactions with labeled fraud → partitioned
broker (keyed by user_id) → consumer computes sliding-window features →
gradient-boosted model scores → alerts. Two drift monitors (PSI on
features, recall on delayed labels) trigger champion/challenger
retraining when fraudsters adapt. Measured: 98.5% recall pre-drift,
51.7% during drift, 78.6% after auto-retraining.

**2. [W] Why is fraud detection a streaming problem?**
The decision sits inside the authorization path with a millisecond
budget; money moves in seconds. Trap: don't say "batch is impossible" —
batch jobs still exist downstream (chargeback analytics, model training);
the SCORING is streaming.

**3. [W] Why simulate transactions?**
Drift experiments need control over when/how fraud patterns change;
static public datasets can't provide that. Trap follow-up: "so your
results are circular?" — the pipeline's systems results (TPS, latency,
delivery semantics) are simulator-independent; the drift demo shows the
MECHANISM works, and the simulator's fraud signatures mirror documented
archetypes.

**4. [C] Why partition by user_id and not round-robin?**
Same user → same partition → one consumer sees a user's full ordered
history → window features computed correctly without cross-consumer
coordination. Round-robin scatters a user's burst across consumers, and
velocity features silently undercount — the worst kind of bug: wrong
answers, no errors.

**5. [C] Why crc32 instead of Python's hash()?**
hash() is randomly salted per process; a restart reroutes every user,
splitting their history across partitions. crc32 is stable across
processes and languages.

**6. [C] Explain at-least-once vs at-most-once vs exactly-once.**
Commit-before-process = at-most-once (crash loses messages).
Process-then-commit = at-least-once (crash duplicates messages).
Exactly-once needs offset + side effects in one atomic transaction. We do
at-least-once + idempotent processing = effectively-once outcomes. Trap:
"so Kafka's exactly-once is a lie?" — no: Kafka transactions provide it
within Kafka-to-Kafka pipelines; end-to-end with external sinks still
needs idempotency.

**7. [C] A consumer crashes after scoring 300 of a 500-message batch.
What happens?**
Offset uncommitted → all 500 redelivered → seen-set skips 300 → 200
processed → commit. No lost transactions, no duplicate alerts.

**8. [C] Your seen-set is bounded at 50k per partition. What if a
duplicate arrives after eviction?**
Honest answer: it would be reprocessed — the dedup window is a tradeoff
of memory vs protection horizon. Redelivery happens within seconds of a
crash, so a 50k window vastly exceeds the realistic duplicate horizon.
For strictness: persist processed ids with TTL in Redis, or make the
sink idempotent (alert keyed by txn_id, upsert).

**9. [C] What is backpressure and where is it in your system?**
Bounded partitions: produce() blocks when consumers lag, converting
memory death into graceful slowdown. Lag (produced − committed) is the
health metric; the experiment ends with lag 0.

**10. [C] Explain Welford's algorithm and why you need it.**
O(1)-memory running mean/variance per user — no storing full payment
history for millions of users. Recurrence: d = x−mean; mean += d/n;
M2 += d(x−mean). Also numerically stabler than the naive sum-of-squares
formula.

**11. [C] What is feature leakage and where could it happen here?**
A feature containing the label's effect. Here: absorbing a transaction
into user state BEFORE featurizing it (its own amount inside its
z-score baseline). We featurize first, absorb after, and a test enforces
it. Second leak vector: random train/test splits on temporal data — we
split by time.

**12. [C] Why gradient boosting and not logistic regression / deep
learning?**
Tabular, 10 features, nonlinear interactions (velocity × amount ×
novelty), needs fast retraining for champion/challenger: GBM is the
industry default. LR underfits interactions; deep models earn their
complexity on sequences/graphs — legitimate extension, not a starting
point.

**13. [C] Why class_weight="balanced"?**
At 3% positives, unweighted training minimizes loss by ignoring fraud.
Balancing reweights so fraud errors cost proportionally more. Alternatives
worth naming: threshold tuning, focal loss, over/under-sampling — and why
you'd prefer reweighting first (no distribution distortion).

**14. [C] Why do you monitor recall, not accuracy?**
"Never fraud" is 97% accurate. Precision/recall and PR-AUC are the only
honest metrics under imbalance; we compare models on average precision.

**15. [C] What is PSI? Give the formula and thresholds.**
Population Stability Index: Σ (cur% − ref%)·ln(cur%/ref%) over bins of a
feature, bins from reference quantiles. <0.10 stable, 0.10–0.25 moderate,
>0.25 major. Label-free, so it fires before labels arrive.

**16. [H] Your PSI monitor false-alarmed. Walk me through it.**
Twice, actually. First: reference built from the training run while live
per-user state was cold (velocity 0, all devices new) — distributions
differed for boring reasons. Fix: lock the reference from the live
stream after warm-up. Second, subtler: amount_zscore's distribution
evolves as Welford stats mature, drifting PSI upward without any fraud
change. Conclusion adopted: PSI pages a human; retraining triggers off
measured performance. This mirrors production practice.

**17. [H] Fraud is 3% of rows. Doesn't that make population-level PSI
nearly useless for fraud drift?**
Yes — and that's a finding of this project, stated in the README. When
only a small subpopulation shifts, population histograms barely move.
Mitigations: compute PSI on the model's score distribution, on
high-score segments, or per-segment; but the decisive signal remains
delayed-label performance.

**18. [C] How do fraud labels actually arrive in production?**
Customer disputes and chargebacks, days to weeks late. That lag is why
unsupervised monitors exist at all. We simulate it with a 3,000-txn
label delay queue.

**19. [C] Explain champion/challenger. Why not always promote the newer
model?**
Challenger trains on recent labeled data, is compared to the champion on
a time-ordered holdout, promoted only if better. A challenger trained on
a bad window (label noise, unrepresentative traffic) can be WORSE — blind
promotion institutionalizes regressions.

**20. [C] Why a time-ordered holdout instead of random split?**
Random splits leak future into past on temporal data; performance
estimates inflate. The holdout is the most recent 30% — the model is
evaluated on data strictly after everything it trained on.

**21. [H] Your recall recovered to 78.6%, not 98%. Why should I be
impressed by a model that got worse?**
Because the drifted fraud is objectively harder: takeover from the
victim's own device in their home city destroys the two strongest
features. Partial recovery is the honest physics of the problem. The
system's contribution is detecting decay and recovering automatically —
what would you add? Device behavioral biometrics, payee-graph features,
consortium signals. (Turning the attack into a roadmap is the move.)

**22. [C] What was your detection lag and what determines it?**
~750 minutes of stream time. Determined by: label delay (3k txns),
labeled-window size (needs enough post-drift frauds to move windowed
recall), and the trigger threshold (0.6 × baseline). Tightening any of
them trades detection speed against false alarms.

**23. [C] Quote your performance numbers and their biggest caveat.**
969 TPS, p99 featurize+score 924µs — single Python process, and the
p50 (~570µs) is dominated by single-row sklearn predict overhead.
Batching scores would cut it dramatically; per-txn scoring was chosen to
measure honest per-decision latency.

**24. [C] Scale this to 100,000 TPS.**
More partitions and consumer processes/machines (state shards by key —
the design already permits it); swap broker for Kafka/Redis Streams
behind the existing interface; batch or compile the model (ONNX,
treelite); feature state to Redis/RocksDB keyed by user for stateless
consumers; shard alert sink. The partitioning insight is why this is
mostly a deployment exercise, not a redesign.

**25. [C] What happens when the model service is slow or down?**
Decide the failure policy explicitly: fail-open (approve unscored — money
risk) vs fail-closed (block — customer harm). Production: fail-open with
a lightweight rules fallback (velocity caps) + aggressive alerting.
Saying "you must CHOOSE a failure mode" is the senior answer.

**26. [C] How would you evaluate this against a rules-only baseline?**
Implement the rules (amount caps, velocity caps, new-device blocks),
run both on identical replayed streams (determinism — this is why seeded
runs matter), compare PR curves and alert volumes. Expect rules to have
decent recall on crude fraud, terrible precision.

**27. [H] Your simulator's fraud is easy to catch — real fraud isn't.
Respond.**
Partly true: pre-drift recall of 98.5% is optimistic vs real systems.
The drifted regime is precisely the corrective — same-device, home-city,
moderate-amount fraud drops recall to 51.7%, which is more like reality.
The simulator's role is demonstrating the monitoring/recovery mechanism,
not claiming production-grade detection rates.

**28. [C] Which single feature would you add next and why?**
Payee-side features: mule accounts receive from many victims — in-degree
and receive-velocity on payee_id catches takeover AND collusion from the
other side. Requires either a second consumer group partitioned by
payee_id or a shared store; explain the coordination cost.

**29. [C] What's idempotency, in one sentence, and one non-fraud
example?**
An operation that can run twice with the same outcome as once — e.g.,
"set balance to X" is idempotent, "add ₹100" is not; HTTP PUT vs POST.

**30. [H] If I gave you one week, what would you fix first in this
codebase?**
Pick honestly and specifically, e.g.: replace the in-process broker with
Redis Streams to make multi-process consumption real, and batch the
scoring path. Knowing your system's weakest joint is stronger evidence of
ownership than defending it.

---


---
# 4. EXTENSION ROADMAP (your prepared "what would you build next")
Redis Streams/Kafka behind the broker interface →
multi-process consumers with lag dashboards → payee-graph features (mule
detection) → score bands with step-up authentication instead of a single
threshold → shadow-mode challenger always-on (not just on drift) →
validate the model on IEEE-CIS/PaySim public data to break simulator
circularity.

---
# 5. RESUME BULLETS (real measured numbers — reproduce before interviews)
**LedgerStream — Distributed Fraud Detection with Concept-Drift Recovery**
- Built a distributed payment fraud-detection pipeline (partitioned
  message broker, at-least-once delivery with idempotent consumers,
  backpressure) processing ~970 TPS single-process with p99
  feature+score latency under 1.1ms on simulated UPI-scale traffic.
- Designed dual drift monitoring (PSI on feature distributions +
  delayed-label recall tracking) that detected simulated fraudster
  adaptation after model recall collapsed from 98.5% to 51.7%.
- Implemented champion/challenger auto-retraining on time-ordered
  holdouts, restoring recall to 78.6% and raising precision from 71% to
  87% post-drift.

---
## FINAL WEEK — Integration (do this for BOTH projects together)
Re-run everything from scratch on a clean clone. Rehearse both war
stories aloud at 60 seconds each. Answer both question banks (see
QUESTION_BANK.md) cold, marking every stumble, then re-drill only the
stumbles. Prepare the honest deflection for out-of-depth questions: "I
haven't explored that, but here's how I'd reason about it…" — then
actually reason.


---
# 6. EXPERT-INTERVIEWER DEFENSE (when the interviewer builds fraud systems for a living)

## The universal rules (these protect you more than any fact)
1. **Scope your claim in the first sentence**: "This is a solo learning
   project demonstrating the streaming + drift-recovery mechanism — not a
   production system." Experts attack inflated claims; a modest, precise
   claim gives them nothing to puncture. Never verbally round up your
   numbers.
2. **Never bluff a term.** If they say something you don't know
   (say, "point-in-time correctness"), do NOT nod along. Say "I haven't
   met that term — can you unpack it? I can tell you how my system handles
   the neighborhood of that problem." Bluffing is the ONLY trap that
   actually springs.
3. **Own your simplifications before they find them.** Volunteer early:
   "Three deliberate simplifications: in-process broker instead of Kafka
   (no replication/leader election), single 0.5 threshold instead of
   score bands, 3% fraud rate instead of the realistic 0.01–0.1%."
   Naming your own gaps converts every one from a gotcha into evidence
   of judgment.
4. **The deflection, executed properly**: "I haven't built that — my
   project simplifies it as X. Reasoning from first principles, I'd
   expect Y because Z." Then actually reason. Experts respect derivation
   far more than recall.
5. **Once per interview, flip it** (only when genuinely curious): "That's
   exactly what a solo project can't teach me — how does your team handle
   it?" Experts enjoy teaching; the interview becomes a conversation,
   which is the best possible mode for you.

## What a real payments/fraud engineer knows that your project doesn't cover
Have AWARENESS-level answers (one honest sentence each), never pretend depth:
- **Real fraud rates are 0.01–0.1%, not 3%** — and alerts are budgeted by
  analyst capacity, so production tunes "precision at fixed alert volume,"
  not at a fixed threshold. Know this reframe; it's the most likely expert
  push.
- **Label noise**: chargebacks include friendly fraud (customers disputing
  legit purchases); labels are late AND dirty.
- **UPI mechanics**: device binding + UPI PIN as two factors, NPCI-level
  limits and velocity rules, dispute flow (UDIR). Your simulator abstracts
  all of this — say so.
- **Feature stores & online/offline skew**: production must guarantee the
  serving-time feature equals the training-time feature (point-in-time
  correctness). Your leakage test is the toy version of this exact
  concern — draw that line explicitly, it lands very well.
- **Graph/consortium signals**: mule-ring detection via payee graphs,
  cross-bank data sharing, device fingerprinting. Your roadmap already
  names payee-graph features — cite it.
- **Regulatory**: RBI two-factor requirements, data-locality rules. One
  sentence of awareness is plenty.

The stance sentence to memorize: "My system demonstrates the mechanism —
partitioned streaming, drift detection, safe retraining. Production adds
scale, dirty labels, and regulatory machinery I can describe but haven't
built, and I'd expect to learn those here."

---
# 7. "WHY DIDN'T YOU..." QUESTIONS + ADJACENT-TOPIC PIVOTS

## The answer formula (memorize the shape, not scripts)
(1) Name the alternative precisely — proves you know what it is.
(2) State its real tradeoff in one sentence.
(3) Give your deliberate reason, tied to goals: learning depth,
    correctness-first, or 7-week scope. "Prioritized" — never "didn't
    have time," which sounds like an accident. Every non-choice must
    sound like a decision.
(4) Point to the roadmap where it lives.

## The alternatives map (rehearse each as a 20-second answer)
- **Why not Kafka/Redis Streams?** Building the partitioned log myself
  taught the semantics (offsets, groups, redelivery) that operating Kafka
  hides behind config. The broker interface is deliberately Kafka-shaped;
  swapping it in is roadmap item #1.
- **Why not Docker/microservices?** Containers add ops packaging, not
  concepts; single-process kept the semantics inspectable. Dockerizing is
  mechanical once the design is right.
- **Why not deep learning (LSTM/transformer on txn sequences)?** Tabular
  features + delayed labels + frequent retraining = GBM territory. Deep
  models earn their cost on raw sequences and graphs — and sequence
  models are a genuine roadmap direction, not a dismissal.
- **Why not unsupervised anomaly detection (isolation forest,
  autoencoder)?** Legit where labels are scarce; I have labels (delayed),
  and supervised precision/recall is what the business tunes. An
  unsupervised scorer as a complementary signal is a fair extension.
- **Why not SMOTE/oversampling for imbalance?** Reweighting
  (class_weight) achieves the effect without synthesizing fake frauds
  that may not respect feature correlations. Know that SMOTE exists and
  what it does.
- **Why PSI and not KS-test or KL divergence?** KS p-values become
  hypersensitive at large n (everything "drifts"); KL is asymmetric and
  unbounded. PSI is bounded-ish, binned, and has industry-standard
  actionable thresholds. Also know ADWIN/DDM exist as streaming drift
  detectors — I chose performance-triggered retraining as the decisive
  signal, which mirrors production.
- **Why a 0.5 threshold and not tuned?** Deliberate simplification;
  production tunes precision at fixed alert volume (analyst capacity)
  and uses score bands (pass / step-up / block).
- **Why Python, not Go/Java?** Concept density per hour; the bottleneck
  in this project is design, not CPU — and I measured and reported the
  honest cost (per-txn sklearn scoring dominates p50).
- **Why no dashboard/API?** Alerts are structured records; a UI adds
  surface, not substance, for what this project demonstrates.
- **Why sliding windows, not tumbling/session windows?** Fraud velocity
  is a "last N minutes" question — sliding fits. Know the other two:
  tumbling = fixed non-overlapping buckets; session = gap-based grouping.

## Adjacent topics they may pivot to (be conversant, one hop out)
CAP theorem (and why it's about partition behavior, not a menu of two);
consistent hashing (why naive mod-N reshuffles everything when N
changes — relevant to "what if you add partitions?"); Kafka internals
one level deep (replication, ISR, consumer rebalancing — awareness only);
exactly-once in Flink/Kafka transactions; feature stores and online/
offline skew; model calibration (why a 0.8 score should mean 80%);
A/B testing a new model safely (shadow mode — you already do
champion/challenger, say so); online learning (river library) vs batch
retraining; basics of data privacy (why user_id is a pseudonymous key).
For each: one honest paragraph of understanding beats pretending depth.
