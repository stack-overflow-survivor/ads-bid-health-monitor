# Amazon Ads — Advertiser Bid Health Monitor

A production-style anomaly detection system that monitors advertiser bidding behavior in real time, identifies failure modes before they silently drain auction revenue, and classifies root causes automatically.

---

## The Problem This Solves

Amazon's ad auction depends on healthy advertiser participation. When advertisers exhaust budgets mid-day, bidding algorithms malfunction, or demand collapses — the auction degrades silently. No single metric catches it. Revenue leaks with no alert.

This system detects those failures early, quantifies the revenue at risk, and tells you *why* it happened — not just *that* it happened.

---

## How It Works

### 1. Simulated Auction Data
30 days × 24 hours × 6 keyword categories = 4,320 hourly snapshots of real auction signals:
- Active bidder count
- Average bid ($)
- Average predicted CTR
- Fill rate
- Revenue per impression (RPI)

### 2. Injected Failure Modes
Four real failure patterns are injected at specific times:

| Failure Mode | What Happens | Auction Impact |
|---|---|---|
| **Budget Exhaustion** | Top advertisers spend out by noon | Bidder count drops, RPI falls |
| **Bid Shading Failure** | Automated bidding tools malfunction | Avg bid halves, revenue collapses |
| **CTR Spike** | Viral moment causes CTR to 3x | Model under-charges advertisers |
| **Demand Collapse** | Broad advertiser pullout | All signals drop simultaneously |

### 3. Three-Method Detection Engine
Anomalies are flagged when **at least 2 of 3 methods agree** — reducing false positives:

- **Rolling Z-score** — detects sudden spikes/drops vs recent mean
- **IQR fencing** — robust outlier detection for skewed distributions
- **Hour-of-day baseline** — catches anomalies that look normal globally but are wrong for that hour

### 4. Root Cause Classifier
Each detected anomaly is automatically classified using z-score signatures:
- Budget exhaustion: bidder count drops, bid value stays normal
- Bid shading failure: bid value drops, count stays normal
- CTR spike: CTR surges while bids stay flat
- Demand collapse: bidder count, bid value, and fill rate all drop together

### 5. Revenue at Risk Quantification
Every anomaly window is compared to rolling baseline RPI. The gap × estimated impressions per hour = **estimated revenue at risk**.

---

## Results

![Failure Modes](bh_chart1_failure_modes.png)

![Z-score Detection](bh_chart2_zscore.png)

![Detection Performance](bh_chart3_performance.png)

![Root Cause Fingerprints](bh_chart4_rootcause.png)

![Method Comparison](bh_chart5_methods.png)

---

## Key Metrics

| Metric | Value |
|---|---|
| Total anomalous hours injected | 35 |
| Total revenue at risk identified | ~$13,887 |
| Detection methods used | 3 (Z-score, IQR, Hour-of-day) |
| Keywords monitored | 6 |

---

## Why This Matters in Ads

Most ad platform monitoring stops at dashboard-level metrics — total revenue, total impressions. This system goes one layer deeper:

- **Per-keyword granularity** — problems in one keyword don't hide behind others
- **Multi-signal detection** — no single metric is reliable alone
- **Root cause output** — on-call engineers get a classified reason, not just an alert
- **Revenue framing** — every anomaly is quantified in dollars, making prioritization easier

---

## Tech Stack

- **Python** — simulation and detection logic
- **NumPy / SciPy** — statistical methods (Z-score, IQR, lognormal noise)
- **Pandas** — time series manipulation and rolling window stats
- **Matplotlib** — all visualizations

---

## Files

| File | Description |
|---|---|
| `bid_health_monitor.py` | Full pipeline code |
| `bh_chart1_failure_modes.png` | Four failure modes visualized |
| `bh_chart2_zscore.png` | Z-score timeline detection |
| `bh_chart3_performance.png` | Precision / recall / revenue at risk |
| `bh_chart4_rootcause.png` | Anomaly signature fingerprints |
| `bh_chart5_methods.png` | Detection method comparison |
| `bh_summary.json` | Machine-readable metrics output |
| `BidHealthMonitor_Portfolio.pdf` | Full portfolio writeup |
