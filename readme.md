# Curriculum Domain Randomization for Sim-to-Real Transfer

A study on closing the **reality gap** in legged locomotion using the MuJoCo **Hopper** environment.
We train SAC (Soft Actor-Critic) policies under three conditions — No DR, UDR, and CDR —
and evaluate how well each transfers from simulation to a mismatched target domain.

---

## The Problem

Policies trained in simulation often fail when deployed in the real world due to mismatches
in physical parameters (mass, friction, etc.). This is known as the **reality gap**.
Domain Randomization is a standard technique to address it — but how you randomize matters.

---

## Methods Compared

| Method | Description |
|---|---|
| **No DR** | Trained on source domain only, no randomization |
| **UDR** | Uniform Domain Randomization — random masses sampled uniformly each episode |
| **CDR** | Curriculum Domain Randomization — starts with small perturbations, expands range as performance improves |
| **Oracle** | Trained directly on target domain (upper bound) |

---

## Key Results

| Method | Source Reward | Target Reward | Performance Drop |
|---|---|---|---|
| No DR | 1475 | 964 | 34.7% |
| UDR | 1563 | 881 | 43.6% |
| **CDR** | **1587** | **1063** | **33.0%** |
| Oracle | — | 1703 | — |

CDR achieves the **highest source performance** and the **smallest reality gap**.

---

## Robustness Analysis

Policies were evaluated across a grid of thigh and foot mass values to visualize
how performance degrades under dynamics mismatch. CDR shows significantly more
uniform coverage compared to No DR and UDR.

![Results Comparison](Results_Comparison.png)
![Robustness Heatmap CDR](heatmap_CDR.png)
![Performance Drop](PerformanceDrop.png)

---

## Project Structure
├── train.py               # Source/target domain training

├── UDRTraining.py         # Uniform Domain Randomization training

├── CDR                    # Curriculum Domain Randomization training

├── Robustness             # Heatmap robustness evaluation

├── PlotGraph              # Results bar chart

├── MorePlots              # Performance drop & robustness score plots

├── env/                   # Custom Hopper environment (source & target)

├── models/                # Trained SAC models



---

## Dependencies

```bash
pip install -r requirements.txt
```

---

