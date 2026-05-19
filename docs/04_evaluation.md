# Step 4 — Evaluation

This guide describes how to measure the performance of the retrieval system, including threshold sensitivity analysis and final metric computation.

---

## Metrics

We evaluate retrieval performance using four complementary metrics:

**Precision@k** — fraction of correct matches in the top-k results:
```
P@k = correct matches in top-k / k
```

**Cover@k** — fraction of the target alphabet successfully retrieved:
```
Cover@k = unique correct symbols in top-k / alphabet size
```
A value close to 1.0 means the system discovered almost the entire character
set within a search budget of k results per query.

**Raw-Cover@k** — retrieval breadth regardless of correctness:
```
Raw-Cover@k = unique symbols (correct + incorrect) in top-k / alphabet size
```
Comparing Raw-Cover@k with Cover@k quantifies the hallucination rate.
This metric requires **no ground truth** and can be computed in fully unsupervised settings (see the script identification analysis in the paper).

**MRR** (Mean Reciprocal Rank) — efficiency of the ranking:
```
MRR = (1/|Q|) Σ 1/rank_i
```
where rank_i is the position of the first correct match for query i.

> **Note on P@1 vs P@5:** P@k is divided by k, not by the number of correct matches. Therefore P@1 ≥ P@5 is the *expected* behaviour when the system consistently ranks the best match first but retrieves noise in positions 2–5.

---

## 4.1 Threshold Sensitivity Analysis

The similarity threshold $τ$ controls the trade-off between Precision and Cover. Before computing final metrics, identify the optimal τ by running the
sensitivity analysis.

### Collect results at multiple thresholds

Use the HTML reporter (`html_tools/reporter.html`) to export a CSV for each value of τ from 0.50 to 1.00 in steps of 0.05.
Save all CSVs in:
```
output/results/performance/
├── results_ASV_112_th0.50.csv
├── results_ASV_112_th0.55.csv
...
├── results_ASV_112_th1.00.csv
```

### Compute the performance trend

```bash
python scripts/21_threshold_evaluation.py
```

Edit `METRIC_COLS` in the script to select which metrics to analyse:
```python
METRIC_COLS = ['adaptation_precision@5', 'adaptation_cover@5']
```

### Plot the trend

```bash
python scripts/22_threshold_plot.py
```

This generates the threshold sensitivity plot used in the paper (Figure 2).
The plot shows Precision@5 and Cover@5 vs τ for each document collection, with solid lines for the adapted method and dashed lines without adaptation.

### Select the optimal threshold

Based on the analysis, we identified **τ = 0.70** as the optimal threshold:
- Performance is stable for τ ≤ 0.70 (the "stability plateau")
- The benefit of style adaptation becomes most pronounced for τ > 0.70

---

## 4.2 Compute Final Performance Metrics

Once the threshold is chosen, compute the final metrics:

```bash
python scripts/23_result_analysis.py
```

The script reads the retrieval JSON files and the GT file, then outputs a summary CSV and a formatted table:

```
output/results/performance/
└── summary_results.csv
```

Example output:

| Model | P@1 | P@5 | Cover@1 | Cover@5 | MRR |
|---|---|---|---|---|---|
| ResNet50-trained | 0.457 | 0.416 | 0.457 | 0.533 | 0.494 |
| +SimCLR | 0.484 | 0.454 | 0.484 | 0.574 | 0.528 |
| +DANN | 0.525 | 0.482 | 0.525 | 0.637 | 0.577 |
| +SimCLR+DANN | 0.586 | 0.543 | 0.586 | 0.729 | 0.653 |
| +SimCLR+DANN+adapt | **0.595** | **0.536** | **0.595** | **0.733** | **0.661** |

---

## 4.3 Script Identification Analysis (Raw-Cover Heatmap)

To reproduce the script identification analysis (Section 4.4 of the paper):

```bash
python scripts/24_result_freqsyms.py
```

This uses the **most frequent symbols** from each script family as queries,computes Raw-Cover@5 at τ = 0.95 without any ground truth, and outputs the heatmap data used in Figure 3 of the paper.

---

## 4.4 Generate Full Report CSV

To generate a single consolidated CSV with all results across all models, documents and alphabets:

```bash
python scripts/25_create_report_csv.py
```

---

**Next step →** [05_gt_building.md](05_gt_building.md)