# Results provenance

| File | Source | Cohort |
| --- | --- | --- |
| `paper_results.csv` | KIPS_C2025B0164 Table 1 | 100 randomly sampled test images in Section 4 |
| `legacy_summary.csv` | `jsma_attack_result/summary.txt` plus an aggregate from `per_image_log.csv` | 100 `Front_OK` images, 83 successes |
| `figures/paper_comparison.svg` | Table 1 success-rate column | Historical figure generated from the CSV |

Table 1 gives success rates as percentages. The second header states that perturbation, modified pixels and timing averages refer to successful samples. Perturbation is described as L2. The prose also labels its pixel count L1, and the implementation-level counting unit remains unverified.

The legacy JSMA summary gives 110.35 modified pixels for successful images. Its total time of 26,083.27 s across 100 images implies 260.83 s per image after rounding. Aggregating the 83 success rows in the matching per-image log gives 284.82 s, so the success-only filter alone does not account for Table 1's 100.83 s. The log's rounded per-image timings sum to within 0.01 s of the stored total. The sources do not establish a common timer, environment or test cohort. The clean `RecogResult` log was not pooled with the benchmark.
