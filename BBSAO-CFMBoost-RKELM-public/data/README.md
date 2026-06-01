# Data Directory

The original seismic damage-state dataset is **not included** in this public repository because it is subject to project data-management and confidentiality restrictions.

To reproduce the public demo, run:

```bash
python examples/run_public_demo.py
```

To use your own dataset, place a CSV/XLSX file in this directory and keep the following format:

| IM_01 | IM_02 | ... | IM_42 | label |
|------:|------:|----:|------:|:------|
| 0.123 | 0.456 | ... | 1.234 | F0 |

- Each row represents one sample.
- Feature columns should be numerical ground motion intensity measures or equivalent tabular predictors.
- The label column should contain damage-state labels.

Example command:

```bash
python examples/run_public_demo.py --data data/your_dataset.csv --label-col label
```
