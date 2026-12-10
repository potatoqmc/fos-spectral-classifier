# Data

Raw experimental data are **not** distributed with this repository.

Place your data here as one sub-folder per class:

    data/
    ├── class_0/
    │   └── samples.csv
    ├── class_1/
    │   └── samples.csv
    └── class_2/
        └── samples.csv

For a self-contained test, run:

    python examples/generate_demo_data.py --out ./data/demo
