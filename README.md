# FOS-Spectral-Classifier

Companion code for **"Frequency-encoded optical scattering microfluidics
for rapid and sensitive bacterial profiling"** (Qi et al., Biosens.
Bioelectron., in press).

This repository provides the AI-driven spectral recognition component
described in the paper: a from-scratch multi-layer perceptron (MLP) that
classifies FFT-encoded spectral fingerprints. Implemented in NumPy, with
optional GPU acceleration via CuPy. No deep-learning framework required.

## Install

    git clone https://github.com/potatoqmc/fos-spectral-classifier.git
    cd fos-spectral-classifier
    pip install -r requirements.txt

For GPU acceleration, install a CuPy wheel matching your CUDA version
(tested with `cupy-cuda12x==14.1.1` on CUDA 12.x; the code falls back to
CPU automatically if CuPy is not installed):

    # CUDA 11.x
    pip install cupy-cuda11x
    # CUDA 12.x
    pip install cupy-cuda12x

## Quick start

    python examples/generate_demo_data.py --out ./data/demo   # synthetic demo data
    python main.py                                             # train
    python predict.py                                          # predict

Training writes `model_weights.pkl`, `confusion_matrix.png`,
`training_history.png`, `roc_curves.png` and `class_metrics_bar.png`
into `results/`.

## Data format

One sub-folder per class; each CSV is a single sample matrix
(`n_rows x n_features`), each row being one sample:

    data/demo/
    ├── class_0/samples.csv
    ├── class_1/samples.csv
    └── class_2/samples.csv

Raw experimental data are **not** distributed with this repository.
`examples/generate_demo_data.py` generates synthetic random data only.

## Configuration

Edit `configs/config_demo.py` to adapt the network to your own data.

## Citation

If you use this code, please cite:

> Qi, M.; Zhang, X.; Liu, H.; Chin, L. K.; Chen, C.-H.
> *Frequency-encoded optical scattering microfluidics for rapid and sensitive
> bacterial profiling.* Biosensors and Bioelectronics (in press).

## License

MIT
