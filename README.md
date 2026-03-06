# Dual-Branch Distance-Aware Neural Solver 

This repository contains the implementation code for the paper "Dual-Branch Distance-Aware Neural Solver for Cross-Distribution Vehicle Routing Problems". 

## Overview

This implementation provides a neural constructive solver designed to improve cross-distribution generalization for combinatorial routing problems. The code reproduces the evaluation results presented in Section 5 of the paper, specifically:

- **Table 3 & 4**: Performance on synthetic CVRP/TSP datasets across seven distinct spatial distributions: Uniform, Cluster, Mixed, Grid, Implosion, Expansion, and Explosion.
- **Table 5 & 6**: Performance on CVRPLIB (Set-X)/TSPLIB instances with 100-200 nodes

## Repository Structure

```
.
├── CVRP/                    # CVRP training and testing code
│ ├── data/
│ ├── log/
│ ├── test_results/
│ ├── VRPLib/
│ ├── weights/
│ ├── config.yml
│ ├── CVRPEnv.py
│ ├── CVRPModel.py
│ ├── generate_data.py
│ ├── model.py
│ ├── test.py
│ ├── test_vrplib.py
│ ├── train.py
│ └── utils.py
├── TSP/                     # TSP training and testing code
├── requirements.txt
└── README.md
```

## File Descriptions

### `*/config.yml`
This configuration file defines the settings for both model training and performance evaluation.

### `*/model.py`
The DBDA architecture builds upon the POMO framework with three novel modules, including:
- **Global-Local Feature Fusion Module (GLFFM)**: Multi-scale structural representation combining global and local features
- **Distance-Aware Multi-head Attention Mechanism (DAMAM)**: Attention mechanism incorporating geometric distance
- **Penalty-Augmented Decoding Module (PADM)**: Regulating routing decisions during solution construction

### `*/train.py`
The main training pipeline for DBDA implements POMO-based reinforcement learning:
- **Training**: Mixed-distribution training for enhanced generalization
- **Persistence**: Automatic model checkpoint saving
- **Monitoring**: Comprehensive training log recording

### `*/test.py`
Implements the inference and evaluation procedures for trained models. It supports greedy and sampling decoding, multi-start inference, and performance evaluation on synthetic datasets.

### `*/test_vrplib.py`
Evaluates model performance on benchmark datasets, including CVRPLIB (Set-X) and TSPLIB.

### `requirements.txt`
Lists all required Python packages with their specific versions to ensure reproducibility.

## Results

The experimental results are organized into four directories based on the machine learning method and estimation approach:

- **`test_results/DBDA_vrplib.json`**: Contains results for the CVRPLIB (Set-X)
- **`test_results/DBDA_tsplib.json`**: Contains results for the TSPLIB

Each JSON file includes:
- Instance name
- Optimal solution
- Best cost
- Gap (%)
- Scale information

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd <repository-directory>
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. You can configure properity in `*/config.yml`:
   - Decoding type (greedy / sampling)
   - Problem size
   - Dataset path
   - Model checkpoint

2. To train DBDA on CVRP on CVRP/TSP:
```bash
# train CVRP model
python CVRP/train.py

# train TSP model
python TSP/train.py
```

3. To evaluate a trained model on CVRP/TSP synthetic datasets:
```bash
# test CVRP synthetic datasets
python CVRP/test.py

# test TSP synthetic datasets
python TSP/test.py
```

4. To evaluate a trained model on CVRPLIB (Set-X)/TSPLIB benchmarks:
```bash
# test CVRPLIB (Set-X)
python CVRP/test_vrplib.py

# test TSPLIB
python TSP/test_tsplib.py
```

## Notes

- This is a demo version
- The code is optimized for clarity and reproducibility
- Computation time may vary depending on the size of simulations and hardware specifications
