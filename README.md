# DIN & DIEN on Synthetic Data

This project reproduces and compares **DIN (Deep Interest Network)** and a simplified **DIEN (Deep Interest Evolution Network)** on synthetic data.

本项目基于合成数据，复现并对比了 **DIN（深度兴趣网络）** 与简化版 **DIEN（深度兴趣演化网络）**，并绘制 Loss / AUC 曲线。

## Features
- Synthetic dataset for CTR prediction
- DIN implementation with attention pooling
- Simplified DIEN with GRU-based interest evolution
- Training & evaluation with visualization

## Results
- Both DIN and DIEN converge properly
- DIEN shows better AUC compared to DIN
- Curves (Loss & AUC) plotted for comparison

## Future Work
- Add auxiliary loss (as in DIEN paper)
- Implement AUGRU cell
- Test on real-world datasets (Criteo, Amazon Reviews)

## Dependencies
```
torch
numpy
pandas
matplotlib
scikit-learn
```

## Run
```bash
pip install -r requirements.txt
```
Then open `main.ipynb` and run all cells.
