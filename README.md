# Numerical Optimization - Fraud Detection with L1 Regularization

## Overview

This project implements fraud detection in telecommunications using L1 regularization (Lasso) techniques. The work demonstrates the application of numerical optimization methods to identify fraudulent patterns in Call Detail Records (CDR) data.

## Objectives

- Detect fraudulent telecommunications transactions using L1 regularization
- Apply Lasso regression for feature selection
- Implement optimization algorithms (Gradient Descent, Coordinate Descent)
- Compare L1 vs L2 regularization effectiveness
- Handle imbalanced datasets in fraud detection

## Dataset

realtime_cdr_fraud_dataset.csv - Real-time Call Detail Records with fraud labels
- Features: Call duration, frequency, location, time patterns
- Target: Fraud binary classification (0: legitimate, 1: fraud)

## Technologies Used

- Python 3.8+
- NumPy
- Scikit-learn
- Pandas
- Matplotlib/Seaborn
- Jupyter Notebook

## Project Structure

```
.
├── notebook (1).ipynb                    # Main optimization notebook
├── Fraud_Detection_with_L1 (1).pdf      # Project report & methodology
├── realtime_cdr_fraud_dataset.csv       # CDR dataset with fraud labels
└── README.md
```

## Getting Started

### Prerequisites

```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
```

### Running the Project

1. Clone this repository
2. Open the Jupyter Notebook:
   ```bash
   jupyter notebook "notebook (1).ipynb"
   ```
3. Execute cells sequentially to see optimization in action

## Key Concepts

### L1 Regularization (Lasso)
- Penalty term: λ Σ|wi|
- Effect: Sparse solutions (many weights = 0)
- Use case: Automatic feature selection

### Optimization Algorithms
- Gradient Descent - First-order optimization
- Coordinate Descent - Efficient for L1 problems
- Proximal Gradient - Handles non-differentiable L1 term

### Fraud Detection Pipeline
```
Data → Feature Engineering → L1 Regularization → Model Training → Evaluation
```

## Results

- Fraud detection accuracy achieved
- Feature importance identified through L1 sparsity
- Comparison of L1 vs L2 regularization
- ROC-AUC curves and confusion matrices

## Documentation

- Full report: Fraud_Detection_with_L1 (1).pdf
- Implementation: notebook (1).ipynb

## References

- Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning
- Boyd, S., & Vandenberghe, L. (2004). Convex Optimization

## License

This project is part of academic coursework at AIMS Senegal.
