# PA1 — Naive Bayes Classifier

This project implements a **Naive Bayes classifier** in Python to predict game outcomes from CSV input data.

## Overview

The classifier combines:
- numerical feature modeling with Gaussian distributions
- categorical feature modeling with Laplace smoothing
- prior probability estimation
- feature engineering from recent team performance

The program reads training and test datasets, computes class statistics, generates predictions, and reports accuracy when labels are available.

## Features

- Converts recent win/loss streak strings into numeric features
- Engineers additional features such as:
  - point differential
  - turnover differential
  - home and away win ratios
- Handles categorical values with smoothing
- Supports unknown categorical values during prediction
- Prints predicted labels for test examples

## Files

- `NaiveBayesClassifier.py` — main classifier implementation
- `NaiveBayesClassifier.sh` — shell wrapper for running the classifier

## How to Run

```bash
./NaiveBayesClassifier.sh <train_data.csv> <test_data.csv>
```

Or directly:

```bash
python3 NaiveBayesClassifier.py <train_data.csv> <test_data.csv>
```

## Concepts Used

- Naive Bayes classification
- Gaussian likelihood estimation
- Laplace smoothing
- feature engineering
- model evaluation
- pandas / NumPy