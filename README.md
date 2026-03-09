# CS165A Projects

Selected projects from **CS165A at UCSB**, focused on core artificial intelligence techniques implemented in Python.

This repository includes two course projects:

- **PA1:** A Naive Bayes classifier for predicting game outcomes from structured sports data
- **PA2:** An A* search-based agent for grid navigation and coin collection

## Projects

### PA1 — Naive Bayes Classifier
A command-line machine learning project that predicts outcomes using a custom **Naive Bayes** implementation.

Key ideas:
- data preprocessing with pandas and NumPy
- feature engineering from historical performance data
- Gaussian likelihoods for numerical features
- Laplace smoothing for categorical features
- prior and posterior probability computation
- prediction and evaluation on test data

Files:
- `pa1-naive-bayes/NaiveBayesClassifier.py`
- `pa1-naive-bayes/NaiveBayesClassifier.sh`

### PA2 — A* Search Agent
A search-based game agent that uses **A\*** pathfinding to navigate a grid, collect nearby coins, and move toward a goal while avoiding obstacles and blocked positions.

Key ideas:
- A* search
- Manhattan distance heuristic
- path reconstruction
- local decision-making based on nearby rewards
- state-based behavior switching between coin collection and goal seeking

Files:
- `pa2-a-star-agent/agent_A.py`

## Skills Demonstrated

- Python
- Machine learning fundamentals
- Probabilistic modeling
- Search algorithms
- Heuristic design
- Data preprocessing
- Command-line scripting
- Algorithmic problem solving

## Course Context

These projects were completed as part of **CS165A at the University of California, Santa Barbara**.

## Notes

This repository is intended to showcase course-based work and core AI concepts through clean, readable implementations.