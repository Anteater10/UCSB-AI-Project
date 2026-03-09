#!/bin/bash
if [ "$#" -ne 2 ]; then
    echo "Usage: ./NaiveBayesClassifier.sh <train_data.csv> <test_data.csv>"
    exit 1
fi
python3 NaiveBayesClassifier.py "$1" "$2"
    