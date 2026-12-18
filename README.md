# Phishing-email-detection-system

Python-based command line application that utilizes text feature extraction, machine learning and local SQLite database to detect phishing emails.

## Project Files

CLI Module:** Runs the `train`, `scan`, and `report` commands.

Features Module: Performs email cleaning and detects six phishing features (length, word count, links, urgency words, upper case percentage, and exclamation marks).

Model Module: Train Logistic Regression and Random Forest algorithms, adjust the detection threshold, and save the trained model.

Database Module: Store test data, live analysis, predictions, and features in the local SQLite database.

Report Module: Prints the report on total number of emails tested, detected phishing emails, false positives, and false negatives.

Dataset: Email dataset to be used for training and testing.
Setup Script: One single script to install libraries, train the models, setup the database and perform sample tests.

## How to Run

1. Run the one time initialization script for installing libraries, training the model, initializing the database, and performing sample scans.
2. Or run the following three commands manually: training on the dataset, scanning an email, and displaying the database report.

## Results

* **Random Forest:** 99.63% accuracy (0.0039 false positive rate)
* **Logistic Regression:** 99.44% accuracy (0.0081 false positive rate)


