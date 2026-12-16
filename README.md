# Phishing-email-detection-system

A Python command-line tool that detects phishing emails using text feature extraction, machine learning, and a local SQLite database.

## Project Files

* **CLI Module:** Runs the `train`, `scan`, and `report` commands.
* **Features Module:** Cleans email text and extracts six phishing indicators (length, word count, links, urgency words, uppercase ratio, and exclamation marks).
* **Model Module:** Trains Logistic Regression and Random Forest classifiers, tunes the detection threshold, and saves the trained model.
* **Database Module:** Saves test results, live scans, predictions, and features in a local SQLite database.
* **Report Module:** Prints a summary of total emails tested, flagged phishing emails, false positives, and false negatives.
* **Dataset:** Email dataset archive used for training and testing.
* **Setup Script:** Single automated script that installs libraries, trains the models, sets up the database, and runs sample scans in one step.

## How to Run

1. Run the single setup script to install dependencies, train the model, initialize the database, and run sample scans automatically.
2. Or run the three commands manually: train on the dataset, scan an email message, and print the database report.

## Results

* **Random Forest:** 99.63% accuracy (0.0039 false positive rate)
* **Logistic Regression:** 99.44% accuracy (0.0081 false positive rate)


