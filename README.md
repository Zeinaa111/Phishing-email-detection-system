# Phishing-email-detection-system

Python-based command line application that utilizes text feature extraction, machine learning and local SQLite database to detect phishing emails.

## Project Files

* **CLI Module:** Runs the `train`, `scan`, and `report` commands.
* **Features Module:** Cleans email text and extracts six phishing indicators (length, word count, links, urgency words, uppercase ratio, and exclamation marks).
* **Model Module:** Trains Logistic Regression and Random Forest classifiers, tunes the detection threshold, and saves the trained model.
* **Database Module:** Saves test results, live scans, predictions, and features in a local SQLite database.
* **Report Module:** Prints a summary of total emails tested, flagged phishing emails, false positives, and false negatives.
* **Dataset:** Email dataset archive used for training and testing.
* **Setup Script:** Single automated script that installs libraries, trains the models, sets up the database, and runs sample scans in one step.

## How to Run

1. Run the one time initialization script for installing libraries, training the model, initializing the database, and performing sample scans.
2. Or run the following three commands manually: training on the dataset, scanning an email, and displaying the database report.

## Results

* **Random Forest:** 99.63% accuracy (0.0039 false positive rate)
* **Logistic Regression:** 99.44% accuracy (0.0081 false positive rate)


