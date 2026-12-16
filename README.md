# Phishing-email-detection-system
A Python command-line tool that detects phishing emails using text feature extraction, machine learning, and a local SQLite database.
Project Files

1.CLI Module: Runs the train, scan, and report commands.

2.Features Module: Cleans email text and extracts six phishing indicators (length, word count, links, urgency words, uppercase ratio, and exclamation marks).

3.Model Module: Trains Logistic Regression and Random Forest classifiers, tunes the detection threshold, and saves the trained model.

4.Database Module: Saves test results, live scans, predictions, and features in a local SQLite database.

5.Report Module: Prints a summary of total emails tested, flagged phishing emails, false positives, and false negatives.

6.Dataset: Email dataset archive used for training and testing.

