import os
import pandas as pd
from db import DB_PATH, get_connection, init_db


def print_report():
    init_db()
    if not os.path.exists(DB_PATH):
        print("Database not found.")
        return

    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM email_analyses", conn)
    conn.close()

    if df.empty:
        print("No analyses stored in SQLite yet.")
        return

    total_tested = len(df)
    flagged_phishing = int((df["predicted_label"] == 1).sum())

    labeled = df.dropna(subset=["actual_label"])
    if not labeled.empty:
        actual = labeled["actual_label"].astype(int)
        pred = labeled["predicted_label"].astype(int)
        false_positives = int(((pred == 1) & (actual == 0)).sum())
        false_negatives = int(((pred == 0) & (actual == 1)).sum())
    else:
        false_positives = 0
        false_negatives = 0

    summary = pd.DataFrame(
        [
            {
                "total_tested": total_tested,
                "flagged_phishing": flagged_phishing,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
            }
        ]
    )

    print("SQLite Summary Report:")
    print(summary.to_string(index=False))