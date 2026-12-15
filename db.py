import sqlite3

DB_PATH = "phishing_detection.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS email_analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        row_index INTEGER,
        actual_label INTEGER,
        predicted_label INTEGER,
        phishing_probability REAL,
        model_name TEXT,
        text_preview TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS extracted_features (
        analysis_id INTEGER,
        char_len INTEGER,
        word_count INTEGER,
        url_count INTEGER,
        urgency_count INTEGER,
        upper_ratio REAL,
        exclam_count INTEGER,
        FOREIGN KEY (analysis_id) REFERENCES email_analyses(id)
    )
    """)

    conn.commit()
    conn.close()


def save_analysis_rows(rows: list[dict]):
    init_db()
    conn = get_connection()
    cur = conn.cursor()

    for r in rows:
        cur.execute(
            """
            INSERT INTO email_analyses
            (row_index, actual_label, predicted_label, phishing_probability, model_name, text_preview)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                r.get("row_index"),
                r.get("actual_label"),
                int(r["predicted_label"]),
                float(r["phishing_probability"]),
                r["model_name"],
                r["text_preview"],
            ),
        )
        analysis_id = cur.lastrowid
        f = r["features"]
        cur.execute(
            """
            INSERT INTO extracted_features
            (analysis_id, char_len, word_count, url_count, urgency_count, upper_ratio, exclam_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                int(f["char_len"]),
                int(f["word_count"]),
                int(f["url_count"]),
                int(f["urgency_count"]),
                float(f["upper_ratio"]),
                int(f["exclam_count"]),
            ),
        )

    conn.commit()
    conn.close()