import pandas as pd

def read_csv_safely(file):
    try:
        file.seek(0)
    except Exception:
        pass
    try:
        return pd.read_csv(file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="cp1256")
