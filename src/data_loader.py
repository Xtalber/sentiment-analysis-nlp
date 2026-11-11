"""Data loader for Sentiment Analysis (UCI Sentiment Labelled Sentences)."""
from pathlib import Path
import zipfile
import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip"


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    combined_path = base / "sentiment_combined.csv"
    if not combined_path.exists():
        zip_path = base / "sentiment.zip"
        if not zip_path.exists():
            resp = requests.get(URL, timeout=60)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        rows = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in zf.namelist():
                if name.endswith("_labelled.txt"):
                    content = zf.read(name).decode("utf-8", errors="ignore")
                    for line in content.splitlines():
                        parts = line.rsplit("\t", 1)
                        if len(parts) == 2 and parts[1].strip() in {"0", "1"}:
                            rows.append({"text": parts[0].strip(), "sentiment": int(parts[1].strip())})
        pd.DataFrame(rows).to_csv(combined_path, index=False)
    df = pd.read_csv(combined_path)
    return df, "sentiment"
