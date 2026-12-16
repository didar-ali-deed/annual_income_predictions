import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

def load():
    df = pd.read_csv(DATA / "adult.csv")
    return df
