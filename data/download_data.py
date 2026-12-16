from ucimlrepo import fetch_ucirepo
import pandas as pd
from pathlib import Path

ROOT=Path(__file__).parent.parent

DATA=ROOT/'data'

# fetch dataset
adult = fetch_ucirepo(id=2)

# data (as pandas dataframes)
x = adult.data.features
y = adult.data.targets

df=pd.concat([x,y],axis=1)
df.to_csv(DATA/'adult.csv',index=False)
