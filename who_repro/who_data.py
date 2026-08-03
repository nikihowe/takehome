"""WHO Life Expectancy dataset, loaded exactly as Schaeffer et al. (2303.14151) do.

Source: https://www.kaggle.com/kumarajarshi/life-expectancy-who
CSV vendored from the paper's own repo so the numbers are byte-identical:
  https://github.com/RylanSchaeffer/Stanford-AI-Alignment-Double-Descent-Tutorial

Their loader (src/utils.py) does three things worth knowing about, because each
one moves the curve:
  - dropna over ALL columns, including the two the model never uses
  - drops "Income composition of resources" -- 17 features, not 18
  - no standardization and no intercept; raw units, wildly different scales

So the interpolation threshold sits at N = D = 17.
"""

import numpy as np
import pandas as pd

CSV = "data/Life Expectancy Data.csv"

FEATURES = [
    "Adult Mortality",
    "infant deaths",
    "Alcohol",
    "percentage expenditure",
    "Hepatitis B",
    "Measles ",
    " BMI ",
    "under-five deaths ",
    "Polio",
    "Total expenditure",
    "Diphtheria ",
    " HIV/AIDS",
    "GDP",
    "Population",
    " thinness  1-19 years",
    " thinness 5-9 years",
    "Schooling",
]
TARGET = "Life expectancy "


def load_who(path=CSV):
    """Returns X (N, 17) and y (N,) as float arrays."""
    df = pd.read_csv(path)
    df.dropna(inplace=True)
    return df[FEATURES].values.astype(float), df[TARGET].values.astype(float)
