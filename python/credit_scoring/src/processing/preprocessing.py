import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import  FunctionTransformer
from sklearn.preprocessing  import OneHotEncoder
from sklearn.preprocessing import StandardScaler


features_cols = ["Age", "Sex", "Job",
    "Housing", "Saving accounts", "Checking account",
    "Credit amount", "Duration", "Purpose",]

numeric_cols = ["Age","Credit amount","Duration"]
categorical_cols = ["Sex","Job","Housing","Saving accounts", "Purpose", "Checking account"]

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:

    features = df.loc[:,features_cols].copy()

    features["Saving accounts"] = features["Saving accounts"].fillna("unknown_or_not_savings")

    features["Checking account"] = features["Checking account"].fillna("no_checking_account")

    return features

def build_preprocessor() ->  Pipeline:
    column_transformer = ColumnTransformer(transformers=
        [
            ("numeric", StandardScaler(), numeric_cols,),
        ("categorical", OneHotEncoder(handle_unknown="ignore", 
        sparse_output=False, 
        dtype=np.float32), categorical_cols),
    ], remainder="drop",

    )

    return Pipeline(steps = [("prepare", FunctionTransformer(prepare_features, 
        validate=False,
        feature_names_out ="one-to-one", ),),
        ("columns", column_transformer),]
    )