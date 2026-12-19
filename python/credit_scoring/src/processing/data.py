import pandas as pd 
from pathlib import Path
from sklearn.model_selection import  train_test_split

features_cols = ["Age", "Sex", "Job",
    "Housing", "Saving accounts", "Checking account",
    "Credit amount", "Duration", "Purpose",]
target_col = 'Risk'

def load_credit_data(csv_path: str | Path) -> pd.DataFrame:
    """Carga y validacion del dataset etiquetado de entrenamiento """
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo {csv_path.resolve()}"
        )

    df = pd.read_csv(csv_path)

    df = df.drop(columns =['Unnamed: 0'], errors = "ignore")

    if df.empty:
        raise ValueError("El dataset no contiene registros")

    expected_cols = set(features_cols + [target_col])
    actual_cols = set(df.columns)

    missing_cols = expected_cols - actual_cols
    extra_cols = actual_cols - expected_cols

    if missing_cols or extra_cols:
        raise ValueError(
            "Columnas inesperadas en el dataset."
            f"Faltantes: {sorted(missing_cols)}."
            f"Adicionales: {sorted(extra_cols)}.")

    valid_cols = df[target_col].isin(["good", "bad"])
    if not valid_cols.all():
        invalid_cols = df.loc[~valid_cols, target_col].unique().to_list()

        raise ValueError(
            f"Etiquetas de Risk no validas: {invalid_cols}"
        )
    return df.loc[:,features_cols +[target_col]].copy()
    
def split_credit_data(df: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Divide los datos de entrenamiento"""
    train_val, test = train_test_split(df, test_size = 0.20,random_state= random_state,stratify=df[target_col])
     
    train, validation = train_test_split(train_val, test_size = 0.25, random_state= random_state, stratify=train_val[target_col])


    return train, validation, test

