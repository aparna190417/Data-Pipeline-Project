import pandas as pd

REQUIRED_COLUMNS = ['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def validate_data(df: pd.DataFrame):
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    df = df.drop('Cabin', axis=1, errors='ignore')

    return df

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['FamilySize'] = df['SibSp'] + df['Parch']
    df['IsAlone'] = (df['FamilySize'] == 0).astype(int)

    return df

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)
    df = df.drop(['Name', 'Ticket', 'PassengerId'], axis=1, errors='ignore')

    return df

def preprocess_pipeline(path: str) -> pd.DataFrame:
    df = load_data(path)
    validate_data(df)

    df = clean_data(df)
    df = feature_engineering(df)
    df = encode_features(df)

    return df