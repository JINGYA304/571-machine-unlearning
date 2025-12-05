import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from ucimlrepo import fetch_ucirepo
import torch
from torch.utils.data import DataLoader, TensorDataset

def load_and_prep_data(test_size=0.2, random_state=42):
    """
    Loads and preprocesses the UCI Adult Income dataset.
    [cite: 69, 71, 72]
    """
    print("Loading Adult dataset...")
    # Fetch the dataset
    adult = fetch_ucirepo(id=2)
    
    # Create DataFrame
    X = adult.data.features
    y = adult.data.targets
    
    # Rename for clarity and drop 'fnlwgt' as it's not a predictive feature
    X = X.drop(columns=['fnlwgt'])
    
    # Convert target to binary (0 for <=50K, 1 for >50K) [cite: 72]
    y = y['income'].apply(lambda x: 1 if x.strip() in ('>50K', '>50K.') else 0).values
    
    # Identify categorical and numerical features
    categorical_features = X.select_dtypes(include=['object', 'category']).columns
    numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
    
    # Handle missing values (simple mode/median imputation)
    for col in categorical_features:
        mode = X[col].mode()[0]
        X[col] = X[col].fillna(mode)
        
    for col in numerical_features:
        median = X[col].median()
        X[col] = X[col].fillna(median)
        
    # Create preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='passthrough'
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    # Fit on training data and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names after transformation
    feature_names = preprocessor.get_feature_names_out()
    
    print(f"Data preprocessed. Input dimension: {X_train_processed.shape[1]}")
    
    return X_train_processed, X_test_processed, y_train, y_test, preprocessor, feature_names

def load_compas_data(test_size=0.2, random_state=42):
    """
    Loads and preprocesses the ProPublica COMPAS Recidivism dataset.
    Target: 'two_year_recid' (1 = re-offended, 0 = did not)
    """
    print("Loading COMPAS dataset...")
    url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
    
    try:
        df = pd.read_csv(url)
    except Exception as e:
        print(f"Error downloading COMPAS data: {e}")
        return None, None, None, None, None, None

    # --- Preprocessing (Standard ProPublica Filtering) ---
    # Filter out rows where data quality is poor or data is missing
    df = df[
        (df['days_b_screening_arrest'] <= 30) & 
        (df['days_b_screening_arrest'] >= -30) & 
        (df['is_recid'] != -1) & 
        (df['c_charge_degree'] != "O") & 
        (df['score_text'] != 'N/A')
    ]

    # Select relevant features
    # Note: We keep 'race' temporarily to ensure we don't drop rows with missing race if we need it for analysis later,
    # but we usually drop it from the TRAINING features to avoid explicit bias.
    features_to_keep = ['age', 'c_charge_degree', 'sex', 'priors_count', 'two_year_recid']
    
    # Create X and y
    # We explicitly drop race from the training inputs (X) to make the model "race-blind" (though proxies exist)
    X = df[features_to_keep].drop(columns=['two_year_recid'])
    y = df['two_year_recid'].values

    # Identify categorical and numerical features
    categorical_features = ['c_charge_degree', 'sex']
    numerical_features = ['age', 'priors_count']

    # Create preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first'), categorical_features)
        ],
        remainder='passthrough'
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    # Fit on training data and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names after transformation
    feature_names = preprocessor.get_feature_names_out()

    print(f"COMPAS Data preprocessed. Input dimension: {X_train_processed.shape[1]}")
    print(f"Train set size: {X_train_processed.shape[0]}")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor, feature_names

def create_dataloaders(X_train, y_train, X_test, y_test, batch_size=64):
    """
    Converts numpy arrays to PyTorch DataLoaders.
    """
    # Convert to Tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)
    
    # Create Datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor

if __name__ == '__main__':
    # Example usage
    X_train, X_test, y_train, y_test, preprocessor, _ = load_and_prep_data()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    train_loader, test_loader, _, _, _, _ = create_dataloaders(X_train, y_train, X_test, y_test)
    print(f"Train loader batches: {len(train_loader)}")
    print(f"Test loader batches: {len(test_loader)}")