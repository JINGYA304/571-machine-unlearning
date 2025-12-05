# main.py
import random
import os
import numpy as np
import torch

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # The following two lines force deterministic algorithms (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Call this immediately
seed_everything(42)

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import time

from data_loader import load_and_prep_data
from data_loader import load_german_data
from data_loader_COMPAS import load_compas_data
from model import get_model
from train_teacher import train_model
#from unlearning_adult import selective_knowledge_distillation #no freezing
from unlearning_german import selective_knowledge_distillation #train layer2 and output layer
#from unlearning import selective_knowledge_distillation #only train output layer
from evaluation import (
    evaluate_utility, 
    evaluate_forgetting_quality, 
    run_membership_inference_attack,
    evaluate_forget_set_influence
)

# --- 1. Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

DATASET_NAME = "COMPAS"  # <---  "Adult" or"German" or "COMPAS"

# Model/Training Params
INPUT_DIM = -1 
EPOCHS = 20
LR = 1e-3
BATCH_SIZE = 64  # if German datset is too small，try 64 #adult 256

# Unlearning Params
UNLEARN_EPOCHS = 5
UNLEARN_LR = 5e-5
DISTILL_ALPHA = 10
DISTILL_BETA = 0.005
PSEUDO_SAMPLES = 10000 # German datset only has 1000 data, decrease to 2000 if needed #adult 10000

# --- 2. Load and Prepare Data (Dynamic Switch) ---
if DATASET_NAME == "Adult":
    # load Adult dataset
    X_train, X_test, y_train, y_test, preprocessor, feature_names = load_and_prep_data()
    # Adult forget set (Occupation: Exec-managerial)
    target_forget_col = "cat__occupation_Exec-managerial"

elif DATASET_NAME == "German":
    # load German dataset
    from data_loader import load_german_data 
    X_train, X_test, y_train, y_test, preprocessor, feature_names = load_german_data()
    
    # ---  (Auto-find) ---
    # we want to find "foreign worker" (Attribute 20) and "A201" (yes)
    # find feature_names including "A201"
    found_cols = [col for col in feature_names if "A201" in col]
    
    if len(found_cols) > 0:
        target_forget_col = found_cols[0]
        print(f"Auto-detected target column: {target_forget_col}")
    else:
        # if no A201，print out to check
        print("Warning: Could not auto-detect 'A201'. Available features:")
        print(feature_names)
        # use a default one or exit
        target_forget_col = "cat__foreign_worker_A201"

elif DATASET_NAME == "COMPAS":
    # Load COMPAS dataset
    X_train, X_test, y_train, y_test, preprocessor, feature_names = load_compas_data()
    
    # print("Feature names:", feature_names)

    # Set target forget column
    # 在 data_loader 中我们对 OneHotEncoder 用了 drop='first'。
    # c_charge_degree 有 'F' (Felony) 和 'M' (Misdemeanor)。'F' 通常被 drop 掉作为基准。
    # 所以特征名里应该有 'cat__c_charge_degree_M'。
    
    target_col_keyword = "c_charge_degree_M" # 尝试遗忘“轻罪”样本
    
    found_cols = [col for col in feature_names if target_col_keyword in col]
    
    if len(found_cols) > 0:
        target_forget_col = found_cols[0]
        print(f"Targeting to forget column: {target_forget_col}")
    else:
        # 如果找不到轻罪，尝试找性别（例如遗忘男性样本用于测试）
        print(f"Warning: Could not find '{target_col_keyword}'. Switching to Sex attribute.")
        found_sex = [col for col in feature_names if "sex" in col]
        if len(found_sex) > 0:
            target_forget_col = found_sex[0]
            print(f"New Target: {target_forget_col}")
        else:
            raise ValueError("Could not find a valid categorical column to forget in COMPAS.")

else:
    raise ValueError("Unknown Dataset Name")

INPUT_DIM = X_train.shape[1]

# Convert all data to Tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# Create full dataloaders
full_train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
full_train_loader = DataLoader(full_train_dataset, batch_size=BATCH_SIZE, shuffle=True)

test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 3. Define Forget/Retain Sets ---
try:
    # use previous if/else target_forget_col
    forget_col_name = target_forget_col
    
    # print("Available features:", feature_names)
    
    forget_col_idx = np.where(feature_names == forget_col_name)[0][0]
    
    forget_indices = (X_train_tensor[:, forget_col_idx] == 1).numpy()
    retain_indices = ~forget_indices
    
    # Retain Set
    X_retain, y_retain = X_train_tensor[retain_indices], y_train_tensor[retain_indices]
    retain_dataset = TensorDataset(X_retain, y_retain)
    retain_loader = DataLoader(retain_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Forget Set
    X_forget, y_forget = X_train_tensor[forget_indices], y_train_tensor[forget_indices]
    forget_dataset = TensorDataset(X_forget, y_forget)
    forget_loader = DataLoader(forget_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"\nDefined data subsets for {DATASET_NAME}:")
    print(f"  Target Attribute: {forget_col_name}")
    print(f"  Full train set:   {len(y_train_tensor)} samples")
    print(f"  Retain set:       {len(y_retain)} samples")
    print(f"  Forget set:       {len(y_forget)} samples")
    
except IndexError:
    print(f"ERROR: Could not find column '{forget_col_name}'.")
    print("Please check the 'Available features' print above to find the correct name.")
    print("Exiting.")
    exit()
except Exception as e:
    print(f"Error defining forget/retain sets: {e}")
    exit()

# Dictionary to store training times
training_times = {}

# --- 4. Train Models ---

# A. Teacher Model
print("\n--- Training Teacher Model (on Full Data) ---")
teacher_model = get_model(INPUT_DIM)
start_t = time.time()
teacher_model = train_model(teacher_model, full_train_loader, EPOCHS, LR, DEVICE)
end_t = time.time()
training_times["Teacher (Original)"] = end_t - start_t
torch.save(teacher_model.state_dict(), "teacher_model.pth")
print(f"Teacher Training Time: {training_times['Teacher (Original)']:.2f}s")

# B. Retrained Model (Gold Standard)
print("\n--- Training Retrained Model (on Retain Data) ---")
retrained_model = get_model(INPUT_DIM)
start_t = time.time()
retrained_model = train_model(retrained_model, retain_loader, EPOCHS, LR, DEVICE)
end_t = time.time()
training_times["Retrained (Gold Standard)"] = end_t - start_t
torch.save(retrained_model.state_dict(), "retrained_model.pth")
print(f"Retraining Time: {training_times['Retrained (Gold Standard)']:.2f}s")

# C. Unlearned Model (Source-Free)
print("\n--- Performing Source-Free Unlearning (with Model Inversion) ---")
unlearn_teacher = get_model(INPUT_DIM)
unlearn_teacher.load_state_dict(torch.load("teacher_model.pth"))

start_t = time.time()
# This now calls the UPDATED function in unlearning.py that uses Model Inversion
unlearned_model = selective_knowledge_distillation(
    teacher_model=unlearn_teacher,
    forget_data_loader=forget_loader,
    input_dim=INPUT_DIM,
    epochs=UNLEARN_EPOCHS,
    lr=UNLEARN_LR,
    device=DEVICE,
    alpha=DISTILL_ALPHA,
    beta=DISTILL_BETA,
    num_pseudo_samples=PSEUDO_SAMPLES
)
end_t = time.time()
training_times["Unlearned (Ours)"] = end_t - start_t
torch.save(unlearned_model.state_dict(), "unlearned_model.pth")
print(f"Unlearning Time: {training_times['Unlearned (Ours)']:.2f}s")

# --- 5. Run Evaluations ---
print("\n" + "="*30)
print(" MODEL EVALUATION RESULTS")
print("="*30)

models_to_evaluate = {
    "Teacher (Original)": teacher_model,
    "Retrained (Gold Standard)": retrained_model,
    "Unlearned (Ours)": unlearned_model
}

results = {}

for name, model in models_to_evaluate.items():
    print(f"\n--- Evaluating: {name} ---")
    model.to(DEVICE)
    model_results = {}
    
    # 1. Training Time (New Metric)
    model_results['training_time'] = training_times.get(name, 0.0)
    
    # 2. Utility Preservation (on test set)
    print("\n[Utility on Test Set]")
    utility = evaluate_utility(model, test_loader, device=DEVICE)
    model_results.update(utility)
    
    # 3. Privacy (MIA)
    print("\n[Privacy (MIA)]")
    if name == "Teacher (Original)":
        mia_loader = full_train_loader
    else:
        mia_loader = retain_loader
        
    mia = run_membership_inference_attack(
        target_model=model,
        target_train_loader=mia_loader,
        target_test_loader=test_loader,
        device=DEVICE
    )
    model_results.update(mia)
    
    # 4. Influence Estimation (on forget set)
    print("\n[Influence on Forget Set]")
    influence = evaluate_forget_set_influence(model, forget_loader, device=DEVICE)
    model_results.update(influence)
    
    results[name] = model_results

# 5. Forgetting Quality (Compare Unlearned vs Retrained)
print("\n--- Evaluating: Forgetting Quality (Unlearned vs. Retrained) ---")
forget_quality = evaluate_forgetting_quality(
    unlearned_model=unlearned_model,
    retrained_model=retrained_model,
    test_loader=test_loader,
    device=DEVICE
)
results["Unlearned (Ours)"].update(forget_quality)


# --- 6. Display Summary ---
print("\n" + "="*30)
print(" FINAL RESULTS SUMMARY")
print("="*30)
results_df = pd.DataFrame(results).T

# Reorder columns for logical flow: Time -> Utility -> Privacy -> Unlearning Success
all_cols = [
    'training_time', 
    'accuracy', 'f1', 'test_loss', 
    'mia_accuracy', 
    'forget_acc', 'forget_loss',
    'kl_div', 'cosine_sim'
]
# Filter to ensure we only select columns that actually exist in the results
present_cols = [c for c in all_cols if c in results_df.columns]
results_df = results_df.reindex(columns=present_cols)

print(results_df.to_markdown(floatfmt=".4f"))

# Calculate efficiency
t_retrain = training_times["Retrained (Gold Standard)"]
t_unlearn = training_times["Unlearned (Ours)"]
if t_unlearn > 0:
    speedup = t_retrain / t_unlearn
    print(f"\n efficiency Analysis:")
    print(f"  Retraining Time: {t_retrain:.2f}s")
    print(f"  Unlearning Time: {t_unlearn:.2f}s")
    print(f"  Speedup Factor:  {speedup:.2f}x (Higher is better)")