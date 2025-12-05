# evaluation.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def get_predictions(model, data_loader, device):
    """
    Helper to get model predictions (logits, probabilities, and binary preds).
    """
    model.eval()
    all_logits = []
    all_probs = []
    all_preds = []
    all_labels = []
    
    criterion = nn.BCEWithLogitsLoss(reduction='sum')
    total_loss = 0
    
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            probs = torch.sigmoid(logits)
            preds = probs > 0.5
            
            all_logits.append(logits.cpu())
            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            
            total_loss += criterion(logits, labels).item()
            
    avg_loss = total_loss / len(all_labels[0])
    
    return (torch.cat(all_logits), torch.cat(all_probs), 
            torch.cat(all_preds), torch.cat(all_labels), avg_loss)

def evaluate_utility(model, test_loader, device):
    """
    Calculates utility preservation metrics:
    Accuracy, Precision, Recall, F1-score.
    """
    print("Evaluating model utility...")
    _, _, y_pred, y_true, test_loss = get_predictions(model, test_loader, device)
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  Test Loss: {test_loss:.4f}")
    
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "test_loss": test_loss}

def evaluate_forgetting_quality(unlearned_model, retrained_model, test_loader, device):
    """
    Measures the divergence between the unlearned and retrained models' 
    predictions. Handles Binary Classification Correctly.
    """
    print("Evaluating forgetting quality...")
    
    logits_unlearned, _, _, _, _ = get_predictions(unlearned_model, test_loader, device)
    logits_retrained, _, _, _, _ = get_predictions(retrained_model, test_loader, device)
    
    # Check if this is binary classification (1 output node)
    if logits_unlearned.shape[1] == 1:
        # Binary Case: We must construct [P(class=0), P(class=1)]
        
        # 1. Target (Unlearned): Probabilities
        # P(class=1)
        p_pos = torch.sigmoid(logits_unlearned)
        # P(class=0) = 1 - P(class=1)
        probs_unlearned = torch.cat([1 - p_pos, p_pos], dim=1)
        
        # 2. Input (Retrained): Log-Probabilities
        # Log(P(class=1)) = LogSigmoid(x)
        log_pos = F.logsigmoid(logits_retrained)
        # Log(P(class=0)) = LogSigmoid(-x)
        log_neg = F.logsigmoid(-logits_retrained)
        log_probs_retrained = torch.cat([log_neg, log_pos], dim=1)
        
    else:
        # Multi-class Case
        probs_unlearned = F.softmax(logits_unlearned, dim=1)
        log_probs_retrained = F.log_softmax(logits_retrained, dim=1)

    # 1. KL Divergence
    # Note: reduction='batchmean' aligns strictly with math definition
    kl_div = F.kl_div(log_probs_retrained, probs_unlearned, log_target=False, reduction='batchmean')
    
    # 2. Cosine Similarity
    cos_sim = F.cosine_similarity(logits_unlearned, logits_retrained, dim=1).mean()
    
    print(f"  Prediction KL Divergence (Unlearned vs Retrained): {kl_div.item():.4f}")
    print(f"  Prediction Cosine Similarity (Unlearned vs Retrained): {cos_sim.item():.4f}")
    
    return {"kl_div": kl_div.item(), "cosine_sim": cos_sim.item()}

def run_membership_inference_attack(target_model, 
                                    target_train_loader, 
                                    target_test_loader, 
                                    device):
    """
    Runs a simple Membership Inference Attack (MIA) to assess privacy.
    Lower attack accuracy is better (means members and non-members are indistinguishable).
    """
    print("Running Membership Inference Attack (MIA)...")
    
    # 1. Get posteriors for members (Training Data)
    _, member_probs, _, _, _ = get_predictions(target_model, target_train_loader, device)
    
    # 2. Get posteriors for non-members (Test Data)
    _, non_member_probs, _, _, _ = get_predictions(target_model, target_test_loader, device)
    
    # --- FIX: Balance the classes (50/50 split) ---
    # We must have equal numbers of members and non-members to get a valid score.
    min_len = min(len(member_probs), len(non_member_probs))
    
    # Truncate to the smaller size
    member_probs = member_probs[:min_len]
    non_member_probs = non_member_probs[:min_len]
    
    print(f"  Balanced Attack Data: {min_len} Members vs {min_len} Non-Members")
    # ----------------------------------------------

    member_labels = np.ones(len(member_probs))      # Label 1
    non_member_labels = np.zeros(len(non_member_probs)) # Label 0
    
    # 3. Create attack dataset
    X_attack = torch.cat([member_probs, non_member_probs]).numpy()
    y_attack = np.concatenate([member_labels, non_member_labels])
    
    # 4. Train an "attack model" to distinguish them
    X_train_atk, X_test_atk, y_train_atk, y_test_atk = train_test_split(
        X_attack, y_attack, test_size=0.3, random_state=42, stratify=y_attack
    )
    
    attack_model = LogisticRegression()
    attack_model.fit(X_train_atk, y_train_atk)
    
    # 5. Report attack accuracy
    mia_accuracy = attack_model.score(X_test_atk, y_test_atk)
    
    print(f"  MIA Attack Accuracy: {mia_accuracy:.4f} (Ideal is 0.5000)")
    return {"mia_accuracy": mia_accuracy}

def evaluate_forget_set_influence(model, forget_loader, device):
    """
    Measures the model's accuracy and loss on the forget set.
    Low accuracy / High loss indicates successful forgetting.
    """
    print("Evaluating influence on forget set...")
    _, _, y_pred, y_true, forget_loss = get_predictions(model, forget_loader, device)
    
    if len(y_true) == 0:
        print("  Forget set is empty, skipping influence evaluation.")
        return {"forget_acc": np.nan, "forget_loss": np.nan}
    
    accuracy = accuracy_score(y_true, y_pred)
    
    print(f"  Forget Set Accuracy: {accuracy:.4f} (Lower is better)")
    print(f"  Forget Set Loss:     {forget_loss:.4f} (Higher is better)")
    
    return {"forget_acc": accuracy, "forget_loss": forget_loss}