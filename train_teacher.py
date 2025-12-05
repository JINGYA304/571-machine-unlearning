# train_teacher.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import time

from model import get_model

def train_model(model: nn.Module, 
                data_loader: DataLoader, 
                epochs: int, 
                lr: float, 
                device: torch.device):
    """
    A standard training loop for a binary classification model.
    """
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # For accuracy calculation
            preds = torch.sigmoid(outputs) > 0.5
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        avg_loss = total_loss / len(data_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
            
    end_time = time.time()
    print(f"Training complete. Total time: {end_time - start_time:.2f}s")
    return model

if __name__ == '__main__':
    # This is a conceptual example. 
    # In the main.py, we'll integrate this.
    print("This script is intended to be used as a module.")
    print("Run main.py to train the teacher model.")