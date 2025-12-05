# model.py

import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    """
    A simple MLP architecture for the teacher and student models.
    """
    def __init__(self, input_dim, hidden_dim1=128, hidden_dim2=64, output_dim=1):
        super(SimpleMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        self.layer2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        self.output_layer = nn.Linear(hidden_dim2, output_dim)
        
    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.dropout1(x)
        x = self.relu2(self.layer2(x))
        x = self.dropout2(x)
        x = self.output_layer(x)
        return x

def get_model(input_dim):
    """
    Helper function to instantiate a new model.
    """
    return SimpleMLP(input_dim)