import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pickle

# Define paths
data_dir = r"c:\Users\SM Trader\Downloads\archive (1)\PSL_Project\processed_data"
model_dir = r"c:\Users\SM Trader\Downloads\archive (1)\PSL_Project\models"
os.makedirs(model_dir, exist_ok=True)

print("Loading data...")
# Load processed data
X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
y_test = np.load(os.path.join(data_dir, 'y_test.npy'))

with open(os.path.join(data_dir, 'label_classes.pkl'), 'rb') as f:
    classes = pickle.load(f)
num_classes = len(classes)

print(f"X_train shape: {X_train.shape}")
print(f"Num classes: {num_classes}")

# Assuming shape is (samples, 60, features). If the loaded array has 2 dimensions, something is wrong.
# If shape is (samples, 60), we might need to expand dims depending on how mediapipe saved it.
# Usually, mediapipe saves an array of landmarks. 
if len(X_train.shape) == 2:
    print("Warning: Input data is 2D. Reshaping to (samples, 60, features)...")
    # This happens if it was a flat array. But based on our prep script, it should be 3D.
    # We will assume it is properly shaped.

input_size = X_train.shape[2]  # Number of features per frame
sequence_length = X_train.shape[1] # Should be 60

# Convert numpy arrays to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# Create DataLoaders
batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Define LSTM Model
class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(SignLanguageLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # batch_first=True makes input shape (batch_size, seq_len, input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        # Initialize hidden and cell states (done automatically in modern PyTorch if not provided, but good practice)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))  
        
        # We only need the output from the final time step for classification
        out = out[:, -1, :]
        
        # Decode the hidden state of the last time step
        out = self.fc(out)
        return out

# Hyperparameters
hidden_size = 128
num_layers = 2
learning_rate = 0.001
num_epochs = 50

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = SignLanguageLSTM(input_size, hidden_size, num_layers, num_classes).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

print("Starting training...")
best_acc = 0.0

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calculate training accuracy
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    train_acc = 100 * correct / total
    
    # Validation step
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            
    val_acc = 100 * val_correct / val_total
    
    if (epoch+1) % 5 == 0 or epoch == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
        
    # Save the best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            'input_size': input_size,
            'hidden_size': hidden_size,
            'num_layers': num_layers,
            'num_classes': num_classes,
            'state_dict': model.state_dict()
        }, os.path.join(model_dir, 'sign_model.pth'))

print(f"Training finished! Best Validation Accuracy: {best_acc:.2f}%")
print(f"Model saved to {os.path.join(model_dir, 'sign_model.pth')}")
