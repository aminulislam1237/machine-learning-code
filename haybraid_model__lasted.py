

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import ViTModel, ViTFeatureExtractor
import os
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import gc
import seaborn as sns
import time
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# ✅ Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

from google.colab import drive
drive.mount('/content/drive')

# ✅ Set dataset paths
data_dir = "/content/drive/MyDrive/updated dataset-20250615T121422Z-1-001/new dataset"
train_dir = os.path.join(data_dir, "train")
val_dir = os.path.join(data_dir, "val")
test_dir = os.path.join(data_dir, "test")

# ✅ Load datasets
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
test_dataset = datasets.ImageFolder(test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

# ✅ Load pretrained models
import torchvision.models as models

densenet = models.densenet121(pretrained=True)
densenet.classifier = nn.Identity()  # ✅ Remove final classifier

vit = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
feature_extractor = ViTFeatureExtractor.from_pretrained('google/vit-base-patch16-224-in21k')

# ✅ Hybrid Model Definition (DenseNet + ViT)
class HybridModel(nn.Module):
    def __init__(self, densenet, vit, num_classes):
        super(HybridModel, self).__init__()
        self.densenet = densenet
        self.vit = vit
        self.classifier = nn.Sequential(  # ✅ Combined features classifier
            nn.Linear(1024 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.4),  # ✅ IMPROVEMENT: Adjusted dropout rate
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        with torch.no_grad():
            densenet_features = self.densenet(x)
            vit_features = self.vit(pixel_values=x).pooler_output
        combined = torch.cat((densenet_features, vit_features), dim=1)
        return self.classifier(combined)

# ✅ Initialize model
num_classes = 6
model = HybridModel(densenet, vit, num_classes).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ✅ Use label smoothing
import torch.nn.functional as F

def custom_loss(outputs, labels):
    return F.cross_entropy(outputs, labels, label_smoothing=0.1)  # ✅ IMPROVEMENT: Label smoothing

train_loss_history, train_acc_history = [], []
val_loss_history, val_acc_history = [], []
epoch_times, gpu_memory_usage = [], []

all_preds, all_labels = [], []
best_val_acc = 0.0
best_model_wts = None
num_epochs = 25

# ✅ Training Loop with Improvements
for epoch in range(num_epochs):
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(device)

    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = custom_loss(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        del inputs, labels, outputs, preds
        torch.cuda.empty_cache()
        gc.collect()

    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    train_loss_history.append(epoch_loss)
    train_acc_history.append(epoch_acc)

    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = custom_loss(outputs, labels)

            val_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

            del inputs, labels, outputs, preds
            torch.cuda.empty_cache()
            gc.collect()

    val_loss /= val_total
    val_acc = 100 * val_correct / val_total
    val_loss_history.append(val_loss)
    val_acc_history.append(val_acc)

    epoch_time = time.time() - start_time
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024**2)
    epoch_times.append(epoch_time)
    gpu_memory_usage.append(peak_memory)

    print(f"Epoch {epoch+1}/{num_epochs}")
    print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    print(f"Time: {epoch_time:.2f}s | Peak GPU Mem: {peak_memory:.2f} MB")
    print("-"*60)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_wts = model.state_dict()

    all_preds.extend(y_pred)
    all_labels.extend(y_true)

# ✅ Load best model
model.load_state_dict(best_model_wts)


# ✅ Learning Curves
plt.figure(figsize=(14, 6))

plt.subplot(1, 3, 1)
plt.plot(train_loss_history, label='Train Loss')
plt.plot(val_loss_history, label='Val Loss')
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(train_acc_history, label='Train Acc')
plt.plot(val_acc_history, label='Val Acc')
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 3)
plt.plot(gpu_memory_usage, label='Peak GPU Memory (MB)', color='green')
plt.title("GPU Memory Usage")
plt.xlabel("Epoch")
plt.ylabel("Memory (MB)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(epoch_times, label='Epoch Duration (s)', color='purple')
plt.title("Time Per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Time (seconds)")
plt.grid(True)
plt.legend()
plt.show()

# ✅ Final Test Evaluation
def evaluate(model, dataloader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_labels, all_preds

true_labels, pred_labels = evaluate(model, test_loader)

# ✅ Test Set Confusion Matrix
plot_confusion_matrix = lambda tl, pl, classes: sns.heatmap(
    confusion_matrix(tl, pl), annot=True, fmt='d', cmap='Blues',
    xticklabels=classes, yticklabels=classes)

plt.figure(figsize=(10,8))
plot_confusion_matrix(true_labels, pred_labels, test_dataset.classes)
plt.title('Test Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# ✅ Final Test Classification Report
print("\nClassification Report:")
print(classification_report(true_labels, pred_labels, target_names=test_dataset.classes))

f1 = f1_score(true_labels, pred_labels, average='weighted')
print(f"\nWeighted F1 Score: {f1:.4f}")

# ✅ Visualize Sample Predictions
def plot_sample_predictions(dataset, model, num_samples=6):
    model.eval()
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    indices = np.random.choice(len(dataset), num_samples)

    for idx, ax in zip(indices, axes.ravel()):
        image, label = dataset[idx]
        image = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image)
            _, pred = torch.max(output, 1)
        ax.imshow(image.cpu().squeeze().permute(1, 2, 0))
        ax.set_title(f"True: {dataset.classes[label]}\nPred: {dataset.classes[pred.item()]}")
        ax.axis('off')

    plt.tight_layout()
    plt.show()

plot_sample_predictions(test_dataset, model)

import torch
from PIL import Image
import torch.nn.functional as F

# Path to your test image (change this to the image file you want to test)
image_path = '/content/ChatGPT Image Jun 15, 2025, 02_02_07 PM.png'  # Update with the path to your test image
image = Image.open(image_path)

# Apply the same transformations used for training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

image = transform(image).unsqueeze(0).to(device)  # Add batch dimension and move to device

# Run the image through the model
model.eval()  # Set the model to evaluation mode
with torch.no_grad():
    output = model(image)

# Calculate the softmax probabilities
probabilities = F.softmax(output, dim=1)

# Get the predicted class and its probability
confidence, predicted_class = torch.max(probabilities, 1)

# Define a confidence threshold (e.g., 0.6 or 60% confidence)
confidence_threshold = 0.6

# Check if the model is confident enough
if confidence.item() > confidence_threshold:
    print(f"Predicted class: {test_dataset.classes[predicted_class.item()]}")
    print(f"Confidence: {confidence.item() * 100:.2f}%")
else:
    print("Prediction is not confident enough. This image might belong to an unknown class.")
    print(f"Confidence: {confidence.item() * 100:.2f}%")

import torch

# Assuming `model` is your trained model

# Ensure the model is on the correct device
model.to(device)

# Create a dummy input tensor on the same device as the model
dummy_input = torch.randn(1, 3, 224, 224).to(device)  # Ensure the input tensor is on the same device

onnx_path = 'model.onnx'
torch.onnx.export(model, dummy_input, onnx_path, verbose=True)

import keras
from keras import layers, models

# Importing Keras layers and models from TensorFlow
from tensorflow.keras import layers, models

# Define a simple model using TensorFlow's Keras
model = models.Sequential([
    layers.InputLayer(input_shape=(224, 224, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Print model summary
model.summary()
