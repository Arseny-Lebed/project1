import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. Генерация данных (Симуляция Drone Imagery)
# ==========================================

class SyntheticDroneDataset(Dataset):
    """
    Генерирует "мультиспектральные" изображения. Настоящие данные лежат на домашнем ПК.
    Каналы: R, G, B, NIR (Near-Infrared).
    Классы: 0 - Healthy, 1 - Diseased, 2 - Drought Stress
    """
    def __init__(self, num_samples=1000, img_size=64, transform=None):
        self.num_samples = num_samples
        self.img_size = img_size
        self.transform = transform
        self.data = []
        self.labels = []
        
        print("Generating synthetic multispectral data...")
        for i in range(num_samples):
            label = i % 3
            
            # Создаем пустой массив (4 канала)
            img = np.zeros((4, img_size, img_size), dtype=np.float32)
            
            if label == 0: # Healthy
                # Высокий NIR, яркий Green
                img[0] = np.random.normal(0.4, 0.05, (img_size, img_size)) # R low
                img[1] = np.random.normal(0.8, 0.05, (img_size, img_size)) # G high
                img[2] = np.random.normal(0.3, 0.05, (img_size, img_size)) # B low
                img[3] = np.random.normal(0.9, 0.05, (img_size, img_size)) # NIR high
                
            elif label == 1: # Diseased (Yellowing/Brown spots)
                # Низкий NIR, пятна
                img[0] = np.random.normal(0.7, 0.1, (img_size, img_size)) # R high (yellowing)
                img[1] = np.random.normal(0.6, 0.1, (img_size, img_size)) # G med
                img[2] = np.random.normal(0.2, 0.05, (img_size, img_size))
                img[3] = np.random.normal(0.5, 0.1, (img_size, img_size)) # NIR dropped
                
            else: # Drought Stress
                # Все тусклое, NIR средний
                img[0] = np.random.normal(0.5, 0.05, (img_size, img_size)) 
                img[1] = np.random.normal(0.4, 0.05, (img_size, img_size)) 
                img[2] = np.random.normal(0.4, 0.05, (img_size, img_size))
                img[3] = np.random.normal(0.4, 0.05, (img_size, img_size)) # NIR low
            
            # Добавляем шум и клиппинг
            img = np.clip(img + np.random.normal(0, 0.02, img.shape), 0, 1)
            self.data.append(img)
            self.labels.append(label)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        
        if self.transform:
            # Преобразование в PIL Image для трансформаций torchvision работает только с 1-3 каналами
            # Поэтому здесь простая конвертация в тензор
            sample = torch.tensor(sample, dtype=torch.float32)
            
        return sample, torch.tensor(label, dtype=torch.long)

# ==========================================
# 2. Архитектура модели (ResNet modified)
# ==========================================

def get_modified_resnet(num_classes=3, num_channels=4, pretrained=True):
    # Загружаем ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    
    # Модификация первого слоя для приема N каналов вместо 3
    # Original: Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
    original_conv = model.conv1
    
    # Создаем новый слой Conv2d
    new_conv = nn.Conv2d(
        num_channels, 
        64, 
        kernel_size=original_conv.kernel_size, 
        stride=original_conv.stride, 
        padding=original_conv.padding, 
        bias=original_conv.bias
    )
    
    # Копируем веса для первых 3 каналов (RGB)
    # Для нового (4-го) канала можно использовать среднее существующих весов
    with torch.no_grad():
        new_conv.weight[:, :3] = original_conv.weight
        if num_channels > 3:
            new_conv.weight[:, 3] = original_conv.weight.mean(dim=1) # Инициализация NIR канала
            
    model.conv1 = new_conv
    
    # Модификация последнего слоя под количество классов
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

# ==========================================
# 3. Обучение и Валидация
# ==========================================

def train_model(model, dataloaders, criterion, optimizer, device, num_epochs=10):
    model = model.to(device)
    best_acc = 0.0
    
    history = {'train_loss': [], 'val_acc': []}

    for epoch in range(num_epochs):
        # --- Train Phase ---
        model.train()
        running_loss = 0.0
        
        for inputs, labels in dataloaders['train']:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        epoch_loss = running_loss / len(dataloaders['train'].dataset)
        history['train_loss'].append(epoch_loss)
        
        # --- Validation Phase ---
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in dataloaders['val']:
                inputs = inputs.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                
        acc = accuracy_score(all_labels, all_preds)
        history['val_acc'].append(acc)
        
        if acc > best_acc:
            best_acc = acc
            
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Val Acc: {acc:.4f}")
        
    return model, history, all_labels, all_preds

# ==========================================
# 4. Визуализация результатов
# ==========================================

def plot_results(history, labels, preds, class_names):
    # График потерь и точности
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    ax[0].plot(history['train_loss'], label='Train Loss')
    ax[0].set_title("Training Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].legend()
    
    ax[1].plot(history['val_acc'], label='Val Accuracy', color='orange')
    ax[1].set_title("Validation Accuracy")
    ax[1].set_xlabel("Epoch")
    ax[1].legend()
    
    plt.show()
    
    # Confusion Matrix
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

# ==========================================
# 5. Основной запуск
# ==========================================

if __name__ == "__main__":
    # Настройки
    DATA_ROOT = './data_drone'
    BATCH_SIZE = 32
    EPOCHS = 10
    NUM_CHANNELS = 4 # RGB + NIR
    CLASS_NAMES = ['Healthy', 'Diseased', 'Drought Stress']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Данные
    # В моём проекте на локальном датасете здесь используется ImageFolder
    # для загрузки .tiff файлов с дронов.
    full_dataset = SyntheticDroneDataset(num_samples=900, img_size=64)
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True),
        'val': DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    }
    
    # 2. Модель
    model = get_modified_resnet(num_classes=len(CLASS_NAMES), num_channels=NUM_CHANNELS)
    
    # 3. Обучение
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("\nStarting training...")
    model, history, true_labels, pred_labels = train_model(
        model, dataloaders, criterion, optimizer, device, num_epochs=EPOCHS
    )
    
    # 4. Отчет метрик
    print("\n" + "="*60)
    print("Classification Report:")
    print(classification_report(true_labels, pred_labels, target_names=CLASS_NAMES))
    print("="*60)
    
    # 5. Визуализация
    plot_results(history, true_labels, pred_labels, CLASS_NAMES)
