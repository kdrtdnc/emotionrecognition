import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

# 1️⃣ Model Tanımı: Geliştirilmiş CNN
class ImprovedEmotionCNN(nn.Module):
    def __init__(self):
        super(ImprovedEmotionCNN, self).__init__()
        
        # Konvolüsyon katmanları ve BatchNormalization
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # Daha fazla filtre
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # Daha fazla filtre
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # Yeni konvolüsyon katmanı
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.6)  # Dropout oranı %60
        
        # 128 * 5 * 10 (yeni boyutlar) giriş ile uyumlu olacak şekilde fc1
        self.fc1 = nn.Linear(1280, 128)
 # Fully connected katman
        self.fc2 = nn.Linear(128, 8)  # Çıkış katmanı (8 sınıf)

    def forward(self, x):
        print(f"Input shape: {x.shape}")  # İlk boyutu kontrol et
        
        # Konvolüsyon ve BatchNormalization katmanları
        x = self.pool(self.bn1(torch.relu(self.conv1(x))))  # Conv1 + BN + ReLU
        print(f"After conv1 and pool: {x.shape}")  # İlk konvolüsyon ve havuzlamadan sonra boyut
        
        x = self.pool(self.bn2(torch.relu(self.conv2(x))))  # Conv2 + BN + ReLU
        print(f"After conv2 and pool: {x.shape}")  # İkinci konvolüsyon ve havuzlamadan sonra boyut
        
        x = self.pool(self.bn3(torch.relu(self.conv3(x))))  # Conv3 + BN + ReLU
        print(f"After conv3 and pool: {x.shape}")  # Üçüncü konvolüsyon ve havuzlamadan sonra boyut
        
        x = x.view(x.size(0), -1)  # Flatten
        print(f"After flatten: {x.shape}")  # Flatten işleminden sonra boyut
        
        x = self.dropout(torch.relu(self.fc1(x)))  # fc1 + Dropout
        print(f"After fc1: {x.shape}")  # fc1 işleminden sonra boyut
        
        x = self.fc2(x)  # Çıkış katmanı
        print(f"After fc2: {x.shape}")  # fc2 işleminden sonra boyut
        
        return x


# 2️⃣ Veri Yükleme
print("[📁] Veri yükleniyor...")
data = np.load('features/mfcc_data.npz')
X = data['features']
y = data['emotion_labels']

# CNN için uygun veri boyutları (N, 1, 20, 40)
X = torch.tensor(X, dtype=torch.float32).unsqueeze(1).unsqueeze(2)  # (N, 1, 1, 40)
X = X.repeat(1, 1, 20, 1)  # (N, 1, 20, 40)

y = torch.tensor(y, dtype=torch.long)

dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# 3️⃣ Eğitim Ayarları
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ImprovedEmotionCNN().to(device)  # Modeli doğru sınıfla başlat
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)  # Öğrenme oranı daha düşük

# 4️⃣ Eğitim Döngüsü
print("[🚀] Geliştirilmiş model eğitiliyor...")
for epoch in range(1, 101):  # 100 epoch
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"[📚] Epoch {epoch}/100 - Loss: {running_loss:.4f}")

# 5️⃣ Test
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"[🎯] Geliştirilmiş Model Test Doğruluğu: {accuracy:.2f}%")
