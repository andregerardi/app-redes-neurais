import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np

# --- Configurações ---
st.set_page_config(page_title="Reconhecimento de Números Manuscritos", layout="centered")
st.title("✍️ Reconhecimento de Números Manuscritos (0-9) - CNN")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Transformações de imagem ---
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- Modelo CNN ---
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout2d(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

# --- Funções ---
@st.cache_resource
def load_model():
    model = CNNModel().to(device)
    try:
        model.load_state_dict(torch.load("mnist_cnn_model.pth", map_location=device))
        st.success("Modelo CNN carregado com sucesso!")
    except:
        st.warning("Modelo pré-treinado não encontrado. Será necessário treinar.")
    model.eval()
    return model

def predict_number(model, image: Image.Image):
    img = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img)
        probs = F.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
    return pred, probs.cpu().numpy()

# --- Treinamento CNN ---
def train_model(model, epochs=5, lr=0.001):
    train_loader = DataLoader(
        datasets.MNIST('.', train=True, download=True, transform=transform),
        batch_size=64, shuffle=True
    )
    test_loader = DataLoader(
        datasets.MNIST('.', train=False, download=True, transform=transform),
        batch_size=1000
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        st.info(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f}")

    # Avaliação
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    st.success(f"Acurácia no teste: {100*correct/total:.2f}%")

    torch.save(model.state_dict(), "mnist_cnn_model.pth")
    st.success("Treinamento concluído e modelo CNN salvo!")

# --- Interface Streamlit ---
model = load_model()

st.subheader("📷 Tire uma foto de um número manuscrito")
camera_image = st.camera_input("Abra a câmera e tire uma foto")

if st.button("Treinar modelo CNN do zero"):
    train_model(model)

if camera_image is not None:
    image = Image.open(camera_image)
    st.image(image, caption="Imagem capturada", use_column_width=True)

    pred, probs = predict_number(model, image)
    st.success(f"Número previsto: {pred}")
    st.bar_chart(probs.flatten())
    st.write("Probabilidades para cada classe (0-9):")
