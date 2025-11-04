import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from PIL import Image

transform = transforms.Compose([
    transforms.ToTensor(),                   
    transforms.Normalize((0.5,), (0.5,))    
])


""" 

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

image, label = test_dataset[0]

from torchvision import transforms

sample_img, sample_label = test_dataset[0]   
to_pil = transforms.ToPILImage()
img = to_pil(sample_img)
img.save("mnist_test.png")


 """
 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.jit.load("mnist_cnn_traced.pt", map_location=device)
model.eval()

img = Image.open("mnist_test.png").convert("L")

img_tensor = transform(img).unsqueeze(0).to(device)  # move to GPU

# Inference
with torch.no_grad():
    output = model(img_tensor)
    predicted = torch.argmax(output, dim=1).item()

print(f"✅ Predicted Digit: {predicted}")