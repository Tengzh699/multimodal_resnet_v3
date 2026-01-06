import torch
from torchvision import transforms
from PIL import Image
from model import MultiModalResNet18_AttnSPP

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def predict(c_img, d_img, weight_path='results/best_model.pth'):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    img_c = transform(Image.open(c_img).convert('RGB')).unsqueeze(0).to(device)
    img_d = transform(Image.open(d_img).convert('RGB')).unsqueeze(0).to(device)
    model = MultiModalResNet18(num_classes=2)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model = model.to(device).eval()
    with torch.no_grad():
        output = model(img_c, img_d)
        pred = torch.argmax(output, dim=1).item()
    return 'H' if pred == 0 else 'L'

if __name__ == '__main__':
    print(predict("dataset/test/test_c.jpg", "dataset/test/test_d.jpg"))
