import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import os
from model import MultiModalResNet18_AttnSPP

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        logits = self.model(*input_tensor)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        score = logits[:, class_idx]
        self.model.zero_grad()
        score.backward(retain_graph=True)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor[0].shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

def apply_colormap_on_image(org_img, cam, alpha=0.4):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    org_img = np.float32(org_img) / 255
    cam_img = heatmap * alpha + org_img
    cam_img = cam_img / np.max(cam_img)
    return np.uint8(255 * cam_img)

def visualize_gradcam(model_path='results/best_model.pth', data_root='dataset/test', save_dir='results/gradcam_vis'):
    os.makedirs(save_dir, exist_ok=True)
    model = MultiModalResNet18_AttnSPP(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    target_layer = model.cbam
    gradcam = GradCAM(model, target_layer)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    for label_name in ["H", "L"]:
        folder = os.path.join(data_root, label_name)
        if not os.path.exists(folder): continue
        for fname in os.listdir(folder):
            if "_c" in fname and fname.endswith((".jpg", ".jpeg", ".png")):
                base = fname.replace("_c", "")
                img_c_path = os.path.join(folder, f"{base}_c.jpg")
                img_d_path = os.path.join(folder, f"{base}_d.jpg")
                if not (os.path.exists(img_c_path) and os.path.exists(img_d_path)):
                    continue

                img_c = Image.open(img_c_path).convert("RGB")
                img_d = Image.open(img_d_path).convert("RGB")
                tensor_c = transform(img_c).unsqueeze(0).to(device)
                tensor_d = transform(img_d).unsqueeze(0).to(device)

                cam = gradcam.generate((tensor_c, tensor_d))
                img_np = np.array(img_c.resize((224, 224)))[:, :, ::-1]
                vis = apply_colormap_on_image(img_np, cam)
                save_path = os.path.join(save_dir, f"{label_name}_{fname}")
                cv2.imwrite(save_path, vis)
                print(f"[+] Saved {save_path}")

if __name__ == "__main__":
    visualize_gradcam()
