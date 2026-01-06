# import os
# from PIL import Image
# from torch.utils.data import Dataset
#
# class MultimodalCervixDataset(Dataset):
#     """
#     数据集结构:
#     dataset/
#     ├── train/
#     │   ├── H/
#     │   │   ├── xxx_c.jpg
#     │   │   ├── xxx_d.jpg
#     │   └── L/
#     │       ├── yyy_c.jpg
#     │       ├── yyy_d.jpg
#     └── test/
#         ├── H/
#         ├── L/
#     """
#     def __init__(self, root_dir, transform=None):
#         self.root_dir = root_dir
#         self.transform = transform
#         self.samples = []
#
#         for label_name in ["H", "L"]:
#             label_dir = os.path.join(root_dir, label_name)
#             if not os.path.exists(label_dir):
#                 continue
#             label = 1 if label_name == "H" else 0
#
#             for fname in os.listdir(label_dir):
#                 if fname.endswith(("_c.jpg", "_c.jpeg")):
#                     base = fname.replace("_c", "")
#                     img_c_path = os.path.join(label_dir, f"{base}_c.jpg")
#                     img_d_path = os.path.join(label_dir, f"{base}_d.jpg")
#                     if not os.path.exists(img_c_path) or not os.path.exists(img_d_path):
#                         continue
#                     self.samples.append((img_c_path, img_d_path, label))
#
#     def __len__(self):
#         return len(self.samples)
#
#     def __getitem__(self, idx):
#         img_c_path, img_d_path, label = self.samples[idx]
#         img_c = Image.open(img_c_path).convert("RGB")
#         img_d = Image.open(img_d_path).convert("RGB")
#         if self.transform:
#             img_c = self.transform(img_c)
#             img_d = self.transform(img_d)
#         return img_c, img_d, label
import os
from PIL import Image
from torch.utils.data import Dataset

class MultimodalCervixDataset(Dataset):
    """
    数据集结构:
    dataset/
    ├── train/
    │   ├── H/
    │   │   ├── xxx_c.jpg / xxx_c.jpeg
    │   │   ├── xxx_d.jpg / xxx_d.jpeg
    │   └── L/
    │       ├── yyy_c.jpg / yyy_c.jpeg
    │       ├── yyy_d.jpg / yyy_d.jpeg
    └── test/
        ├── H/
        ├── L/
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.support_exts = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')

        for label_name in ["H", "L"]:
            label_dir = os.path.join(root_dir, label_name)
            if not os.path.exists(label_dir):
                continue
            label = 1 if label_name == "H" else 0

            for fname in os.listdir(label_dir):
                if not fname.lower().endswith(self.support_exts):
                    continue
                if "_c" not in fname.lower():
                    continue

                base = fname.lower().replace("_c", "")
                img_c_path = os.path.join(label_dir, fname)
                # 自动尝试匹配_d版本
                found_d = None
                for ext in self.support_exts:
                    cand = os.path.join(label_dir, base.replace(ext, f"_d{ext}"))
                    if os.path.exists(cand):
                        found_d = cand
                        break
                if not found_d:
                    continue

                self.samples.append((img_c_path, found_d, label))

        if len(self.samples) == 0:
            print(f"[Warning] No valid samples found in: {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_c_path, img_d_path, label = self.samples[idx]
        img_c = Image.open(img_c_path).convert("RGB")
        img_d = Image.open(img_d_path).convert("RGB")
        if self.transform:
            img_c = self.transform(img_c)
            img_d = self.transform(img_d)
        return img_c, img_d, label

