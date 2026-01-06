Multimodal ResNet Classification (v3)
本项目是一个基于 ResNet 的多模态图像分类系统。它集成了数据预处理、模型训练、结果预测以及模型可解释性分析（Grad-CAM）。

🛠️ 目录结构说明
Plaintext

multimodal_resnet_v3/
├── models/           # 模型定义 (ResNet 骨干网络及多模态融合层)
├── dataset/          # 数据集存放目录 (需自行准备)
├── weights/          # 训练好的模型权重 (.pth)
├── results/          # 训练曲线与可视化结果
├── train.py          # 主训练脚本
├── predict.py        # 单张/批量图像预测脚本
├── gradcam_visualize.py # 模型可解释性分析 (热力图生成)
└── requirements.txt  # 项目依赖项
🚀 快速开始
1. 环境准备
确保你已安装 Python 3.8+，然后安装依赖：

Bash

pip install -r requirements.txt
2. 数据准备
请将你的数据集按照以下格式放入 dataset/ 文件夹：

Plaintext

dataset/
  ├── train/
  │     ├── class_a/
  │     └── class_b/
  └── val/
3. 模型训练
运行训练脚本，模型权重将自动保存至 weights/：

Bash

python train.py
4. 模型可视化 (Grad-CAM)
如果你想查看模型在关注图片的哪个区域进行分类决策，运行：

Bash

python gradcam_visualize.py --image_path ./test.jpg
💡 技术亮点
多模态融合：支持图像特征与额外元数据的深度集成。

可解释性：集成 Grad-CAM 技术，通过热力图直观展示 ResNet 的特征提取关注点。

模块化设计：数据加载（dataset.py）与模型定义（models/）解耦，方便快速更换其他 Backbone。
