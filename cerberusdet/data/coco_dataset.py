# Date:   Fri Mar 27 09:49:34 PM 2026
# Mail:   lunar_ubuntu@qq.com
# Author: https://github.com/xiaoqixian

import os
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision import transforms

def collate_fn(batch):
    """
    COCO 数据集必须的自定义 collate_fn。
    因为每张图片的 annotations 数量不同（目标个数不同），不能直接 stack 成一个 Tensor。
    这里使用 tuple(zip(*batch)) 将 images 和 targets 分别打包。
    """
    return tuple(zip(*batch))

def create_coco_dataloaders(
    img_path,
    train_ann_file,
    val_ann_file,
    imgsz,
    batch_size,
    augment=False,
    workers=8,
):
    # 1. 定义路径 (假设标准的 COCO 目录结构，你可以根据实际情况修改)
    train_img_dir = os.path.join(img_path, 'train2017')
    val_img_dir = os.path.join(img_path, 'val2017')

    # 2. 定义数据预处理 (Transforms)
    # 基础操作：统一尺寸并转换为 Tensor
    base_transforms = [
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
    ]

    if augment:
        # 如果启用增强，加入颜色扰动（安全增强，不改变物体坐标）
        train_transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            *base_transforms
        ])
    else:
        train_transform = transforms.Compose(base_transforms)

    # 验证集永远不需要数据增强
    val_transform = transforms.Compose(base_transforms)

    # 3. 创建 Dataset (使用 torchvision 内置的 CocoDetection)
    train_dataset = CocoDetection(
        root=train_img_dir,
        annFile=train_ann_file,
        transform=train_transform
    )

    val_dataset = CocoDetection(
        root=val_img_dir,
        annFile=val_ann_file,
        transform=val_transform
    )

    # 4. 创建 DataLoader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # 训练集打乱顺序
        num_workers=workers,
        collate_fn=collate_fn, # 使用自定义的打包函数
        pin_memory=True        # 开启锁页内存，加速 GPU 数据传输
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,         # 验证集不需要打乱
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    return train_dataloader, val_dataloader, train_dataset, val_dataset

# --- 使用示例 ---
# if __name__ == '__main__':
#     dataset_path = './my_coco_dataset'
#     train_ds, train_dl, val_ds, val_dl = create_dataloader(
#         path=dataset_path,
#         imgsz=640,
#         batch_size=16,
#         augment=True,
#         workers=4
#     )
#     
#     # 测试读取一个 batch
#     images, targets = next(iter(train_dl))
#     print(f"Batched Images: {len(images)}")
#     print(f"Batched Targets: {len(targets)}")
