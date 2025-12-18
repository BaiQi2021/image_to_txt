"""
Flickr8k 数据集加载器
"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
from transformers import ViTImageProcessor, GPT2Tokenizer
import torchvision.transforms as T


class Flickr8kDataset(Dataset):
    """Flickr8k 数据集类"""
    
    def __init__(self, image_dir, captions_file, split_ratio=0.8, 
                 processor=None, tokenizer=None, max_length=32, split='train'):
        """
        Args:
            image_dir: 图像目录路径
            captions_file: 标注文件路径 (captions.txt)
            split_ratio: 训练集比例 (默认 0.8)
            processor: ViT 图像预处理器
            tokenizer: GPT-2 分词器
            max_length: 文本最大长度
            split: 数据集类型 'train', 'val'
        """
        self.image_dir = image_dir
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        
        # 定义数据增强
        if self.split == 'train':
            self.transform = T.Compose([
                T.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(1.0, 1.0)), # 保持方形，随机裁剪
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            ])
        else:
            self.transform = None
        
        # 加载数据
        self.data = self._load_data(captions_file, split_ratio)
        
    def _load_data(self, captions_file, split_ratio):
        """加载标注数据 (新的 CSV 格式: image,caption)"""
        df = pd.read_csv(captions_file)
        
        # 获取所有唯一的图像名
        unique_images = df['image'].unique()
        
        # 划分训练集和验证集
        num_train = int(len(unique_images) * split_ratio)
        if self.split == 'train':
            images = unique_images[:num_train]
        else:
            images = unique_images[num_train:]
            
        # 过滤数据
        df_split = df[df['image'].isin(images)]
        
        data = []
        for _, row in df_split.iterrows():
            data.append({
                'image': row['image'],
                'caption': row['caption']
            })
        
        print(f"[{self.split}] 加载了 {len(data)} 个图像-文本对 (来自 {len(images)} 张图像)")
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        image_path = os.path.join(self.image_dir, item['image'])
        caption = item['caption']
        
        # 1. 处理图像
        try:
            image = Image.open(image_path).convert("RGB")
            
            # 应用数据增强 (仅训练集)
            if self.transform:
                image = self.transform(image)
            
            # 如果已经手动裁剪/缩放了，我们依然可以让 processor 处理 normalization
            # processor 通常会检查尺寸，如果是 224x224 就会跳过 resize/crop 或者做无损操作
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        except Exception as e:
            print(f"错误：无法加载图像 {image_path}: {e}")
            # 返回一个空白图像
            image = Image.new('RGB', (224, 224), color='white')
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        
        # 2. 处理文本 (添加 EOS token)
        # GPT-2 使用 EOS token 作为结束标记
        caption_with_eos = caption + self.tokenizer.eos_token
        
        encodings = self.tokenizer(
            caption_with_eos,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        input_ids = encodings.input_ids.squeeze(0)
        attention_mask = encodings.attention_mask.squeeze(0)
        
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }


def create_dataloaders(config):
    """创建训练、验证数据加载器"""
    from torch.utils.data import DataLoader
    
    # 初始化预处理器
    processor = ViTImageProcessor.from_pretrained(config.VIT_MODEL_NAME)
    tokenizer = GPT2Tokenizer.from_pretrained(config.GPT2_MODEL_NAME)
    
    # GPT-2 默认没有 pad_token，我们设置为 eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 创建数据集
    train_dataset = Flickr8kDataset(
        image_dir=config.IMAGE_DIR,
        captions_file=config.CAPTIONS_FILE,
        split_ratio=config.TRAIN_SPLIT,
        processor=processor,
        tokenizer=tokenizer,
        max_length=config.MAX_LENGTH,
        split='train'
    )
    
    val_dataset = Flickr8kDataset(
        image_dir=config.IMAGE_DIR,
        captions_file=config.CAPTIONS_FILE,
        split_ratio=config.TRAIN_SPLIT,
        processor=processor,
        tokenizer=tokenizer,
        max_length=config.MAX_LENGTH,
        split='val'
    )
    
    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader, None, tokenizer

