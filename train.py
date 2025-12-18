"""
训练脚本 - ViT-GPT2 图像描述生成模型
"""
import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import random
import numpy as np

from config import Config
from model import ViTGPT2Captioner
from dataset import create_dataloaders


def set_seed(seed):
    """设置随机种子以保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """线性预热 + 线性衰减的学习率调度器"""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step) / 
                   float(max(1, num_training_steps - num_warmup_steps)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(model, train_loader, optimizer, scheduler, device, epoch, writer, global_step):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(progress_bar):
        # 将数据移到设备上
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        # 前向传播
        loss = model(pixel_values, input_ids, attention_mask)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        # 记录
        total_loss += loss.item()
        global_step += 1
        
        # 更新进度条
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{total_loss / (batch_idx + 1):.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })
        
        # TensorBoard 记录
        if global_step % 10 == 0:
            writer.add_scalar('Train/loss', loss.item(), global_step)
            writer.add_scalar('Train/learning_rate', scheduler.get_last_lr()[0], global_step)
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss, global_step


def validate(model, val_loader, device, tokenizer, epoch, writer):
    """验证模型"""
    model.eval()
    total_loss = 0
    
    print(f"\n验证 Epoch {epoch}...")
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating"):
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            loss = model(pixel_values, input_ids, attention_mask)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(val_loader)
    
    # TensorBoard 记录
    writer.add_scalar('Val/loss', avg_loss, epoch)
    
    # 生成一些样例
    print("\n生成样例:")
    num_samples = min(3, len(val_loader.dataset))
    for i in range(num_samples):
        sample = val_loader.dataset[i]
        pixel_values = sample['pixel_values'].unsqueeze(0).to(device)
        input_ids = sample['input_ids']
        
        # 生成描述
        generated_texts = model.generate(pixel_values, tokenizer, max_length=20, num_beams=1)
        
        # 原始标注
        # 去掉 padding 和特殊 token
        original_text = tokenizer.decode(input_ids, skip_special_tokens=True)
        
        print(f"  样例 {i+1}:")
        print(f"    原始: {original_text}")
        print(f"    生成: {generated_texts[0]}")
        print()
    
    return avg_loss


def save_checkpoint(model, optimizer, scheduler, epoch, loss, save_path):
    """保存模型检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }, save_path)
    print(f"模型已保存到: {save_path}")


def main():
    # 1. 初始化配置
    config = Config()
    config.create_dirs()
    
    # 设置随机种子
    set_seed(config.SEED)
    
    # 检查 MPS (Apple Silicon)
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("检测到 Apple Silicon，使用 MPS 加速")

    # 设置设备
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 2. 创建数据加载器
    print("\n加载数据集...")
    train_loader, val_loader, _, tokenizer = create_dataloaders(config)
    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"验证集: {len(val_loader.dataset)} 样本")
    
    # 3. 创建模型
    print("\n创建模型...")
    model = ViTGPT2Captioner(
        vit_model_name=config.VIT_MODEL_NAME,
        gpt_model_name=config.GPT2_MODEL_NAME,
        freeze_vit=config.FREEZE_VIT
    )
    model = model.to(device)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 4. 创建优化器
    # 检查是否需要先冻结 GPT-2 进行预热
    if config.FREEZE_GPT_EPOCHS > 0:
        print(f"预热阶段: 前 {config.FREEZE_GPT_EPOCHS} 个 epoch 冻结 GPT-2，只训练 Projector")
        for param in model.gpt.parameters():
            param.requires_grad = False
            
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.PROJECTOR_LEARNING_RATE,
            weight_decay=0.01
        )
    else:
        # 分组设置学习率
        optimizer = torch.optim.AdamW([
            {'params': model.gpt.parameters(), 'lr': config.LEARNING_RATE},
            {'params': model.project.parameters(), 'lr': config.PROJECTOR_LEARNING_RATE}
        ], weight_decay=0.01)
    
    # 5. 创建学习率调度器
    num_training_steps = len(train_loader) * config.NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.WARMUP_STEPS,
        num_training_steps=num_training_steps
    )
    
    # 6. TensorBoard
    writer = SummaryWriter(log_dir=config.LOG_DIR)
    
    # 7. 训练循环
    print("\n开始训练...")
    print("=" * 80)
    
    best_val_loss = float('inf')
    global_step = 0
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        # 检查是否需要解冻 GPT-2
        if config.FREEZE_GPT_EPOCHS > 0 and epoch == config.FREEZE_GPT_EPOCHS + 1:
            print(f"\n{'='*80}")
            print(f"预热结束: 解冻 GPT-2，开始联合微调...")
            print(f"{'='*80}\n")
            
            for param in model.gpt.parameters():
                param.requires_grad = True
                
            # 重新创建优化器，包含所有参数
            optimizer = torch.optim.AdamW([
                {'params': model.gpt.parameters(), 'lr': config.LEARNING_RATE},
                {'params': model.project.parameters(), 'lr': config.PROJECTOR_LEARNING_RATE}
            ], weight_decay=0.01)
            
            # 重新创建调度器
            remaining_steps = len(train_loader) * (config.NUM_EPOCHS - epoch + 1)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=config.WARMUP_STEPS, # 重新 warm up 一下
                num_training_steps=remaining_steps
            )

        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        print("-" * 80)
        
        # 训练
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, device, epoch, writer, global_step
        )
        print(f"训练损失: {train_loss:.4f}")
        
        # 验证
        val_loss = validate(model, val_loader, device, tokenizer, epoch, writer)
        print(f"验证损失: {val_loss:.4f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, save_path)
            print(f"✓ 新的最佳模型! 验证损失: {val_loss:.4f}")
        
        # 定期保存检查点
        if epoch % config.SAVE_EVERY_N_EPOCHS == 0:
            save_path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pt")
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, save_path)
        
        # 解冻 ViT (如果配置了)
        if config.FREEZE_VIT and epoch == config.UNFREEZE_VIT_EPOCH:
            print(f"\n{'='*80}")
            print(f"解冻 ViT，开始端到端微调...")
            print(f"{'='*80}\n")
            model.unfreeze_vit()
            
            # 为 ViT 创建新的优化器组
            optimizer = torch.optim.AdamW([
                {'params': model.gpt.parameters(), 'lr': config.LEARNING_RATE},
                {'params': model.project.parameters(), 'lr': config.PROJECTOR_LEARNING_RATE},
                {'params': model.vit.parameters(), 'lr': config.VIT_LEARNING_RATE}
            ], weight_decay=0.01)
            
            # 重新创建调度器
            remaining_steps = len(train_loader) * (config.NUM_EPOCHS - epoch)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=100,
                num_training_steps=remaining_steps
            )
    
    # 8. 训练完成
    print("\n" + "=" * 80)
    print("训练完成!")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    print(f"模型保存在: {config.CHECKPOINT_DIR}")
    print("=" * 80)
    
    writer.close()


if __name__ == "__main__":
    main()

