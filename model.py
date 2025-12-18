"""
ViT-GPT2 图像描述生成模型
Image-as-Prefix 架构实现
"""
import torch
import torch.nn as nn
from transformers import ViTModel, GPT2LMHeadModel


class ViTGPT2Captioner(nn.Module):
    """ViT-GPT2 图像描述生成器"""
    
    def __init__(self, vit_model_name='google/vit-base-patch16-224', 
                 gpt_model_name='gpt2', freeze_vit=True):
        """
        Args:
            vit_model_name: ViT 预训练模型名称
            gpt_model_name: GPT-2 预训练模型名称
            freeze_vit: 是否冻结 ViT 的参数
        """
        super(ViTGPT2Captioner, self).__init__()
        
        # 1. 加载 ViT Encoder
        print(f"加载 ViT 模型: {vit_model_name}")
        self.vit = ViTModel.from_pretrained(vit_model_name)
        self.vit_hidden_size = self.vit.config.hidden_size
        
        # 冻结 ViT 参数
        if freeze_vit:
            for param in self.vit.parameters():
                param.requires_grad = False
            print("ViT 参数已冻结")
        
        # 2. 加载 GPT-2 Decoder
        print(f"加载 GPT-2 模型: {gpt_model_name}")
        self.gpt = GPT2LMHeadModel.from_pretrained(gpt_model_name)
        self.gpt_hidden_size = self.gpt.config.hidden_size
        
        # 3. 投影层：将 ViT 特征映射到 GPT-2 的语义空间
        self.project = nn.Sequential(
            nn.Linear(self.vit_hidden_size, self.gpt_hidden_size),
            nn.Dropout(0.1)
        )
        print(f"投影层: {self.vit_hidden_size} -> {self.gpt_hidden_size} (with Dropout)")
        
        # 4. 初始化投影层
        # 对于 Sequential，我们需要遍历子模块来初始化 Linear 层
        for module in self.project:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
    def unfreeze_vit(self):
        """解冻 ViT 参数，用于后期微调"""
        for param in self.vit.parameters():
            param.requires_grad = True
        print("ViT 参数已解冻，开始微调")
        
    def forward(self, pixel_values, input_ids, attention_mask=None):
        """
        前向传播
        
        Args:
            pixel_values: 图像张量 (batch_size, 3, 224, 224)
            input_ids: 文本 token IDs (batch_size, seq_len)
            attention_mask: 文本 attention mask (batch_size, seq_len)
        
        Returns:
            loss: 语言模型损失
        """
        batch_size = pixel_values.shape[0]
        device = pixel_values.device
        
        # --- Encoder Forward ---
        # 获取图像特征 (batch_size, num_patches, hidden_size)
        vit_outputs = self.vit(pixel_values=pixel_values)
        image_features = vit_outputs.last_hidden_state  # (batch, 197, 768)
        
        # 投影到 GPT-2 的语义空间
        image_embeds = self.project(image_features)  # (batch, 197, 768)
        
        # --- Decoder Preparation ---
        # 获取文本的 embedding
        text_embeds = self.gpt.transformer.wte(input_ids)  # (batch, text_seq_len, 768)
        
        # 拼接：[Image Embeddings, Text Embeddings]
        # 图像特征作为"视觉前缀"
        inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)
        # (batch, 197 + text_seq_len, 768)
        
        # 构造 attention mask
        # 图像部分全部可见，文本部分使用原始 mask
        image_attention_mask = torch.ones(
            (batch_size, image_embeds.shape[1]), 
            dtype=torch.long, 
            device=device
        )
        
        if attention_mask is not None:
            full_attention_mask = torch.cat([image_attention_mask, attention_mask], dim=1)
        else:
            full_attention_mask = torch.ones(
                (batch_size, inputs_embeds.shape[1]), 
                dtype=torch.long, 
                device=device
            )
        
        # --- 构造 Labels ---
        # 我们只希望模型学习生成文本，不需要预测图像特征
        # 因此图像部分的 label 设为 -100 (PyTorch 的 ignore_index)
        image_labels = torch.full(
            (batch_size, image_embeds.shape[1]),
            fill_value=-100,
            dtype=torch.long,
            device=device
        )
        
        # 拼接 labels
        labels = torch.cat([image_labels, input_ids], dim=1)
        # (batch, 197 + text_seq_len)
        
        # --- Decoder Forward ---
        # 手动计算 Loss 以支持 Label Smoothing
        outputs = self.gpt(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
        )
        
        logits = outputs.logits # (batch, seq_len, vocab_size)
        
        # Shift logits and labels for next token prediction
        # logits 的第 i 个位置预测的是第 i+1 个位置的 token
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        # 使用 Label Smoothing 防止过拟合
        loss_fct = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=-100)
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return loss
    
    @torch.no_grad()
    def generate(self, pixel_values, tokenizer, max_length=20, 
                 num_beams=5, temperature=1.0):
        """
        生成图像描述
        
        Args:
            pixel_values: 图像张量 (batch_size, 3, 224, 224)
            tokenizer: GPT-2 tokenizer
            max_length: 最大生成长度
            num_beams: Beam search 宽度
            temperature: 采样温度
        
        Returns:
            generated_texts: 生成的文本列表
        """
        self.eval()
        batch_size = pixel_values.shape[0]
        device = pixel_values.device
        
        # 1. 获取图像特征作为前缀
        vit_outputs = self.vit(pixel_values=pixel_values)
        image_features = vit_outputs.last_hidden_state
        image_embeds = self.project(image_features)  # (batch, 197, 768)
        
        # 2. 使用贪心搜索或 Beam Search 生成
        # 由于 HuggingFace 的 generate 不直接支持 inputs_embeds，
        # 我们需要手动实现或使用一些技巧
        
        generated_texts = []
        
        for i in range(batch_size):
            # 对每个样本独立生成
            single_image_embeds = image_embeds[i:i+1]  # (1, 197, 768)
            
            # 简单的贪心搜索实现
            generated_ids = []
            current_embeds = single_image_embeds
            
            for _ in range(max_length):
                # 前向传播
                outputs = self.gpt(inputs_embeds=current_embeds)
                logits = outputs.logits  # (1, seq_len, vocab_size)
                
                # 获取最后一个位置的 logits
                next_token_logits = logits[:, -1, :] / temperature
                
                # Greedy decoding
                next_token_id = torch.argmax(next_token_logits, dim=-1)
                
                # 检查是否是结束 token
                if next_token_id.item() == tokenizer.eos_token_id:
                    break
                
                generated_ids.append(next_token_id.item())
                
                # 获取 next token 的 embedding
                next_token_embed = self.gpt.transformer.wte(next_token_id).unsqueeze(0)
                
                # 拼接到当前序列
                current_embeds = torch.cat([current_embeds, next_token_embed], dim=1)
            
            # 解码生成的 token IDs
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            generated_texts.append(generated_text)
        
        return generated_texts
    
    @torch.no_grad()
    def generate_beam_search(self, pixel_values, tokenizer, max_length=20, num_beams=5):
        """
        使用 Beam Search 生成（更高质量但更慢）
        
        这是一个简化版本的 Beam Search 实现
        """
        self.eval()
        batch_size = pixel_values.shape[0]
        device = pixel_values.device
        
        # 获取图像特征
        vit_outputs = self.vit(pixel_values=pixel_values)
        image_features = vit_outputs.last_hidden_state
        image_embeds = self.project(image_features)
        
        generated_texts = []
        
        for i in range(batch_size):
            single_image_embeds = image_embeds[i:i+1]
            
            # Beam Search 数据结构
            # 每个 beam: (score, token_ids, embeds)
            beams = [(0.0, [], single_image_embeds)]
            
            for step in range(max_length):
                candidates = []
                
                for score, token_ids, embeds in beams:
                    # 如果已经结束，直接加入候选
                    if len(token_ids) > 0 and token_ids[-1] == tokenizer.eos_token_id:
                        candidates.append((score, token_ids, embeds))
                        continue
                    
                    # 前向传播
                    outputs = self.gpt(inputs_embeds=embeds)
                    logits = outputs.logits[:, -1, :]
                    log_probs = torch.log_softmax(logits, dim=-1)
                    
                    # 获取 top-k 个最可能的 token
                    topk_log_probs, topk_ids = torch.topk(log_probs, num_beams, dim=-1)
                    
                    for j in range(num_beams):
                        next_token_id = topk_ids[0, j].item()
                        next_log_prob = topk_log_probs[0, j].item()
                        
                        new_score = score + next_log_prob
                        new_token_ids = token_ids + [next_token_id]
                        
                        # 更新 embeds
                        next_token_embed = self.gpt.transformer.wte(
                            torch.tensor([next_token_id], device=device)
                        ).unsqueeze(0)
                        new_embeds = torch.cat([embeds, next_token_embed], dim=1)
                        
                        candidates.append((new_score, new_token_ids, new_embeds))
                
                # 选择 top num_beams 个候选
                beams = sorted(candidates, key=lambda x: x[0], reverse=True)[:num_beams]
                
                # 如果所有 beam 都结束了，提前停止
                if all(len(token_ids) > 0 and token_ids[-1] == tokenizer.eos_token_id 
                       for _, token_ids, _ in beams):
                    break
            
            # 选择得分最高的 beam
            best_token_ids = beams[0][1]
            generated_text = tokenizer.decode(best_token_ids, skip_special_tokens=True)
            generated_texts.append(generated_text)
        
        return generated_texts

