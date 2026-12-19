import torch
import torch.nn.functional as F
import torch.nn as nn
import math


class CoCoKV():
    def __init__(self, window_size=8, max_capacity_prompt=256+8, kernel_size=5, pooling='avgpool', sink_size=0, 
                 oversample_factor=3, diversity_weight=0.5, dist_feature='key', consensus_ratio=0.3, span_k=1):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        self.sink_size = sink_size
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        
        # 多样性采样参数
        self.oversample_factor = oversample_factor  
        self.diversity_weight = diversity_weight    
        self.dist_feature = dist_feature 
        
        # 共识参数
        self.consensus_ratio = consensus_ratio
        
        # 邻居扩展参数
        self.span_k = span_k

    def reset(self, window_size=8, max_capacity_prompt=256+8, kernel_size=5, pooling='avgpool', sink_size=0, 
              oversample_factor=3, diversity_weight=0.5, dist_feature='key', consensus_ratio=0.3, span_k=1):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        self.sink_size = sink_size
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.oversample_factor = oversample_factor
        self.diversity_weight = diversity_weight
        self.dist_feature = dist_feature
        self.consensus_ratio = consensus_ratio
        self.span_k = span_k

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):
        
        assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape
        
        if q_len < self.max_capacity_prompt:
            return key_states, value_states
        else:
            # 1. 计算观察窗口注意力
            q_window = query_states[..., -self.window_size:, :]
            attn_weights = torch.matmul(q_window, key_states.transpose(2, 3)) / math.sqrt(head_dim)
            
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            attn_weights[:, :, -self.window_size:, -self.window_size:] += mask.to(attn_weights.device)

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, :, : -self.window_size].sum(dim=-2)
            
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size=self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size=self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                attn_cache = attn_weights_sum
            
            # ---------------------------------------------------------------------
            # 2. Head 共识融合
            # ---------------------------------------------------------------------
            global_consensus = attn_cache.mean(dim=1, keepdim=True)
            attn_cache = attn_cache + self.consensus_ratio * global_consensus
            
            # 预算计算
            budget = self.max_capacity_prompt - self.window_size
            
            # ---------------------------------------------------------------------
            # 3. 初筛 Top-N 候选池（基于共识注意力分数）
            # ---------------------------------------------------------------------
            N_budget = min(int(self.oversample_factor * budget), attn_cache.shape[-1])
            topN_idx = attn_cache.topk(N_budget, dim=-1).indices
            
            topN_attn = attn_cache.gather(dim=-1, index=topN_idx)
            
            # 获取用于计算多样性距离的特征
            if self.dist_feature == 'key':
                feature_states = key_states
            elif self.dist_feature == 'value':
                feature_states = value_states
            else:
                raise ValueError("dist_feature must be 'key' or 'value'")
                
            feature_dim = feature_states.shape[-1]
            gather_idx = topN_idx.unsqueeze(-1).expand(-1, -1, -1, feature_dim)
            candidates = feature_states[:, :, :-self.window_size, :].gather(2, gather_idx)
            x_norm = F.normalize(candidates.float(), p=2, dim=-1)
            
            # ---------------------------------------------------------------------
            # 4. 贪心挑选锚点 (Anchors)
            # ---------------------------------------------------------------------
            # 计算需要挑选的锚点数量
            num_anchors = math.ceil(budget / self.span_k)
            num_anchors = min(num_anchors, N_budget)
            
            selected_local_idx = torch.zeros((bsz, num_heads, num_anchors), dtype=torch.long, device=x_norm.device)
            selected_mask = torch.zeros((bsz, num_heads, N_budget), dtype=torch.bool, device=x_norm.device)
            min_distances = torch.full((bsz, num_heads, N_budget), float('inf'), device=x_norm.device)
            
            # 第一个 Token 取注意力分数最大的
            best_idx = topN_attn.argmax(dim=-1)
            
            for i in range(num_anchors):
                selected_local_idx[:, :, i] = best_idx
                selected_mask.scatter_(dim=-1, index=best_idx.unsqueeze(-1), value=True)
                
                if i == num_anchors - 1:
                    break
                    
                new_selected_feat = x_norm.gather(2, best_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, feature_dim))
                sim = (x_norm * new_selected_feat).sum(dim=-1)
                dist = torch.clamp(1.0 - sim, min=0.0)
                
                min_distances = torch.minimum(min_distances, dist)
                
                # 计分公式: Attention + λ * Distance
                combined_scores = topN_attn + self.diversity_weight * min_distances
                
                # 已选位置分数压低，防止重复挑选
                combined_scores.masked_fill_(selected_mask, float('-inf'))
                
                best_idx = combined_scores.argmax(dim=-1)

            # 获取锚点的全局索引
            idx_anchors = topN_idx.gather(dim=-1, index=selected_local_idx) # (B, H, num_anchors)

            # ---------------------------------------------------------------------
            # 5. 优先级散射邻居扩展：从锚点向周围扩展，填满 budget 个 token
            # ---------------------------------------------------------------------
            past_len = attn_cache.shape[-1]
            
            # 铺设底层基准分数
            priority_map = attn_cache.clone()
            priority_map = priority_map / (priority_map.max(dim=-1, keepdim=True).values + 1e-9)
            
            # 构造中心扩展的偏移量: 例如 span_k=4 时，offsets = [-2, -1, 0, 1]
            offsets = [o for o in range(-(self.span_k // 2), self.span_k - (self.span_k // 2))]
            writes = []
            
            # 根据逻辑生成优先权写入指令
            for i in range(num_anchors):
                for j, o in enumerate(offsets):
                    if o == 0:
                        p = (num_anchors - i) * self.span_k + self.span_k + 10
                    else:
                        p = (num_anchors - i) * self.span_k + (self.span_k - j)
                    writes.append((p, i, o))
                    
            writes.sort(key=lambda x: x[0])
            
            for p, i, o in writes:
                anchor_pos = idx_anchors[:, :, i]
                target_pos = anchor_pos + o
                
                valid_mask = (target_pos >= 0) & (target_pos < past_len)
                target_pos_clamped = target_pos.clamp(0, past_len - 1)
                
                current_p = priority_map.gather(2, target_pos_clamped.unsqueeze(-1)).squeeze(-1)
                new_p = torch.where(valid_mask, torch.tensor(float(p), dtype=current_p.dtype, device=current_p.device), current_p)
                priority_map.scatter_(2, target_pos_clamped.unsqueeze(-1), new_p.unsqueeze(-1))
                
            if budget > 0:
                current_budget = min(budget, past_len)
                idx_active = priority_map.topk(current_budget, dim=-1).indices
                idx_active_sorted = idx_active.sort(dim=-1).values
            else:
                idx_active_sorted = torch.empty((bsz, num_heads, 0), dtype=torch.long, device=attn_cache.device)

            # ---------------------------------------------------------------------
            # 6. 组装：Active + Window（总token数严格等于 max_capacity_prompt）
            # ---------------------------------------------------------------------
            idx_active_expanded = idx_active_sorted.unsqueeze(-1).expand(-1, -1, -1, head_dim)
            
            k_active = key_states[:, :, :-self.window_size, :].gather(2, idx_active_expanded)
            v_active = value_states[:, :, :-self.window_size, :].gather(2, idx_active_expanded)

            parts_k = [k_active]
            parts_v = [v_active]
            
            if self.window_size > 0:
                parts_k.append(key_states[:, :, -self.window_size:, :])
                parts_v.append(value_states[:, :, -self.window_size:, :])

            key_states = torch.cat(parts_k, dim=2)
            value_states = torch.cat(parts_v, dim=2)
            
            return key_states, value_states


def init_cocokv(self):
    this_sink_size = 0
    this_window_size = 8
    this_pooling = "maxpool"
    this_kernel_size = 7
    this_feature = "key"

    self.kv_cluster = CoCoKV(
        sink_size=this_sink_size,
        max_capacity_prompt=self.config.max_capacity_prompt,
        window_size=this_window_size,
        kernel_size=this_kernel_size,
        pooling=this_pooling,
        oversample_factor=self.config.oversample_factor,
        diversity_weight=self.config.diversity_weight,
        dist_feature=this_feature,
        consensus_ratio=self.config.consensus_ratio,
        span_k=self.config.span_k
    )
