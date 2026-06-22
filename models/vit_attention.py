import math
import os
import warnings
from typing import Optional, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors.torch import load_file as safetensors_load_file
except Exception:
    safetensors_load_file = None


class ViTPatchAttention(nn.Module):
    """
    使用预训练 DeiT-Tiny 提取 patch 重要性。

    输入:
        x: [N, 3, H, W]
           默认假设来自你当前 dataloader，数值范围约为 [-1, 1]
    输出:
        scores: [N, G*G]
           当 target_grid=8 时，输出 [N, 64]

    权重加载逻辑:
        1) 若显式传入 local_weights_path 且存在，则优先本地加载
        2) 否则自动尝试以下常见位置:
           - ./model.safetensors
           - 当前 vit_attention.py 同目录下的 model.safetensors
           - 当前 vit_attention.py 上一级目录下的 model.safetensors
        3) 如果本地没找到，再根据 pretrained=True/False 决定是否走 timm 预训练加载
    """

    def __init__(
        self,
        model_name: str = "deit_tiny_patch16_224.fb_in1k",
        pretrained: bool = True,
        vit_input_size: int = 224,
        target_grid: Union[int, Tuple[int, int]] = 8,
        input_range: str = "minus_one_to_one",   # "minus_one_to_one" or "zero_to_one"
        normalize_scores: bool = True,
        freeze: bool = True,
        device: Optional[torch.device] = None,
        local_weights_path: Optional[str] = None,
    ):
        super().__init__()

        self.model_name = model_name
        self.vit_input_size = vit_input_size
        self.target_grid = target_grid
        self.input_range = input_range
        self.normalize_scores = normalize_scores
        self.local_weights_path = self._resolve_local_weights_path(local_weights_path)
        self.weight_source = None

        self.model = self._build_model(pretrained=pretrained)
        self.model.eval()

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

        if device is not None:
            self.model.to(device)

        # ImageNet normalization for pretrained DeiT
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def _resolve_local_weights_path(self, local_weights_path: Optional[str]) -> Optional[str]:
        candidates = []

        if local_weights_path is not None:
            candidates.append(local_weights_path)

        file_dir = os.path.dirname(os.path.abspath(__file__))
        candidates.extend([
            os.path.join(os.getcwd(), "model.safetensors"),
            os.path.join(file_dir, "model.safetensors"),
            os.path.join(file_dir, "..", "model.safetensors"),
        ])

        seen = set()
        for path in candidates:
            norm_path = os.path.abspath(path)
            if norm_path in seen:
                continue
            seen.add(norm_path)
            if os.path.isfile(norm_path):
                return norm_path
        return None

    def _load_local_state_dict(self, path: str):
        ext = os.path.splitext(path)[1].lower()

        if ext == ".safetensors":
            if safetensors_load_file is None:
                raise ImportError(
                    "检测到 .safetensors 权重，但当前环境未安装 safetensors。"
                )
            state_dict = safetensors_load_file(path)
        else:
            obj = torch.load(path, map_location="cpu")
            if isinstance(obj, dict) and "state_dict" in obj:
                state_dict = obj["state_dict"]
            else:
                state_dict = obj

        if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
            state_dict = state_dict["model"]

        cleaned_state_dict = {}
        for k, v in state_dict.items():
            new_k = k
            if new_k.startswith("module."):
                new_k = new_k[len("module."):]
            cleaned_state_dict[new_k] = v

        return cleaned_state_dict

    def _build_model(self, pretrained: bool):
        if self.local_weights_path is not None:
            model = timm.create_model(self.model_name, pretrained=False)
            state_dict = self._load_local_state_dict(self.local_weights_path)
            incompatible = model.load_state_dict(state_dict, strict=False)
            self.weight_source = f"local:{self.local_weights_path}"

            missing = list(incompatible.missing_keys)
            unexpected = list(incompatible.unexpected_keys)
            if missing or unexpected:
                warnings.warn(
                    "Local ViT weights loaded with strict=False. "
                    f"missing_keys={len(missing)}, unexpected_keys={len(unexpected)}"
                )
            return model

        model = timm.create_model(self.model_name, pretrained=pretrained)
        self.weight_source = "timm_pretrained" if pretrained else "random_init"
        return model

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        1) 把你 dataloader 的 [-1,1] 图像还原到 [0,1]
        2) resize 到 224x224
        3) 做 ImageNet normalize
        """
        if self.input_range == "minus_one_to_one":
            x = (x * 0.5 + 0.5).clamp(0.0, 1.0)
        elif self.input_range == "zero_to_one":
            x = x.clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unsupported input_range: {self.input_range}")

        x = F.interpolate(
            x,
            size=(self.vit_input_size, self.vit_input_size),
            mode="bilinear",
            align_corners=False,
        )
        x = (x - self.imagenet_mean) / self.imagenet_std
        return x

    @torch.no_grad()
    def extract_raw_attention(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回 DeiT 原始 patch attention 分数:
            [N, 196]  对应 14x14 patch 网格
        """
        model = self.model
        x = self.preprocess(x)

        B = x.shape[0]

        # patch embed
        x = model.patch_embed(x)  # [B, N_patch, C]

        # class token
        cls_token = model.cls_token.expand(B, -1, -1)

        # DeiT distilled 版本可能有 dist_token，这里兼容一下
        has_dist_token = hasattr(model, "dist_token") and model.dist_token is not None
        if has_dist_token:
            dist_token = model.dist_token.expand(B, -1, -1)
            x = torch.cat((cls_token, dist_token, x), dim=1)
            patch_start = 2
        else:
            x = torch.cat((cls_token, x), dim=1)
            patch_start = 1

        # positional embedding
        x = x + model.pos_embed[:, :x.size(1), :]
        x = model.pos_drop(x)

        all_cls_to_patch = []

        # 逐层提取 attention
        for blk in model.blocks:
            y = blk.norm1(x)  # [B, tokens, C]
            B_, N_, C_ = y.shape

            qkv = blk.attn.qkv(y).reshape(
                B_, N_, 3, blk.attn.num_heads, C_ // blk.attn.num_heads
            )
            qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, tokens, dim]
            q, k, v = qkv[0], qkv[1], qkv[2]

            attn = (q @ k.transpose(-2, -1)) * blk.attn.scale
            attn = attn.softmax(dim=-1)

            # 取 CLS token 对所有图像 patch 的注意力
            cls_to_patch = attn[:, :, 0, patch_start:]  # [B, heads, N_patch]
            all_cls_to_patch.append(cls_to_patch)

            # 用官方 block 前向继续往后走，避免自己重写 block 细节
            x = blk(x)

        # [L, B, heads, N_patch] -> [B, N_patch]
        all_cls_to_patch = torch.stack(all_cls_to_patch, dim=0)
        raw_scores = all_cls_to_patch.mean(dim=(0, 2))

        return raw_scores

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        return_raw_14x14: bool = False,
    ) -> torch.Tensor:
        """
        x: [N, 3, H, W]

        return_raw_14x14=False:
            返回映射到目标 patch 网格后的分数，比如 [N, 64]

        return_raw_14x14=True:
            返回原始 14x14 attention map, 形状 [N, 1, 14, 14]
        """
        raw_scores = self.extract_raw_attention(x)  # [N, 196]

        patch_hw = int(math.sqrt(raw_scores.shape[-1]))
        if patch_hw * patch_hw != raw_scores.shape[-1]:
            raise ValueError(f"Patch number {raw_scores.shape[-1]} is not a square.")

        raw_map = raw_scores.view(x.size(0), 1, patch_hw, patch_hw)  # [N, 1, 14, 14]

        if return_raw_14x14:
            return raw_map

        if isinstance(self.target_grid, int):
            target_size = (self.target_grid, self.target_grid)
        else:
            target_size = self.target_grid

        # 从 14x14 映射到你的通信 patch 网格，比如 8x8
        resized_map = F.interpolate(raw_map, size=target_size, mode="area")
        scores = resized_map.flatten(1)  # [N, G*G]

        if self.normalize_scores:
            scores = scores / (scores.sum(dim=1, keepdim=True) + 1e-8)

        return scores


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViTPatchAttention(
        model_name="deit_tiny_patch16_224.fb_in1k",
        pretrained=True,
        vit_input_size=224,
        target_grid=8,
        input_range="minus_one_to_one",
        normalize_scores=True,
        freeze=True,
        device=device,
    )

    print("ViT weight source:", model.weight_source)

    x = torch.randn(2, 3, 64, 64, device=device)  # 模拟来自 dataloader 的输入
    scores = model(x)  # [2, 64]
    raw_map = model(x, return_raw_14x14=True)  # [2, 1, 14, 14]

    print("scores shape:", scores.shape)
    print("raw attention map shape:", raw_map.shape)
