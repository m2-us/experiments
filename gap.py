import torch
import torch.nn as nn
import torch.nn.functional as F

class CLSPatchGAPFusion(nn.Module):
    def __init__(self, in_channels: int, num_storage_tokens: int = 4, out_channels: int = None):
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.num_storage_tokens = num_storage_tokens

        self.proj = nn.Sequential(
            nn.Linear(in_channels * 2, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
        )

    def forward(self, tokens: torch.Tensor):
        """
        tokens: [B, 1 + storage + N_patch, C]
        """
        cls_token = tokens[:, 0]  # [B, C]
        patch_start = 1 + self.num_storage_tokens
        patch_tokens = tokens[:, patch_start:]  # [B, N_patch, C]
        # print(f'patch_tokens: {patch_tokens.shape}')

        patch_gap = patch_tokens.mean(dim=1)  # [B, C]

        fused = torch.cat([cls_token, patch_gap], dim=1)  # [B, 2C]
        fused = self.proj(fused)  # [B, C]

        return fused