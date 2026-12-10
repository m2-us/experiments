import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import List, Dict
from dino_moe import DinoWithMoEEncoder, SimpleVitSegDecoder
# from dpt import DPT
from typing import Optional, Union, Callable
from segmentation_models_pytorch.base.modules import Activation
from segmentation_models_pytorch.decoders.dpt.decoder import DPTSegmentationHead
from collections import OrderedDict
from gap import CLSPatchGAPFusion
from centernet import MiniFPN, CenterNetHead

# Task configuration list
TASK_CONFIGURATIONS = [
    {'task_name': 'Regression', 'num_classes': 2, 'task_id': 'FUGC'},
    {'task_name': 'Regression', 'num_classes': 3, 'task_id': 'IUGC'},
    {'task_name': 'Regression', 'num_classes': 2, 'task_id': 'fetal_femur'},
    {'task_name': 'classification', 'num_classes': 2, 'task_id': 'breast_2cls'},
    {'task_name': 'classification', 'num_classes': 3, 'task_id': 'breast_3cls'},
    {'task_name': 'classification', 'num_classes': 8, 'task_id': 'fetal_head_pos_cls'},
    {'task_name': 'classification', 'num_classes': 6, 'task_id': 'fetal_plane_cls'},
    {'task_name': 'classification', 'num_classes': 8, 'task_id': 'fetal_sacral_pos_cls'},
    {'task_name': 'classification', 'num_classes': 2, 'task_id': 'liver_lesion_2cls'},
    {'task_name': 'classification', 'num_classes': 2, 'task_id': 'lung_2cls'},
    {'task_name': 'classification', 'num_classes': 3, 'task_id': 'lung_disease_3cls'},
    {'task_name': 'classification', 'num_classes': 6, 'task_id': 'organ_cls'},
    {'task_name': 'detection', 'num_classes': 1, 'task_id': 'thyroid_nodule_det'},
    {'task_name': 'detection', 'num_classes': 1, 'task_id': 'uterine_fibroid_det'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'breast_lesion'},
    {'task_name': 'segmentation', 'num_classes': 4, 'task_id': 'cardiac_multi'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'carotid_artery'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'cervix'},
    {'task_name': 'segmentation', 'num_classes': 3, 'task_id': 'cervix_multi'},
    {'task_name': 'segmentation', 'num_classes': 5, 'task_id': 'fetal_abdomen_multi'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'fetal_head'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'fetal_heart'},
    {'task_name': 'segmentation', 'num_classes': 3, 'task_id': 'head_symphysis_multi'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'lung'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'ovary_tumor'},
    {'task_name': 'segmentation', 'num_classes': 2, 'task_id': 'thyroid_nodule'},
]

# 1) collect unique task_ids
task_ids = sorted({cfg["task_id"] for cfg in TASK_CONFIGURATIONS})
# 2) build mappings
TASK_NAME_TO_IDX = {name: i for i, name in enumerate(task_ids)}

MODEL_PATH = '/home/DINO_workshop/src/dino/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
REPO_DIR = '/home/DINO_workshop/dinov3'

# dinov3_vitb16 = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights=MODEL_PATH)
dinov3_vitb16 = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', pretrained=True)

ckpt = torch.load(MODEL_PATH, map_location='cpu')

# DINO checkpoints often store weights under different keys
if 'model' in ckpt:
    state_dict = ckpt['model']
elif 'state_dict' in ckpt:
    state_dict = ckpt['state_dict']
else:
    state_dict = ckpt

msg = dinov3_vitb16.load_state_dict(state_dict, strict=True)
print(msg)

def tokens_to_map(tokens):
    """
    tokens: [B, N, C]
    return: [B, C, H, W]
    """
    B, N, C = tokens.shape
    H = W = int(N ** 0.5)
    assert H * W == N, f"N={N} is not square"

    x = tokens.transpose(1, 2).contiguous()
    x = x.view(B, C, H, W)
    return x
    
class SmpClassificationHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, hidden=512, dropout=0.2):
        super().__init__()

        self.fusion = CLSPatchGAPFusion(
            in_channels=in_channels,
            out_channels=in_channels,
        )
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.BatchNorm1d(in_channels // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(in_channels // 2, num_classes),
        )        

    def forward(self, tokens):  # (B, 768, 16, 16)
        x = self.fusion(tokens)
        return self.classifier(x)        

class RegressionHead(nn.Module):
    """Custom head for regression tasks."""
    def __init__(self, in_channels: int, num_points: int):
        super().__init__()

        self.fusion = CLSPatchGAPFusion(
            in_channels=in_channels,
            out_channels=in_channels,
        )
        self.regressor = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.GELU(),
            nn.Linear(in_channels // 2, num_points * 2),
        )        

    def forward(self, tokens: torch.Tensor):
        """
        tokens: [B, N, C]
        """
        x = self.fusion(tokens)
        return self.regressor(x)        

class FPNGridDetectionHead(nn.Module):
    """Detection head designed for FPN outputs."""
    def __init__(self, fpn_out_channels: int, num_classes: int = 1, num_anchors: int = 1):
        super().__init__()
        mid_channels = 128
        num_outputs = num_anchors * (4 + num_classes)
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(fpn_out_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
            nn.Conv2d(mid_channels, num_outputs, kernel_size=1)
        )

    def forward(self, fpn_features: torch.Tensor):
        # Input fpn_features is already a single fused tensor from FPN Decoder
        predictions_map = self.conv_block(fpn_features)
        
        # Apply sigmoid to bbox coordinates (first 4 channels)
        predictions_map[:, :4] = torch.sigmoid(predictions_map[:, :4])
        
        return predictions_map

class FPNGridDetectionHeadV2(nn.Module):
    """
    Simple dense head:
      - obj_logits: (B,1,H,W)
      - box_map:    (B,4,H,W)  in [0,1] via sigmoid (relative to image)
    """
    def __init__(self, fpn_out_channels: int, num_classes: int, mid_channels: int = 128):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Conv2d(fpn_out_channels, mid_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.ReLU(inplace=True),
        )

        self.obj_head = nn.Conv2d(mid_channels, num_classes, kernel_size=1)   # logits
        self.box_head = nn.Conv2d(mid_channels, 4, kernel_size=1)   # raw -> sigmoid in loss/decoding

    def forward(self, fpn_features: torch.Tensor):
        x = self.shared(fpn_features)
        obj_logits = self.obj_head(x)
        box_raw = self.box_head(x)
        return box_raw, obj_logits

        
# ====================================================================
# --- 2. Multi-Task Model Factory ---
# ====================================================================

class MultiTaskModelFactory(nn.Module):
    def __init__(self, encoder_name: str, encoder_weights: str, task_configs: List[Dict], unfreeze_n: int = 6, feature_dim: int = 768, is_moe=True):
        super().__init__()
        
        # Initialize shared encoder
        print(f"Initializing shared encoder: {encoder_name}")

        # Build mapping from your configuration
        self.task_name_to_index = TASK_NAME_TO_IDX

        self.encoder = DinoWithMoEEncoder(
            backbone=dinov3_vitb16,
            moe_block_indices=(6, 7, 8, 9, 10, 11),
            num_tasks_for_moe=len(TASK_CONFIGURATIONS),
            task_dim=32,
            num_experts=4,
            unfreeze_last_n=unfreeze_n,
            is_moe=is_moe
        )
        
        # Trick: Create a temp DPT model to extract its decoder
        temp_dpt_model = smp.DPT(
            encoder_name='tu-vit_base_patch16_224.dino',
            encoder_weights=None,
            in_channels=3,
            classes=1, 
            decoder_readout='ignore',
            dynamic_img_size=True
        )
        self.dpt_decoder = temp_dpt_model.decoder

        self.det_adapter = MiniFPN(
            in_channels=256,
            out_channels=128,
        )   
        
        # Initialize task heads
        self.heads = nn.ModuleDict()
        
        print(f"Creating heads for {len(task_configs)} tasks...")
        for config in task_configs:
            task_id = config['task_id']
            task_name = config['task_name']
            num_classes = config['num_classes']
            
            head_module = None
            if task_name == 'segmentation':
                head_module = DPTSegmentationHead(
                    in_channels=256,
                    out_channels=num_classes,
                    kernel_size=3,
                    upsampling=2,
                )
            elif task_name == 'classification':
                head_module = SmpClassificationHead(
                    in_channels=feature_dim,  # dinov3_moe
                    num_classes=num_classes
                )

            elif task_name == 'Regression':
                num_points = config['num_classes']
                head_module = RegressionHead(
                    in_channels=feature_dim,  # dinov3_moe
                    num_points=num_points
                )

            elif task_name == 'detection':   
                head_module = CenterNetHead(
                    in_channels=128,
                    num_classes=num_classes,
                )

            if head_module:
                self.heads[task_id] = head_module
            else:
                print(f"Warning: Unknown task type '{task_name}' for {task_id}")

    def forward(self, x: torch.Tensor, task_id: str) -> torch.Tensor:
        task_index = self.task_name_to_index[task_id]
        out, feat_tokens, prefix_tokens = self.encoder(x, task_index)
        # print(f'out: {out.shape}')  # [B, 261, 768]
        # print(f'feat_tokens[0]: {feat_tokens[:,0].shape}')
        
        if task_id not in self.heads:
            raise ValueError(f"Task ID '{task_id}' not found.")

        task_config = next((item for item in TASK_CONFIGURATIONS if item["task_id"] == task_id), None)
        task_name = task_config['task_name'] if task_config else None

        # Route features based on task type
        if task_name in ['segmentation']:
            # Use DINO features for dense prediction tasks
            feat_maps = [tokens_to_map(f) for f in feat_tokens]
            dpt_features = self.dpt_decoder(feat_maps, prefix_tokens)
            # print(f'dpt_features shape: {dpt_features.shape}')
            output = self.heads[task_id](dpt_features)
        elif task_name in ['detection']:
            # Use DINO features for dense prediction tasks
            feat_maps = [tokens_to_map(f) for f in feat_tokens]
            dpt_features = self.dpt_decoder(feat_maps, prefix_tokens) 
            # print(f"dpt_features shape {dpt_features.shape}")
            det_features = self.det_adapter(dpt_features)
            output = self.heads[task_id](det_features)        
        else: 
            # Use encoder features directly for global prediction tasks
            output = self.heads[task_id](out)
            
        return output, prefix_tokens, feat_tokens

# Example usage

if __name__ == '__main__':
    model = MultiTaskModelFactory(
        encoder_name='tu-vit_base_patch16_224.dino',   # to initialize decoder
        encoder_weights=None,
        task_configs=TASK_CONFIGURATIONS,
        is_moe=False
    )

    print("\n--- Forward Pass Test ---")
    dummy_image_batch = torch.randn(2, 3, 256, 256) # Reduced batch size for test

    # Test specific tasks
    # test_tasks = ['cardiac_multi']
    test_tasks = ['cardiac_multi', 'fetal_plane_cls', 'FUGC', 'thyroid_nodule_det']

    for t_id in test_tasks:
        try:
            out = model(dummy_image_batch, task_id=t_id)
            print(f"Task: {t_id:<25} | Output Shape: {out.shape}")
        except Exception as e:
            print(f"Task: {t_id:<25} | Error: {e}")    
