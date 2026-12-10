import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from collections import defaultdict
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch.losses as smp_losses
import numpy as np
import random
import time
import sys
import logging
import math
from torch.optim.lr_scheduler import LambdaLR

from collections import defaultdict

# Import local modules
from dataset import MultiTaskDataset, MultiTaskUniformSampler
from model_factory_dino_embeddings import MultiTaskModelFactory, TASK_CONFIGURATIONS
from utils import (
    multi_task_collate_fn,
    evaluate,
    generate_centernet_targets,
    CenterNetBoxLoss,
    CenterNetLoss,
    set_seed,
    seed_worker
)
from dino_moe import DinoWithMoEEncoder

torch.backends.cuda.matmul.allow_tf32 = False 
torch.backends.cudnn.allow_tf32 = False 

# Training configuration
LEARNING_RATE = 1e-4
BATCH_SIZE = 8
NUM_EPOCHS = 150 
DATA_ROOT_PATH = '/mnt/storage/FMC_UIA/train'
VALDATA_ROOT_PATH = '/mnt/storage/FMC_UIA/val'
ENCODER = 'mit_b4'
ENCODER_WEIGHTS = 'imagenet'
WEIGHTS_PATH = '/home/DINO_workshop/src/dino/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
RANDOM_SEED = 4242
MODEL_SAVE_PATH = '/mnt/storage/FMC_UIA/saved_model/best_model_dino_FT_encoder_decoder.pth' 
VAL_SPLIT = 0.2

def count_total_params(model):
    return sum(p.numel() for p in model.parameters())

def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def named_params(module):
    return [p for p in module.parameters() if p.requires_grad]

def add_group(param_groups, params, lr, weight_decay=None, seen=None):
    if seen is None:
        seen = set()
    uniq = []
    for p in params:
        if p is None:
            continue
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        uniq.append(p)
    if uniq:
        g = {"params": uniq, "lr": lr}
        if weight_decay is not None:
            g["weight_decay"] = weight_decay
        param_groups.append(g)
    return seen    

def make_warmup_cosine_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
    """
    Returns LambdaLR that scales each param group lr by a factor in [min_lr_ratio, 1].
    """
    assert total_steps > warmup_steps

    def lr_lambda(step: int):
        if step < warmup_steps:
            return (step + 1) / warmup_steps  # 0 -> 1
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)

def main():
    set_seed(RANDOM_SEED)
    g = torch.Generator()
    g.manual_seed(RANDOM_SEED)    
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    logging.info(f"Device used: {device}")  

    # Data loading and splitting
    # Training transforms with augmentation
    train_transforms = A.Compose([
        A.Resize(256, 256), 
        A.RandomBrightnessContrast(p=0.2),
        A.GaussNoise(p=0.1),         
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'], clip=True, min_visibility=0.1))
    
    # Validation transforms without augmentation
    val_transforms = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'], clip=True, min_visibility=0.1))

    # Create separate datasets with different transforms
    train_dataset = MultiTaskDataset(data_root=DATA_ROOT_PATH, transforms=train_transforms)
    val_dataset = MultiTaskDataset(data_root=VALDATA_ROOT_PATH, transforms=val_transforms)

    # Split indices
    train_sampler = MultiTaskUniformSampler(train_dataset, batch_size=BATCH_SIZE)
    # train_sampler = MultiTaskUniformSampler(train_subset, batch_size=BATCH_SIZE)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        # train_subset,
        batch_sampler=train_sampler, 
        num_workers=4, 
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
        collate_fn=multi_task_collate_fn
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=8,
        shuffle=False, 
        num_workers=4, 
        pin_memory=True,
        collate_fn=multi_task_collate_fn
    )
    
    # Model and loss setup
    model = MultiTaskModelFactory(encoder_name=ENCODER, encoder_weights=None, task_configs=TASK_CONFIGURATIONS, unfreeze_n=6, is_moe=False).to(device)  

    # Train decoder
    for p in model.dpt_decoder.parameters():
        p.requires_grad = True
    
    # Train detection adapter
    for p in model.det_adapter.parameters():
        p.requires_grad = True
    
    # Train all task heads
    for p in model.heads.parameters():
        p.requires_grad = True
        
    total = count_trainable_params(model)
    logging.info("\n---Trainable params breakdown: ---")    
    logging.info(f"Encoder Total  : {count_total_params(model.encoder)}")
    logging.info(f"Encoder        : {count_trainable_params(model.encoder)}")
    logging.info(f"DPT Decoder    : {count_trainable_params(model.dpt_decoder)}")
    logging.info(f"Det Adapter    : {count_trainable_params(model.det_adapter)}")
    logging.info(f"Heads          : {count_trainable_params(model.heads)}")
    logging.info(f"TOTAL          : {count_trainable_params(model)}")       

    for k, head in model.heads.items():   # adapt to your structure
        n = sum(p.numel() for p in head.parameters() if p.requires_grad)
        logging.info(f'{k}, {n}')    
    
    loss_functions = {
        'segmentation': smp_losses.DiceLoss(mode='multiclass'), 
        'classification': nn.CrossEntropyLoss(),
        'Regression': nn.MSELoss(), 
        'detection': CenterNetLoss()
    }
    task_id_to_name = {cfg['task_id']: cfg['task_name'] for cfg in TASK_CONFIGURATIONS}

    # Optimization setup
    logging.info("\n--- Setting parameter groups ---")
    seen = set() 
    
    param_groups = [
        {"params": model.encoder.parameters(),     "lr": LEARNING_RATE*0.1, "weight_decay": 1e-4},
        {"params": model.dpt_decoder.parameters(), "lr": LEARNING_RATE, "weight_decay": 1e-4},
        {"params": model.det_adapter.parameters(), "lr": LEARNING_RATE, "weight_decay": 1e-4},
        {"params": model.heads.parameters(),       "lr": LEARNING_RATE*2, "weight_decay": 1e-4},
    ]  
    
    logging.info(f"Base LR        : {LEARNING_RATE}")
    logging.info(f"Encoder LR     : {LEARNING_RATE*0.1}")    
    logging.info(f"dpt_decoder LR : {LEARNING_RATE}")
    logging.info(f"det_adapter LR : {LEARNING_RATE}")
    logging.info(f"Heads LR       : {LEARNING_RATE*2}") 

    optimizer = optim.AdamW(param_groups)

    steps_per_epoch = len(train_loader)
    total_steps = NUM_EPOCHS * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)  # 5% warmup; common
    scheduler = make_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1)    
    logging.info("\n--- Cosine Annealing Scheduler configured ---")

    best_val_score = -float('inf')
    logging.info("\n" + "="*50 + "\n--- Start Training ---")

    global_step = 0
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_train_losses = defaultdict(list)
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]")
        
        for batch in loop:
            images = batch['image'].to(device)
            task_ids = batch['task_id']
            # Manually stack labels list to tensor
            labels = torch.stack(batch['label']).to(device)

            # All samples in batch belong to the same task due to sampler
            current_task_id = task_ids[0]
            task_name = task_id_to_name[current_task_id]

            outputs, _, _ = model(images, task_id=current_task_id)
            
            # Grid-based detection logic
            if task_name == 'old_detection':
                _, _, h, w = outputs.shape
                # print(f'outputs shape {outputs.shape}')
                # print(f'outputs max {outputs.max()}')
                # print(f'outputs min {outputs.min()}')
                
                # Calculate center of GT box (normalized)
                gt_center_x = (labels[:, 0] + labels[:, 2]) / 2.0
                gt_center_y = (labels[:, 1] + labels[:, 3]) / 2.0
                # print(f'gt_center_x and gt_center_y {gt_center_x}, {gt_center_y}')

                # Map to grid coordinates
                coord_h = torch.clamp((gt_center_y * h).long(), 0, h - 1)
                coord_w = torch.clamp((gt_center_x * w).long(), 0, w - 1)
                # print(f'coord_h and coord_w {coord_h}, {coord_w}')

                # Extract prediction from the specific grid cell
                final_outputs = torch.zeros((images.shape[0], 5), device=device)
                for i in range(images.shape[0]):
                    final_outputs[i] = outputs[i, :, coord_h[i], coord_w[i]]
            else:
                final_outputs = outputs

            if task_name == "detection":
                pred_hm = outputs[:, 0:1]
                pred_wh = outputs[:, 1:3]
            
                gt_hm, gt_wh, reg_mask = generate_centernet_targets(
                    labels,
                    input_shape=(images.shape[2], images.shape[3]),
                    device=device,
                    stride=2
                )
                loss = loss_functions[task_name](pred_hm, pred_wh, gt_hm, gt_wh, reg_mask)
                if epoch < 5:
                    loss = loss * 0.0 
                elif epoch < 20:
                    loss = loss * 0.05                    
                else:
                    loss = loss * 0.1    
                
                # print("reg_mask:", reg_mask.sum().item())
                # print("gt_hm:", gt_hm.max().item())
                # print("gt_wh max:", gt_wh.max().item())
                # print("gt_wh mean:", gt_wh[reg_mask.expand_as(gt_wh) > 0].mean().item())                

            elif task_name == 'Regression':
                loss = loss_functions[task_name](outputs, labels)
                # Scale up regression loss
                loss = loss * 20.0
            else:
                loss = loss_functions[task_name](final_outputs, labels)
            
            # optimizer.zero_grad()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0
            )            
            optimizer.step()
            scheduler.step()            
            global_step += 1            
            
            epoch_train_losses[current_task_id].append(loss.item())
            loop.set_postfix(loss=loss.item(), task=current_task_id, lr=scheduler.get_last_lr()[0])

        # Train reporting
        logging.info("\n--- Epoch {} Average Train Loss Report ---".format(epoch + 1))
        sorted_task_ids = sorted(epoch_train_losses.keys())
        for task_id in sorted_task_ids:
            avg_loss = np.mean(epoch_train_losses[task_id])
            logging.info(f"  - Task '{task_id:<25}': {avg_loss:.4f}")
        logging.info("-" * 40)

        # Validation
        val_results_df = evaluate(model, val_loader, device)
        
        score_cols = [col for col in val_results_df.columns if 'MAE' not in col and isinstance(val_results_df[col].iloc[0], (int, float))]
        avg_val_score = 0
        if not val_results_df.empty and score_cols:
            avg_val_score = val_results_df[score_cols].mean().mean()

        logging.info("\n--- Epoch {} Validation Report ---".format(epoch + 1))
        if not val_results_df.empty:
            logging.info(val_results_df.to_string(index=False))
        logging.info(f"--- Average Val Score (Higher is better): {avg_val_score:.4f} ---")

        if avg_val_score > best_val_score:
            best_val_score = avg_val_score
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            logging.info(f"-> New best model saved! Score improved to: {best_val_score:.4f}\n")

    logging.info(f"\n--- Training Finished ---\nBest model saved at: {MODEL_SAVE_PATH}")

if __name__ == '__main__':
    logging.basicConfig(filename="log/log_DINO_workshop_FT_encoder.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))  
    main()