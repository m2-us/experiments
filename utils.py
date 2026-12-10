import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
from model_factory_dino_embeddings import TASK_CONFIGURATIONS  # Needed for task name mapping

from monai.metrics import DiceMetric
from monai.networks.utils import one_hot


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def seed_worker(worker_id):
    worker_seed = 42 + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def draw_gaussian(hm, cy, cx, sigma=2):
    H, W = hm.shape
    y = torch.arange(H, device=hm.device).view(H, 1)
    x = torch.arange(W, device=hm.device).view(1, W)
    g = torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    hm[:] = torch.maximum(hm, g)

def generate_centernet_targets(labels, input_shape, device, stride=2):
    B = labels.shape[0]
    feat_h, feat_w = input_shape[0] // stride, input_shape[1] // stride

    heatmap = torch.zeros((B, 1, feat_h, feat_w), device=device)
    wh = torch.zeros((B, 2, feat_h, feat_w), device=device)
    reg_mask = torch.zeros((B, 1, feat_h, feat_w), device=device)

    yy, xx = torch.meshgrid(
        torch.arange(feat_h, device=device),
        torch.arange(feat_w, device=device),
        indexing="ij"
    )

    for i in range(B):
        if labels[i, 0] < 0:
            continue

        box = labels[i] * torch.tensor(
            [feat_w, feat_h, feat_w, feat_h],
            device=device
        )

        x1, y1, x2, y2 = box
        w_obj = x2 - x1
        h_obj = y2 - y1

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        cx_int = min(max(int(cx), 0), feat_w - 1)
        cy_int = min(max(int(cy), 0), feat_h - 1)

        sigma = 2.0
        dist = (xx - cx_int) ** 2 + (yy - cy_int) ** 2
        heatmap_i = torch.exp(-dist / (2 * sigma * sigma))

        heatmap[i, 0] = torch.maximum(heatmap[i, 0], heatmap_i)

        wh[i, 0, cy_int, cx_int] = w_obj
        wh[i, 1, cy_int, cx_int] = h_obj
        reg_mask[i, 0, cy_int, cx_int] = 1.0

    return heatmap, wh, reg_mask

def multi_task_collate_fn(batch):
    """
    Custom collate function to handle different label shapes in multi-task learning.
    Images are stacked; labels and task_ids remain as lists.
    """
    images = [item['image'] for item in batch]
    labels = [item['label'] for item in batch]
    task_ids = [item['task_id'] for item in batch]
    
    # Stack images as they have consistent dimensions
    images = torch.stack(images, 0)
    
    return {'image': images, 'label': labels, 'task_id': task_ids}

def select_best_from_grid(pred_map):
    # pred_map: (B, 5, H, W)
    print(pred_map.shape)
    B, _, H, W = pred_map.shape
    scores = pred_map[:, 4, :, :].view(B, -1)           # (B, H*W)
    best_idx = scores.argmax(dim=1)                     # (B,)

    best_h = best_idx // W
    best_w = best_idx % W

    best_pred = torch.zeros(B, 5, device=pred_map.device)
    for i in range(B):
        best_pred[i, :4] = pred_map[i, :4, best_h[i], best_w[i]]
        best_pred[i, 4]  = pred_map[i, 4, best_h[i], best_w[i]]
    return best_pred  # (B, 5)

def _order_xyxy(box: torch.Tensor) -> torch.Tensor:
    """
    box: (B,4) in any xyxy order -> returns (B,4) with x1<=x2, y1<=y2
    """
    x1, y1, x2, y2 = box.unbind(dim=-1)
    x_min = torch.minimum(x1, x2)
    x_max = torch.maximum(x1, x2)
    y_min = torch.minimum(y1, y2)
    y_max = torch.maximum(y1, y2)
    return torch.stack([x_min, y_min, x_max, y_max], dim=-1)

def focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, reduction="mean"):
    """
    Sigmoid focal loss.
    logits, targets: same shape
    targets: 0/1 (or soft [0,1])
    """
    # BCE per element
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)

    # p_t is p if target=1 else (1-p)
    p_t = p * targets + (1 - p) * (1 - targets)

    # focal modulation
    loss = bce * ((1 - p_t) ** gamma)

    # alpha balancing
    if alpha is not None:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        return loss    

class CenterNetLoss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, pred_hm, pred_wh, gt_hm, gt_wh, reg_mask):
        """
        Args:
            pred_hm: [B, 1, H, W] logits (before sigmoid)
            pred_wh: [B, 2, H, W]
        """
        # Modified Focal Loss
        pos_inds = gt_hm.eq(1).float()
        neg_inds = gt_hm.lt(1).float()
        
        # Higher weight for negatives farther from center
        neg_weights = torch.pow(1 - gt_hm, 4)
        
        pred_hm = torch.sigmoid(pred_hm)
        pred_hm = torch.clamp(pred_hm, 1e-6, 1 - 1e-6)
        
        pos_loss = torch.log(pred_hm) * torch.pow(1 - pred_hm, 2) * pos_inds
        neg_loss = torch.log(1 - pred_hm) * torch.pow(pred_hm, 2) * neg_weights * neg_inds
        
        num_pos = pos_inds.float().sum()
        
        if num_pos == 0:
            loss_hm = -neg_loss.sum()
        else:
            loss_hm = -(pos_loss.sum() + neg_loss.sum()) / num_pos
            
        # WH L1 Loss - only regress at center points
        loss_wh = F.l1_loss(pred_wh, gt_wh, reduction='none') * reg_mask
        
        if num_pos > 0:
            loss_wh = loss_wh.sum() / num_pos
        else:
            loss_wh = loss_wh.sum()
            
        # Heatmap weight: 1.0, WH weight: 0.1
        return loss_hm + 0.1 * loss_wh

class CenterNetBoxLoss(nn.Module):
    def __init__(self, hm_weight=1.0, wh_weight=1.0, off_weight=1.0):
        super().__init__()
        self.hm_weight = hm_weight
        self.wh_weight = wh_weight
        self.off_weight = off_weight

    def focal_loss(self, pred, gt):
        eps = 1e-6
        pred = pred.clamp(eps, 1 - eps)

        pos = gt.eq(1).float()
        neg = gt.lt(1).float()
        neg_weights = torch.pow(1 - gt, 4)

        pos_loss = -torch.log(pred) * torch.pow(1 - pred, 2) * pos
        neg_loss = -torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg

        num_pos = pos.sum()
        return (pos_loss.sum() + neg_loss.sum()) / num_pos.clamp(min=1.0)

    def forward(self, pred, targets, image_size=None):
        """
        pred: [B, 5, H, W]
              channel 0: heatmap in [0,1]
              channel 1-2: normalized width/height in [0,1]
              channel 3-4: offset in [0,1]
        targets: [B, 4] normalized xyxy in [0,1]
        """
        B, _, H, W = pred.shape
        device = pred.device

        pred_hm = pred[:, 0:1]
        pred_wh = pred[:, 1:3]
        pred_off = pred[:, 3:5]

        gt_hm = torch.zeros_like(pred_hm)
        gt_wh = torch.zeros_like(pred_wh)
        gt_off = torch.zeros_like(pred_off)
        mask = torch.zeros((B, 1, H, W), device=device)

        for b in range(B):
            x1, y1, x2, y2 = targets[b]

            if x1 < 0:
                continue

            x1, y1, x2, y2 = x1.clamp(0, 1), y1.clamp(0, 1), x2.clamp(0, 1), y2.clamp(0, 1)

            cx = (x1 + x2) * 0.5 * W
            cy = (y1 + y2) * 0.5 * H

            cx_int = torch.clamp(cx.long(), 0, W - 1)
            cy_int = torch.clamp(cy.long(), 0, H - 1)

            # normalized width/height, matching sigmoid head output
            bw = (x2 - x1).clamp(min=0)
            bh = (y2 - y1).clamp(min=0)

            # gt_hm[b, 0, cy_int, cx_int] = 1.0
            draw_gaussian(gt_hm[b, 0], cy_int, cx_int, sigma=2)
            gt_wh[b, :, cy_int, cx_int] = torch.stack([bw, bh])
            gt_off[b, :, cy_int, cx_int] = torch.stack([
                cx - cx_int.float(),
                cy - cy_int.float()
            ])
            mask[b, 0, cy_int, cx_int] = 1.0

        hm_loss = self.focal_loss(pred_hm, gt_hm)

        num_pos = mask.sum().clamp(min=1.0)

        wh_loss = F.l1_loss(pred_wh * mask, gt_wh * mask, reduction="sum") / num_pos
        off_loss = F.l1_loss(pred_off * mask, gt_off * mask, reduction="sum") / num_pos

        return (
            self.hm_weight * hm_loss
            + self.wh_weight * wh_loss
            + self.off_weight * off_loss
        )

class DetectionLoss(nn.Module):
    """A simplified loss function for object detection (Cls + Reg)."""
    def __init__(self, classification_weight=1.0, box_regression_weight=8.0):
        super().__init__()
        self.classification_loss = nn.BCEWithLogitsLoss()
        self.box_regression_loss = nn.L1Loss()
        self.cls_w, self.box_w = classification_weight, box_regression_weight

    def forward(self, predictions, targets):
        # predictions: [B, 5], targets: [B, 4]
        pred_boxes, pred_scores = predictions[:, :4], predictions[:, 4].squeeze(-1)
        # print(f'pred_boxes min {pred_boxes.min()}')
        # print(f'pred_boxes max {pred_boxes.max()}')
        # print(f'pred_scores min {pred_scores.min()}')
        # print(f'pred_scores max {pred_scores.max()}')
        # print(f'targets shape {targets.shape}')
        
        # Filter valid targets (dummy targets are usually -1)
        valid_indices = (targets[:, 0] >= 0).view(-1)
        # print(f'valid_indices {valid_indices}')
        if not valid_indices.any(): 
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)
        
        cls_loss = self.classification_loss(pred_scores[valid_indices], torch.ones_like(pred_scores)[valid_indices])
        box_loss = self.box_regression_loss(pred_boxes[valid_indices], targets[valid_indices])
        
        return self.cls_w * cls_loss + self.box_w * box_loss     


class DetectionLossV2(nn.Module):
    def __init__(self, obj_w=1.0, box_w=8.0):
        super().__init__()
        self.obj_w = obj_w
        self.box_w = box_w

    def forward(self, outputs, targets_norm):
        """
        outputs: (obj_logits, box_raw)
          obj_logits: (B,1,H,W)  logits
          box_raw:    (B,4,H,W)  raw -> sigmoid to [0,1] for xyxy
        targets_norm: (B,4) xyxy in [0,1], use -1 for no object (optional)
        """
        box_raw, obj_logits = outputs
        B, _, H, W = obj_logits.shape
        device = obj_logits.device

        # 1) objectness target map (all zeros + one positive at GT center)
        obj_t = torch.zeros((B, 1, H, W), device=device)

        # 2) box regression at GT center cell
        box_pred_map = torch.sigmoid(box_raw)  # (B,4,H,W) in [0,1]

        box_loss_sum = torch.tensor(0.0, device=device)
        num_pos = 0

        for b in range(B):
            if targets_norm[b, 0] < 0:
                continue

            x0, y0, x1, y1 = targets_norm[b]  # all in [0,1]
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)

            # map center to feature grid indices
            cx_i = int(torch.round(cx * (W - 1)).item())
            cy_i = int(torch.round(cy * (H - 1)).item())

            obj_t[b, 0, cy_i, cx_i] = 1.0

            pred_box = box_pred_map[b, :, cy_i, cx_i]  # (4,)
            box_loss_sum = box_loss_sum + F.smooth_l1_loss(pred_box, targets_norm[b], reduction="mean")
            num_pos += 1

        # BCE over ALL pixels -> learns background vs lesion, breaks the “constant logit” collapse
        # obj_loss = F.binary_cross_entropy_with_logits(obj_logits, obj_t)
        obj_loss = focal_loss_with_logits(obj_logits, obj_t, alpha=0.25, gamma=2.0)

        box_loss = box_loss_sum / max(1, num_pos)

        return self.obj_w * obj_loss + self.box_w * box_loss        


def giou_xyxy(pred, target, eps=1e-6):
    pred = _order_xyxy(pred)
    target = _order_xyxy(target)

    xA = torch.maximum(pred[:, 0], target[:, 0])
    yA = torch.maximum(pred[:, 1], target[:, 1])
    xB = torch.minimum(pred[:, 2], target[:, 2])
    yB = torch.minimum(pred[:, 3], target[:, 3])
    inter = (xB - xA).clamp(min=0) * (yB - yA).clamp(min=0)

    area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)

    union = area_p + area_t - inter
    iou = inter / (union + eps)

    xC1 = torch.minimum(pred[:, 0], target[:, 0])
    yC1 = torch.minimum(pred[:, 1], target[:, 1])
    xC2 = torch.maximum(pred[:, 2], target[:, 2])
    yC2 = torch.maximum(pred[:, 3], target[:, 3])
    area_c = (xC2 - xC1).clamp(min=0) * (yC2 - yC1).clamp(min=0)

    return iou - (area_c - union) / (area_c + eps)   

def gaussian_heatmap(B, H, W, cx, cy, sigma=2.0, device="cpu"):
    ys = torch.arange(H, device=device).view(1, H, 1).float()
    xs = torch.arange(W, device=device).view(1, 1, W).float()
    cx = cx.view(B, 1, 1).float()
    cy = cy.view(B, 1, 1).float()
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    return torch.exp(-dist2 / (2 * sigma * sigma))    

# --- Metric Calculations ---

def calculate_accuracy(y_true, y_pred_logits):
    y_pred = torch.argmax(y_pred_logits, dim=1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    return accuracy_score(y_true, y_pred)

def calculate_f1_score(y_true, y_pred_logits):
    y_pred = torch.argmax(y_pred_logits, dim=1).cpu().numpy()
    y_true = y_true.cpu().numpy()
    return f1_score(y_true, y_pred, average='macro', zero_division=0)

def calculate_dice_coefficient(y_true, y_pred_logits):
    y_pred_mask = torch.argmax(y_pred_logits, dim=1)
    num_classes = y_pred_logits.shape[1]
    y_true_one_hot = F.one_hot(y_true, num_classes=num_classes).permute(0, 3, 1, 2)
    y_pred_one_hot = F.one_hot(y_pred_mask, num_classes=num_classes).permute(0, 3, 1, 2)
    intersection = torch.sum(y_true_one_hot[:, 1:] * y_pred_one_hot[:, 1:])
    union = torch.sum(y_true_one_hot[:, 1:]) + torch.sum(y_pred_one_hot[:, 1:])
    dice = (2. * intersection + 1e-6) / (union + 1e-6)
    return dice.item()

def calculate_dice_coefficient_3d(y_true, y_pred_logits):
    num_classes = y_pred_logits.shape[1]
    y_pred = torch.argmax(y_pred_logits, dim=1, keepdim=True)
    y_true = y_true.unsqueeze(1).long()
    dice_metric = DiceMetric(
        include_background=False,
        reduction="mean",
        ignore_empty=True,
        num_classes=num_classes
    )
    dice_metric(y_pred=y_pred, y=y_true)
    return dice_metric.aggregate().item()

def calculate_mae(y_true, y_pred, image_size=(256, 256)):
    h, w = image_size
    y_true_px = y_true.cpu().numpy().copy()
    y_pred_px = y_pred.cpu().numpy().copy()
    y_true_px[:, 0::2] *= w; y_true_px[:, 1::2] *= h
    y_pred_px[:, 0::2] *= w; y_pred_px[:, 1::2] *= h
    return np.mean(np.abs(y_true_px - y_pred_px))

def fix_box(b):
    x1, y1, x2, y2 = b
    x1, x2 = (x1, x2) if x1 <= x2 else (x2, x1)
    y1, y2 = (y1, y2) if y1 <= y2 else (y2, y1)
    return np.array([x1, y1, x2, y2], dtype=np.float32)

def calculate_iou(y_true, y_pred):
    # print("y_true range:", y_true.min().item(), y_true.max().item())
    # print("y_pred range:", y_pred.min().item(), y_pred.max().item())
    y_true = y_true.cpu().numpy(); y_pred = y_pred.cpu().numpy()
    batch_ious = []
    for i in range(y_true.shape[0]):
        box_true = fix_box(y_true[i])
        box_pred = fix_box(y_pred[i])
        xA = max(box_true[0], box_pred[0]); yA = max(box_true[1], box_pred[1])
        xB = min(box_true[2], box_pred[2]); yB = min(box_true[3], box_pred[3])
        inter_area = max(0, xB - xA) * max(0, yB - yA)
        
        box_true_area = max(0.0, (box_true[2] - box_true[0])) * max(0.0, (box_true[3] - box_true[1]))
        box_pred_area = max(0.0, (box_pred[2] - box_pred[0])) * max(0.0, (box_pred[3] - box_pred[1]))

        union_area = box_true_area + box_pred_area - inter_area
        iou = inter_area / (union_area + 1e-6)
        batch_ious.append(iou)
    return np.mean(batch_ious)

def evaluate(model, val_loader, device):
    """
    Evaluation loop supporting multi-task batches.
    """
    model.eval()
    task_metrics = defaultdict(lambda: defaultdict(list))
    task_id_to_name = {cfg['task_id']: cfg['task_name'] for cfg in TASK_CONFIGURATIONS}
    
    with torch.no_grad():
        loop = tqdm(val_loader, desc="[Validation]")
        for batch in loop:
            images = batch['image'].to(device)
            labels = batch['label']
            task_ids = batch['task_id']

            unique_tasks_in_batch = set(task_ids)

            for task_id in unique_tasks_in_batch:
                task_indices = [i for i, t_id in enumerate(task_ids) if t_id == task_id]
                task_images = images[task_indices]
                
                # Extract and stack labels for the current task
                task_labels_list = [labels[i] for i in task_indices]
                task_labels = torch.stack(task_labels_list, 0)
                task_name = task_id_to_name[task_id]

                if task_name == 'segmentation_3d':
                    outputs = model(task_images)
                else:
                    outputs, _, _ = model(task_images, task_id=task_id)
                    # print("outputs shape:", outputs.shape)
                
                if task_name == 'classification':
                    task_metrics[task_id]['Accuracy'].append(calculate_accuracy(task_labels, outputs))
                    task_metrics[task_id]['F1-Score'].append(calculate_f1_score(task_labels, outputs))

                elif task_name == 'segmentation_3d':
                    task_metrics[task_id]['Dice'].append(
                        calculate_dice_coefficient_3d(task_labels.to(device), outputs)
                    )
                
                elif task_name == 'segmentation':
                    task_metrics[task_id]['Dice'].append(calculate_dice_coefficient(task_labels.to(device), outputs))
                    # print(outputs.shape, outputs.min(), outputs.max())
                    # print(task_labels.shape, task_labels.dtype, task_labels.unique()[:10])
                    # print(torch.argmax(outputs, dim=1).unique())
                
                elif task_name == 'Regression':
                    task_metrics[task_id]['MAE (pixels)'].append(calculate_mae(task_labels, outputs))
                    
                elif task_name == "detection":
                    B, _, H, W = outputs.shape
                
                    hm_logits = outputs[:, 0]
                    wh = outputs[:, 1:3]
                
                    heatmap = torch.sigmoid(hm_logits)
                
                    scores = heatmap.reshape(B, -1)
                    best_indices = torch.argmax(scores, dim=1)
                
                    best_h = best_indices // W
                    best_w = best_indices % W
                
                    final_boxes = torch.zeros((B, 4), device=device)
                
                    for i in range(B):
                        cx = best_w[i].float()
                        cy = best_h[i].float()
                
                        bw = wh[i, 0, best_h[i], best_w[i]]
                        bh = wh[i, 1, best_h[i], best_w[i]]
                
                        x1 = (cx - bw / 2) / W
                        y1 = (cy - bh / 2) / H
                        x2 = (cx + bw / 2) / W
                        y2 = (cy + bh / 2) / H
                
                        final_boxes[i] = torch.stack([x1, y1, x2, y2]).clamp(0, 1)
                        
                    final_boxes = final_boxes.clamp(0, 1)
                    task_labels = task_labels.clamp(0, 1)
                    
                    x1 = torch.minimum(final_boxes[:, 0], final_boxes[:, 2])
                    y1 = torch.minimum(final_boxes[:, 1], final_boxes[:, 3])
                    x2 = torch.maximum(final_boxes[:, 0], final_boxes[:, 2])
                    y2 = torch.maximum(final_boxes[:, 1], final_boxes[:, 3])
                    
                    final_boxes[:, 0] = x1
                    final_boxes[:, 1] = y1
                    final_boxes[:, 2] = x2
                    final_boxes[:, 3] = y2
                    task_metrics[task_id]["IoU"].append(calculate_iou(task_labels, final_boxes))                   

    results = []
    sorted_task_ids = sorted(list(task_id_to_name.keys()))
    for task_id in sorted_task_ids:
        if task_id in task_metrics:
            task_name = task_id_to_name[task_id]
            result_row = {'Task ID': task_id, 'Task Name': task_name}
            for metric_name, values in task_metrics[task_id].items():
                result_row[metric_name] = np.mean(values)
            results.append(result_row)
    return pd.DataFrame(results)