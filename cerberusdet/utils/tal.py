# Ultralytics YOLO 🚀, GPL-3.0 license

import torch
import torch.nn as nn
import torch.nn.functional as F

from .checks import check_version
from .metrics import bbox_iou

TORCH_1_10 = check_version(torch.__version__, '1.10.0')


def select_candidates_in_gts(xy_centers, gt_bboxes, eps=1e-9):
    """select the positive anchor center in gt

    Args:
        xy_centers (Tensor): shape(h*w, 4)
        gt_bboxes (Tensor): shape(b, n_boxes, 4)
    Return:
        (Tensor): shape(b, n_boxes, h*w)
        mask[b, i, j] = True
⇔ 第 b 张图中，第 i 个 GT 包含第 j 个 anchor center
    """
    n_anchors = xy_centers.shape[0]
    bs, n_boxes, _ = gt_bboxes.shape
    lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, 2)  # left-top, right-bottom
    bbox_deltas = torch.cat((xy_centers[None] - lt, rb - xy_centers[None]), dim=2).view(bs, n_boxes, n_anchors, -1)
    # return (bbox_deltas.min(3)[0] > eps).to(gt_bboxes.dtype)
    return bbox_deltas.amin(3).gt_(eps)


def select_highest_overlaps(mask_pos, overlaps, n_max_boxes):
    """if an anchor box is assigned to multiple gts,
        the one with the highest iou will be selected.

    Args:
        mask_pos (Tensor): shape(b, n_max_boxes, h*w)
        overlaps (Tensor): shape(b, n_max_boxes, h*w)
    Return:
        target_gt_idx (Tensor): shape(b, h*w)
        fg_mask (Tensor): shape(b, h*w)
        mask_pos (Tensor): shape(b, n_max_boxes, h*w)
    """
    # (b, n_max_boxes, h*w) -> (b, h*w)
    fg_mask = mask_pos.sum(-2)
    if fg_mask.max() > 1:  # one anchor is assigned to multiple gt_bboxes
        mask_multi_gts = (fg_mask.unsqueeze(1) > 1).repeat([1, n_max_boxes, 1])  # (b, n_max_boxes, h*w)
        max_overlaps_idx = overlaps.argmax(1)  # (b, h*w)
        is_max_overlaps = F.one_hot(max_overlaps_idx, n_max_boxes)  # (b, h*w, n_max_boxes)
        is_max_overlaps = is_max_overlaps.permute(0, 2, 1).to(overlaps.dtype)  # (b, n_max_boxes, h*w)
        mask_pos = torch.where(mask_multi_gts, is_max_overlaps, mask_pos)  # (b, n_max_boxes, h*w)
        fg_mask = mask_pos.sum(-2)
    # find each grid serve which gt(index)
    target_gt_idx = mask_pos.argmax(-2)  # (b, h*w)
    return target_gt_idx, fg_mask, mask_pos


class TaskAlignedAssigner(nn.Module):

    def __init__(self, topk=13, num_classes=80, alpha=1.0, beta=6.0, eps=1e-9):
        super().__init__()
        self.topk = topk
        self.num_classes = num_classes
        self.bg_idx = num_classes
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """This code referenced to
           https://github.com/Nioolek/PPYOLOE_pytorch/blob/master/ppyoloe/assigner/tal_assigner.py

        Args:
            pd_scores (Tensor): shape(bs, num_total_anchors, num_classes)
            pd_bboxes (Tensor): shape(bs, num_total_anchors, 4)
            anc_points (Tensor): shape(num_total_anchors, 2)
            gt_labels (Tensor): shape(bs, n_max_boxes, 1)
            gt_bboxes (Tensor): shape(bs, n_max_boxes, 4)
            mask_gt (Tensor): shape(bs, n_max_boxes, 1)
        Returns:
            target_labels (Tensor): shape(bs, num_total_anchors)
            target_bboxes (Tensor): shape(bs, num_total_anchors, 4)
            target_scores (Tensor): shape(bs, num_total_anchors, num_classes)
            fg_mask (Tensor): shape(bs, num_total_anchors)
        """
        self.bs = pd_scores.size(0)
        self.n_max_boxes = gt_bboxes.size(1)

        # 如果完全没有目标
        if self.n_max_boxes == 0:
            device = gt_bboxes.device
            return (torch.full_like(pd_scores[..., 0], self.bg_idx).to(device), torch.zeros_like(pd_bboxes).to(device),
                    torch.zeros_like(pd_scores).to(device), torch.zeros_like(pd_scores[..., 0], dtype=torch.bool).to(device),
                    torch.zeros_like(pd_scores[..., 0]).to(device))

        # mask_pos: 满足“在 GT 框内部”且在“Top-K 候选名单”中的初始正样本掩码
        # align_metric: 对齐得分（结合了分类分数和预测 IoU 的综合分数 $t = s^{\alpha} \times u^{\beta}$）
        # overlaps: 预测框与真实框的重叠度（IoU）
        mask_pos, align_metric, overlaps = self.get_pos_mask(pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points,
                                                             mask_gt)

        # 检查如果一个网格点同时匹配了多个 GT，它会根据 IoU (overlaps) 把它唯一分配给最匹配的那个 GT
        # target_gt_idx: 每个网格点最终匹配的那个 GT 框的索引
        # fg_mask: 全局前景掩码（1 表示该点负责预测物体，0 表示是背景）
        # mask_pos: 冲突解决后，去重净化的正样本掩码
        target_gt_idx, fg_mask, mask_pos = select_highest_overlaps(mask_pos, overlaps, self.n_max_boxes)

        # 根据上面算好的索引 target_gt_idx，把真实的类别（Cat/Dog）、真实的坐标（[x,y,w,h]）一一映射提取出来，组装成和 pd_bboxes 形状对齐的 Target 张量
        target_labels, target_bboxes, target_scores = self.get_targets(gt_labels, gt_bboxes, target_gt_idx, fg_mask)

        # normalize
        align_metric *= mask_pos
        # 针对每一个 GT 框，找到被分配给它的所有正样本网格点中最高的对齐得分
        pos_align_metrics = align_metric.amax(axis=-1, keepdim=True)  # b, max_num_obj
        # 针对每一个 GT 框，找到被分配给它的所有正样本网格点中最高的IoU
        pos_overlaps = (overlaps * mask_pos).amax(axis=-1, keepdim=True)  # b, max_num_obj
        # 让这个 GT 框得分最高的那个网格点的分数值，严格等于这个框内最高的 IoU。其他点的得分按比例缩小
        norm_align_metric = (align_metric * pos_overlaps / (pos_align_metrics + self.eps)).amax(-2).unsqueeze(-1)
        # 得到软标签得分
        target_scores = target_scores * norm_align_metric

        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        # get anchor_align metric, (b, max_num_obj, h*w)
        # 计算匹配质量，align_metrics包含每个GT与anchor的质量，和每个GT与每个anchor的Iou
        align_metric, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes)
        # get in_gts mask, (b, max_num_obj, h*w)
        # 几何过滤，anchor必须在GT内
        mask_in_gts = select_candidates_in_gts(anc_points, gt_bboxes)
        # get topk_metric mask, (b, max_num_obj, h*w)
        mask_topk = self.select_topk_candidates(align_metric * mask_in_gts,
                                                topk_mask=mask_gt.repeat([1, 1, self.topk]).bool())
        # merge all mask to a final mask, (b, max_num_obj, h*w)
        # 融合三重约束（TOP-K, 在GT内, GT有效）
        mask_pos = mask_topk * mask_in_gts * mask_gt

        return mask_pos, align_metric, overlaps

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes):
        ind = torch.zeros([2, self.bs, self.n_max_boxes], dtype=torch.long)  # 2, b, max_num_obj
        ind[0] = torch.arange(end=self.bs).view(-1, 1).repeat(1, self.n_max_boxes)  # b, max_num_obj
        ind[1] = gt_labels.long().squeeze(-1)  # b, max_num_obj
        # get the scores of each grid for each gt cls
        # 取出所有anchor对于每个类别的预测概率
        bbox_scores = pd_scores[ind[0], :, ind[1]]  # b, max_num_obj, h*w

        # 计算每个GT与每个anchor的IoU
        overlaps = bbox_iou(gt_bboxes.unsqueeze(2), pd_bboxes.unsqueeze(1), xywh=False, CIoU=True).squeeze(3).clamp(0)
        # 基于这个公式合并预测分数与IoU两个维度的数据
        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        return align_metric, overlaps

    def select_topk_candidates(self, metrics, largest=True, topk_mask=None):
        """
        Args:
            metrics: (b, max_num_obj, h*w).
            topk_mask: (b, max_num_obj, topk) or None
        return:
            is_in_topk[b, i, j] = 1
⇔ anchor j 是 GT i 的 Top-K 候选
        """

        num_anchors = metrics.shape[-1]  # h*w
        # (b, max_num_obj, topk)
        topk_metrics, topk_idxs = torch.topk(metrics, self.topk, dim=-1, largest=largest)
        if topk_mask is None:
            topk_mask = (topk_metrics.max(-1, keepdim=True) > self.eps).tile([1, 1, self.topk])
        # (b, max_num_obj, topk)
        topk_idxs = torch.where(topk_mask, topk_idxs, 0)
        # (b, max_num_obj, topk, h*w) -> (b, max_num_obj, h*w)
        is_in_topk = F.one_hot(topk_idxs, num_anchors).sum(-2)
        # filter invalid bboxes
        is_in_topk = torch.where(is_in_topk > 1, 0, is_in_topk)
        return is_in_topk.to(metrics.dtype)

    def get_targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask):
        """
        Args:
            gt_labels: (b, max_num_obj, 1)
            gt_bboxes: (b, max_num_obj, 4)
            target_gt_idx: (b, h*w), 每个anchor匹配到的正样本索引
            fg_mask: (b, h*w), 是否是正样本, 既这个anchor是否被匹配
        """

        # assigned target labels, (b, 1)
        batch_ind = torch.arange(end=self.bs, dtype=torch.int64, device=gt_labels.device)[..., None]
        target_gt_idx = target_gt_idx + batch_ind * self.n_max_boxes  # (b, h*w)
        target_labels = gt_labels.long().flatten()[target_gt_idx]  # (b, h*w)

        # assigned target boxes, (b, max_num_obj, 4) -> (b, h*w)
        target_bboxes = gt_bboxes.view(-1, 4)[target_gt_idx]

        # assigned target scores
        target_labels.clamp(0)
        target_scores = F.one_hot(target_labels, self.num_classes)  # (b, h*w, 80)
        fg_scores_mask = fg_mask[:, :, None].repeat(1, 1, self.num_classes)  # (b, h*w, nc)
        target_scores = torch.where(fg_scores_mask > 0, target_scores, 0)

        return target_labels, target_bboxes, target_scores


def make_anchors(feats, strides, grid_cell_offset=0.5):
    """Generate anchors from features."""
    anchor_points, stride_tensor = [], []
    assert feats is not None
    dtype, device = feats[0].dtype, feats[0].device
    for i, stride in enumerate(strides):
        _, _, h, w = feats[i].shape
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset  # shift x
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset  # shift y
        sy, sx = torch.meshgrid(sy, sx, indexing='ij') if TORCH_1_10 else torch.meshgrid(sy, sx)
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    """Transform distance(ltrb) to box(xywh or xyxy)."""
    lt, rb = torch.split(distance, 2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)  # xywh bbox
    return torch.cat((x1y1, x2y2), dim)  # xyxy bbox


def bbox2dist(anchor_points, bbox, reg_max):
    """Transform bbox(xyxy) to dist(ltrb)."""
    x1y1, x2y2 = torch.split(bbox, 2, -1)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), -1).clamp(0, reg_max - 0.01)  # dist (lt, rb)


class ProbTaskAlignedAssigner(TaskAlignedAssigner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, gt_probs=None):
        if gt_probs is None:
            gt_probs = torch.ones_like(gt_labels, dtype=pd_scores.dtype)

        self.bs = pd_scores.size(0)
        self.n_max_boxes = gt_bboxes.size(1)

        # 如果完全没有目标
        if self.n_max_boxes == 0:
            device = gt_bboxes.device
            return (torch.full_like(pd_scores[..., 0], self.bg_idx).to(device), torch.zeros_like(pd_bboxes).to(device),
                    torch.zeros_like(pd_scores).to(device), torch.zeros_like(pd_scores[..., 0], dtype=torch.bool).to(device),
                    torch.zeros_like(pd_scores[..., 0]).to(device))

        # mask_pos: 满足“在 GT 框内部”且在“Top-K 候选名单”中的初始正样本掩码
        # align_metric: 对齐得分（结合了分类分数和预测 IoU 的综合分数 $t = s^{\alpha} \times u^{\beta}$）
        # overlaps: 预测框与真实框的重叠度（IoU）
        mask_pos, align_metric, overlaps = self.get_pos_mask(pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points,
                                                             mask_gt)

        # ----------------【修改 2：冲突解决阶段引入权重】----------------
        # overlaps 的 shape 通常是 (bs, n_max_boxes, num_total_anchors)
        # 将 gt_probs (bs, n_max_boxes, 1) 乘到 overlaps 上。
        # 作用：如果一个网格点同时被 GT(prob=1) 和 伪标签(prob=0.5) 覆盖，
        # GT 的加权 overlap 会远大于伪标签，从而在 select_highest_overlaps 中被优先选中。
        weighted_overlaps = overlaps * gt_probs

        # 检查如果一个网格点同时匹配了多个 GT，它会根据 IoU (overlaps) 把它唯一分配给最匹配的那个 GT
        # target_gt_idx: 每个网格点最终匹配的那个 GT 框的索引
        # fg_mask: 全局前景掩码（1 表示该点负责预测物体，0 表示是背景）
        # mask_pos: 冲突解决后，去重净化的正样本掩码
        target_gt_idx, fg_mask, mask_pos = select_highest_overlaps(mask_pos, weighted_overlaps, self.n_max_boxes)

        # 根据上面算好的索引 target_gt_idx，把真实的类别（Cat/Dog）、真实的坐标（[x,y,w,h]）一一映射提取出来，组装成和 pd_bboxes 形状对齐的 Target 张量
        target_labels, target_bboxes, target_scores = self.get_targets(gt_labels, gt_bboxes, target_gt_idx, fg_mask)

        # ----------------【修改 3：提取目标对应的 prob 并衰减 Soft Label】----------------
        # 根据 target_gt_idx，把每个网格点分配到的那个框的 prob 给提取出来
        # gt_probs shape: (bs, n_max_boxes, 1) -> (bs, n_max_boxes)
        batch_ind = torch.arange(self.bs, dtype=torch.int64, device=gt_probs.device).unsqueeze(-1)
        # target_probs shape: (bs, num_total_anchors, 1)
        target_probs = gt_probs.squeeze(-1)[batch_ind, target_gt_idx].unsqueeze(-1)

        # normalize
        align_metric *= mask_pos
        # 针对每一个 GT 框，找到被分配给它的所有正样本网格点中最高的对齐得分
        pos_align_metrics = align_metric.amax(axis=-1, keepdim=True)  # b, max_num_obj
        # 针对每一个 GT 框，找到被分配给它的所有正样本网格点中最高的IoU
        pos_overlaps = (overlaps * mask_pos).amax(axis=-1, keepdim=True)  # b, max_num_obj
        # 让这个 GT 框得分最高的那个网格点的分数值，严格等于这个框内最高的 IoU。其他点的得分按比例缩小
        norm_align_metric = (align_metric * pos_overlaps / (pos_align_metrics + self.eps)).amax(-2).unsqueeze(-1)

        # 核心：将提取出的 target_probs 乘到最终的 target_scores 上！
        # 作用：对于 GT，target_probs 是 1，行为不变。
        # 对于伪标签，哪怕模型预测得再完美，BCE 的目标标签上限也只有其 prob (如 0.6)。
        # 这有效防止了模型对不确定的伪标签产生过拟合。
        target_scores = target_scores * norm_align_metric * target_probs

        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx


class StableProbTaskAlignedAssigner(TaskAlignedAssigner):
    def __init__(self, *args, prob_gamma=0.5, **kwargs):
        """
        prob_gamma:
            控制 gt_probs 对 align_metric 的影响强度
            0     -> 不影响（退化回原始TAL）
            1     -> 完全线性影响
            推荐: 0.3 ~ 0.7
        """
        super().__init__(*args, **kwargs)
        self.prob_gamma = prob_gamma

    @torch.no_grad()
    def forward(
        self,
        pd_scores,
        pd_bboxes,
        anc_points,
        gt_labels,
        gt_bboxes,
        mask_gt,
        gt_probs=None
    ):
        if gt_probs is None:
            gt_probs = torch.ones_like(gt_labels, dtype=pd_scores.dtype)

        self.bs = pd_scores.size(0)
        self.n_max_boxes = gt_bboxes.size(1)

        # ---------------------------
        # no GT case
        # ---------------------------
        if self.n_max_boxes == 0:
            device = gt_bboxes.device
            return (
                torch.full_like(pd_scores[..., 0], self.bg_idx).to(device),
                torch.zeros_like(pd_bboxes).to(device),
                torch.zeros_like(pd_scores).to(device),
                torch.zeros_like(pd_scores[..., 0], dtype=torch.bool).to(device),
                torch.zeros_like(pd_scores[..., 0]).to(device),
            )

        # ============================================================
        # 1. Candidate selection (Top-K) —— 引入 prob（核心改动）
        # ============================================================
        mask_pos, align_metric, overlaps = self.get_pos_mask(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt
        )

        # 👉 在 Top-K 之后但 conflict 之前，对 align_metric 注入 prob
        # 使用 gamma 控制强度，避免过强抑制
        if self.prob_gamma > 0:
            prob_weight = gt_probs.clamp(min=1e-3).pow(self.prob_gamma)    # (bs, n_max_boxes, 1)
            align_metric = align_metric * prob_weight

        # ============================================================
        # 2. Conflict resolution —— GT 优先
        # ============================================================
        # 使用加权 overlaps 做 ranking，但不污染 IoU 本身
        # 这里采用 soft margin，避免 pseudo 抢 GT
        ranking_metric = overlaps * (0.5 + 0.5 * gt_probs)

        target_gt_idx, fg_mask, mask_pos = select_highest_overlaps(
            mask_pos, ranking_metric, self.n_max_boxes
        )

        # ============================================================
        # 3. Build targets
        # ============================================================
        target_labels, target_bboxes, target_scores = self.get_targets(
            gt_labels, gt_bboxes, target_gt_idx, fg_mask
        )

        # ============================================================
        # 4. Gather target_probs（每个 anchor 对应的 GT 权重）
        # ============================================================
        batch_ind = torch.arange(self.bs, dtype=torch.int64, device=gt_probs.device).unsqueeze(-1)
        target_probs = gt_probs.squeeze(-1)[batch_ind, target_gt_idx].unsqueeze(-1)    # (bs, N, 1)

        # ============================================================
        # 5. TAL normalization（稳定版）
        # ============================================================
        align_metric = align_metric * mask_pos

        pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)    # (bs, n_max_boxes, 1)
        pos_overlaps = (overlaps * mask_pos).amax(dim=-1, keepdim=True)

        norm_align_metric = (
            align_metric * pos_overlaps / (pos_align_metrics + self.eps)
        ).amax(dim=-2).unsqueeze(-1)    # (bs, N, 1)

        # ============================================================
        # 6. Final target_scores（只乘一次 prob）
        # ============================================================
        # ❗关键：只在这里引入 target_probs，避免重复作用
        target_scores = target_scores * norm_align_metric * target_probs

        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx
