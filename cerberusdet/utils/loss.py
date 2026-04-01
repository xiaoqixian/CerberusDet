# Loss functions

import torch
import torch.nn as nn
import torch.nn.functional as F
from cerberusdet.utils.general import xywh2xyxy
from cerberusdet.utils.metrics import bbox_iou
from cerberusdet.utils.tal import TaskAlignedAssigner, bbox2dist, dist2bbox, make_anchors
from cerberusdet.utils.torch_utils import get_hyperparameter


class BboxLoss(nn.Module):
    def __init__(self, reg_max, use_dfl=False):
        super().__init__()
        self.reg_max = reg_max
        self.use_dfl = use_dfl

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        # IoU loss
        weight = torch.masked_select(target_scores.sum(-1), fg_mask).unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.use_dfl:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.reg_max)
            loss_dfl = self._df_loss(pred_dist[fg_mask].view(-1, self.reg_max + 1), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl

    @staticmethod
    def _df_loss(pred_dist, target):
        # Return sum of left and right DFL losses
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


# Criterion class for computing training losses
class Loss:
    def __init__(self, model, task_ids):  # model must be de-paralleled

        device = next(model.parameters()).device  # get model device
        h = model.hyp  # hyperparameters

        self.device = device

        self.stride, self.reg_max = None, None
        self.bce = {}
        self.nc, self.no = {}, {}
        self.assigner = {}
        self.loss_weights = {}

        for task_idx, task in enumerate(task_ids):
            self.bce[task] = nn.BCEWithLogitsLoss(reduction="none")

            box_w = get_hyperparameter(h, "box", task_idx, task)
            dfl_w = get_hyperparameter(h, "dfl", task_idx, task)
            cls_w = get_hyperparameter(h, "cls", task_idx, task)
            self.loss_weights[task] = dict(box=box_w, dfl=dfl_w, cls=cls_w)

        if hasattr(model, "heads"):  # CerberNet
            for task_name, _ in model.heads.items():
                head = model.get_head(task_name)
                self.nc[task_name] = head.nc
                self.no[task_name] = head.no

                if self.reg_max is None:
                    self.reg_max = head.reg_max
                else:
                    assert self.reg_max == head.reg_max

                if self.stride is None:
                    self.stride = head.stride
                else:
                    assert torch.equal(self.stride, head.stride)

                self.assigner[task_name] = TaskAlignedAssigner(
                    topk=10,
                    num_classes=head.nc,
                    alpha=0.5,
                    beta=6.0
                )

        else:
            m = model.model[-1]  # Detect() module
            task = task_ids[0]
            self.stride = m.stride  # model strides
            self.nc[task] = m.nc  # number of classes
            self.no[task] = m.no
            self.reg_max = m.reg_max
            self.assigner[task] = TaskAlignedAssigner(
                topk=10,
                num_classes=m.nc,
                alpha=0.5,
                beta=6.0,
            )

        self.use_dfl = self.reg_max > 1
        self.bbox_loss = BboxLoss(self.reg_max - 1, use_dfl=self.use_dfl).to(device)
        self.proj = torch.arange(self.reg_max, dtype=torch.float, device=device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """
        将一个包含所有图像目标的扁平化标注列表，
        重新排列并填充为一个固定形状的 Batch 张量（形状为 [Batch, Max_Objects, 6]），
        同时将坐标从归一化的 xywh 还原并转换为像素级的 xyxy 格式。
        """
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            for j in range(batch_size):
                matches = i == j
                n = matches.sum()
                if n:
                    out[j, :n] = targets[matches, 1:]
            out[..., 2:6] = xywh2xyxy(out[..., 2:6].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points, pred_dist):
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))

        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, preds, batch, task):
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl, total
        feats = preds[1] if isinstance(preds, tuple) else preds
        dtype = feats[0].dtype
        batch_size = feats[0].shape[0]

        pred_distri, pred_scores = torch.cat([xi.view(batch_size, self.no[task], -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc[task]), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # targets
        targets = torch.cat(
            (batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["prob"].view(-1, 1), batch["bboxes"]), 1
        )
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, _, gt_bboxes = targets.split((1, 1, 4), 2)  # cls, prob, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        # pboxes
        # 将网络输出的预测结果还原成实际的边界框坐标
        # GFL 输出的是边界框中心点到边界的距离分布，通过bbox_decode解码到xyxy形式
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        # pred_scores.sigmoid(): 计算的类别得分，并经过sigmoid激活
        # pred_bboxes * stride_tensor: 乘以stride，将预测框恢复到原图分辨率大小
        # 返回值：
        #   target_bboxes: 每个正样本匹配到的真实框目标
        #   target_scores: 每个正样本匹配到的类别得分
        #   fg_mask: 前景掩码，标记预测框中哪些被选为了正样本
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner[task](
            pred_scores.detach().sigmoid(), (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)

        target_scores_sum = max(target_scores.sum(), 1)

        # cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce[task](pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # bbox loss
        # loss[2] 表示DFL损失，表示对于预测框的置信度
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                              target_scores_sum, fg_mask)

        loss[0] *= self.loss_weights[task]["box"]  # box gain
        loss[1] *= self.loss_weights[task]["cls"]  # cls gain
        loss[2] *= self.loss_weights[task]["dfl"]  # dfl gain
        loss[3] = loss.sum()

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl, total)


class SideMaskLoss(Loss):
    def __init__(self, model, task_ids):
        super().__init__(model, task_ids)
        self.model = model
        self.task_id_range = model.task_id_range

    def decode_side_head(self, side_pred, anchor_points):
        """
        解码旁检测头的输出，将原始特征张量转换为预测框和置信度。
        
        参数:
            side_pred: 旁检测头的输出特征，格式与主头的 preds[1] 相同 (list of tensors)
            anchor_points: 预先生成的 anchor 网格点位置
        返回:
            side_bboxes: 解码后的边界框坐标 [batch_size, num_anchors, 4] (xyxy格式)
            side_scores: 经过 Sigmoid 激活的置信度分数 [batch_size, num_anchors, num_classes]
        """
        batch_size = side_pred[0].shape[0]
        # 获取旁检测头每个 anchor 的输出通道数 (通常是 4 * reg_max + num_classes)
        side_no = side_pred[0].shape[1] 
        # 动态推断旁检测头的类别数 (减去回归所需的通道数)
        side_nc = side_no - self.reg_max * 4 

        # 1. 拼接并拆解特征：将回归分布(distri)和分类分数(scores)分开
        pred_distri, pred_scores = torch.cat(
            [xi.view(batch_size, side_no, -1) for xi in side_pred], 2
        ).split((self.reg_max * 4, side_nc), 1)

        # 2. 调整维度顺序 (B, C, N) -> (B, N, C)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        # 3. 将 DFL (Distribution Focal Loss) 的距离分布解码为 xyxy 坐标
        # 注意：这里解码出来的框是相对于特征图尺度的，需要乘以 stride 才能还原到原图大小
        # 但在计算 ignore_mask 时，只要主头预测框和旁头预测框在同一个尺度空间比较即可，
        # 所以通常不需要在这里乘 stride_tensor
        side_bboxes = self.bbox_decode(anchor_points, pred_distri)

        # 4. 对分类得分进行 Sigmoid 激活，使其变成 0~1 之间的概率值，方便后续按阈值过滤
        side_scores = pred_scores.sigmoid()

        return side_bboxes, side_scores

    def __call__(self, preds, batch, task, side_out=None):
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl, total
        feats = preds[1] if isinstance(preds, tuple) else preds
        dtype = feats[0].dtype
        batch_size = feats[0].shape[0]

        nc = self.model.main_head.nc
        no = self.model.main_head.no
        try:
            pred_distri, pred_scores = torch.cat([xi.view(batch_size, no, -1) for xi in feats], 2).split(
                (self.reg_max * 4, nc), 1
            )
        except RuntimeError: breakpoint()

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        adjust_cls = batch["cls"].view(-1, 1)
        # adjust_cls = batch["cls"].view(-1, 1)
        # targets
        targets = torch.cat(
            (batch["batch_idx"].view(-1, 1), adjust_cls, batch["prob"].view(-1, 1), batch["bboxes"]), 1
        )
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, _, gt_bboxes = targets.split((1, 1, 4), 2)  # cls, prob, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        # pboxes
        # 将网络输出的预测结果还原成实际的边界框坐标
        # GFL 输出的是边界框中心点到边界的距离分布，通过bbox_decode解码到xyxy形式
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        # pred_scores.sigmoid(): 计算的类别得分，并经过sigmoid激活
        # pred_bboxes * stride_tensor: 乘以stride，将预测框恢复到原图分辨率大小
        # 返回值：
        #   target_bboxes: 每个正样本匹配到的真实框目标
        #   target_scores: 每个正样本匹配到的类别得分
        #   fg_mask: 前景掩码，标记预测框中哪些被选为了正样本
        lc, rc = self.model.task_id_range[task]
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner[task](
            pred_scores[:,:,lc:rc].detach().sigmoid(), (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)

        new_score_shape = (target_scores.shape[0], target_scores.shape[1], nc)
        new_target_scores = torch.zeros(new_score_shape, dtype=target_scores.dtype).to(target_scores.device)
        new_target_scores[:, :, lc:rc] = target_scores

        ignore_mask = torch.zeros_like(fg_mask, dtype=torch.bool) # (batch, num_anchors)
        
        if side_out is not None:
            # 这里的 side_out 是一个 list，包含各个旁检测头的输出
            # 假设每个 side_out_item 的格式与主头预测 feats 类似
            for side_pred in side_out:
                # 简单解析旁检测头的 bbox 和 score (这里需要根据你旁检测头的具体输出格式解析)
                # 建议在旁检测头内部封装一个简易的解码逻辑，返回 [B, N, 4] 的 xyxy 框和 [B, N, 1] 的置信度
                _, side_scores = self.decode_side_head(side_pred, anchor_points)
                
                # 设置一个较高的置信度阈值，防止误屏蔽真正的背景
                side_conf_thresh = 0.7 
                side_fg_mask = side_scores.max(-1)[0] > side_conf_thresh # (B, N)
                
                # 只有当旁头认为是前景，且主头没有将其分配为当前类的 GT 时，才标记为忽略
                # 优先级：GT 正样本 > 旁头忽略区域 > 背景
                try:
                    ignore_mask |= (side_fg_mask & ~fg_mask)
                except TypeError: breakpoint()

        target_scores_sum = max(target_scores.sum(), 1)

        # cls loss
        loss_cls = self.bce[task](pred_scores, new_target_scores.to(dtype))
        loss_cls = loss_cls * (~ignore_mask.unsqueeze(-1))
        loss[1] = loss_cls.sum() / target_scores_sum  # BCE

        # bbox loss
        # loss[2] 表示DFL损失，表示对于预测框的置信度
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                              target_scores_sum, fg_mask)

        loss[0] *= self.loss_weights[task]["box"]  # box gain
        loss[1] *= self.loss_weights[task]["cls"]  # cls gain
        loss[2] *= self.loss_weights[task]["dfl"]  # dfl gain
        loss[3] = loss.sum()

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl, total)
