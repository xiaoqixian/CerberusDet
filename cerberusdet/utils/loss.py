# Loss functions

import torch
import torch.nn as nn
import torch.nn.functional as F
from cerberusdet.models.kerb import KerbDet
from cerberusdet.utils.general import xywh2xyxy
from cerberusdet.utils.metrics import bbox_iou
from cerberusdet.utils.tal import ProbTaskAlignedAssigner, StableProbTaskAlignedAssigner, TaskAlignedAssigner, bbox2dist, dist2bbox, make_anchors
from cerberusdet.utils.torch_utils import get_hyperparameter
from torchvision import ops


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
        assert isinstance(model, KerbDet)
        super().__init__(model, task_ids)
        self.model = model
        self.task_id_range = model.task_id_range
        self.main_assigner = StableProbTaskAlignedAssigner(
            topk=10,
            num_classes=model.main_head.nc,
            alpha=0.5,
            beta=6.0
        )
        self.main_bce = nn.BCEWithLogitsLoss(reduction="none")

    def decode_side_head(self, side_pred, anchor_points, stride_tensor=None):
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

        if stride_tensor is None:
            return side_bboxes, side_scores
        else:
            return side_bboxes * stride_tensor, side_scores

    def __call__(self, preds, batch, task, side_out=None):
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl, total
        feats = preds[1] if isinstance(preds, tuple) else preds
        dtype = feats[0].dtype
        batch_size = feats[0].shape[0]

        cls_offset = self.model.task_id_range[task][0]
        nc = self.model.main_head.nc
        no = self.model.main_head.no
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # process GT
        adjust_cls = batch["cls"].view(-1, 1) + cls_offset
        # targets
        targets = torch.cat(
            (batch["batch_idx"].view(-1, 1), adjust_cls, batch["prob"].view(-1, 1), batch["bboxes"]), 1
        )
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_probs, gt_bboxes = targets.split((1, 1, 4), 2)  # cls, prob, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0).bool()

        pred_distri, pred_scores = torch.cat([xi.view(batch_size, no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        
        # pboxes: 将网络输出的预测结果还原成实际的边界框坐标
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        # 1. 正常的 TAL 正负样本分配 (不再混入伪标签GT)
        _, target_bboxes, target_scores, fg_mask, _ = self.main_assigner(
            pred_scores.detach().sigmoid(), (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt, gt_probs=gt_probs)


        # 2. 新逻辑：利用旁检测头修正纯背景 Anchor 的 target_scores
        side_conf = torch.zeros_like(fg_mask, dtype=pred_scores.dtype)
        if side_out is not None:
            for tid, side_pred in side_out.items():
                _, side_scores = self.decode_side_head(side_pred, anchor_points, stride_tensor)
                
                s_scores = side_scores.detach()  # (batch_size, h*w, nc)

                max_scores, _ = torch.max(s_scores, dim=-1)
                side_conf = torch.max(side_conf, max_scores)

                # draw side_conf heatmap
                if True:
                    cls_offset = self.task_id_range[tid][0]
                    pad = []
                    if cls_offset > 0:
                        pad.append(torch.zeros((1,8400,cls_offset), dtype=s_scores.dtype, device=s_scores.device))
                    pad.append(s_scores)
                    rend = self.task_id_range[tid][1]
                    if rend < 5:
                        pad.append(torch.zeros((1,8400,6-rend), dtype=s_scores.dtype, device=s_scores.device))

                    tscores = torch.cat(pad, dim=-1)
                    visualize_multi_level_response(cv2.cvtColor((batch["img"][0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8').copy(), cv2.COLOR_BGR2RGB), anchor_points * stride_tensor, tscores[0], tid=tid)


        # side_conf = torch.where(side_conf > 0.3, side_conf, torch.zeros_like(side_conf))
        target_scores_sum = max(target_scores.sum(), 1)

        neg_mask = (~fg_mask).float()
        neg_weight = 1 - side_conf
        # cls loss
        loss_cls = self.main_bce(pred_scores, target_scores.to(dtype))
        loss_cls = loss_cls * (1 - neg_mask.unsqueeze(-1) + neg_mask.unsqueeze(-1) * neg_weight.unsqueeze(-1))
        loss[1] = loss_cls.sum() / target_scores_sum  # BCE

        # visualize_multi_level_response(cv2.cvtColor((batch["img"][0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8').copy(), cv2.COLOR_BGR2RGB), anchor_points * stride_tensor, target_scores[0])
        # exit(0)
        # bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                              target_scores_sum, fg_mask)

        loss[0] *= self.loss_weights[task]["box"]  # box gain
        loss[1] *= self.loss_weights[task]["cls"]  # cls gain
        loss[2] *= self.loss_weights[task]["dfl"]  # dfl gain
        loss[3] = loss.sum()

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl, total)

    def __call__2(self, preds, batch, task, side_out=None):
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl, total
        feats = preds[1] if isinstance(preds, tuple) else preds
        dtype = feats[0].dtype
        batch_size = feats[0].shape[0]

        cls_offset = self.model.task_id_range[task][0]
        nc = self.model.main_head.nc
        no = self.model.main_head.no
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # process GT
        adjust_cls = batch["cls"].view(-1, 1) + cls_offset
        # adjust_cls = batch["cls"].view(-1, 1)
        # targets
        targets = torch.cat(
            (batch["batch_idx"].view(-1, 1), adjust_cls, batch["prob"].view(-1, 1), batch["bboxes"]), 1
        )
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_probs, gt_bboxes = targets.split((1, 1, 4), 2)  # cls, prob, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0).bool()

        if side_out is not None:
            # 伪标签超参数 (建议将其移到模型初始化参数或配置文件中)
            pseudo_conf_thresh = 0.25  # 置信度阈值：低于该分数的预测框直接丢弃
            pseudo_iou_thresh = 0.60   # NMS 阈值：去除重叠冗余框

            new_gt_labels_list = []
            new_gt_probs_list = []
            new_gt_bboxes_list = []

            # 因为每张图片筛选出的伪标签数量不同，必须逐图片(Batch)处理
            for b in range(batch_size):
                # 1. 提取当前图片真实有效的 GT (剔除 Padding 的全零行)
                valid_gt_mask = mask_gt[b, :, 0]
                curr_labels = gt_labels[b, valid_gt_mask]  # (num_real_gt, 1)
                curr_probs = gt_probs[b, valid_gt_mask]    # (num_real_gt, 1)
                curr_bboxes = gt_bboxes[b, valid_gt_mask]  # (num_real_gt, 4)

                pseudo_labels_b = []
                pseudo_probs_b = []
                pseudo_bboxes_b = []

                for side_tid, side_pred in side_out.items():
                    # 获取解码后的边框和分数
                    side_bboxes, side_scores = self.decode_side_head(side_pred, anchor_points, stride_tensor)
                    
                    # 极其关键的一步：必须 detach()！
                    # 伪标签只能作为静态目标，绝不能让主头的梯度顺着伪标签流回辅助头，否则会导致训练崩溃
                    s_scores = side_scores[b].detach()  # (8400, nc)
                    s_bboxes = side_bboxes[b].detach()  # (8400, 4)

                    # 获取每个 Anchor 最自信的类别和分数
                    max_scores, class_indices = torch.max(s_scores, dim=-1)

                    # 置信度初筛
                    valid_mask = max_scores > pseudo_conf_thresh
                    p_scores = max_scores[valid_mask]
                    p_classes = class_indices[valid_mask].to(curr_labels.dtype)
                    p_bboxes = s_bboxes[valid_mask]

                    # NMS 去重 (如果该头上没有框超过阈值，直接跳过)
                    if p_bboxes.shape[0] > 0:
                        keep_idx = ops.nms(p_bboxes, p_scores, pseudo_iou_thresh)
                        
                        # 格式化张量并存入列表
                        # ⚠️注意：如果你的辅助头类别索引需要偏移，需在这里加上 cls_offset
                        p_classes[keep_idx] += self.model.task_id_range[side_tid][0]
                        pseudo_probs_b.append(p_scores[keep_idx].unsqueeze(-1))
                        pseudo_labels_b.append(p_classes[keep_idx].unsqueeze(-1))
                        pseudo_bboxes_b.append(p_bboxes[keep_idx])

                # 2. 将真实 GT 和 伪标签 GT 拼在一起
                if len(pseudo_labels_b) > 0:
                    curr_labels = torch.cat([curr_labels] + pseudo_labels_b, dim=0)
                    curr_probs = torch.cat([curr_probs] + pseudo_probs_b, dim=0)
                    curr_bboxes = torch.cat([curr_bboxes] + pseudo_bboxes_b, dim=0)

                new_gt_labels_list.append(curr_labels)
                new_gt_probs_list.append(curr_probs)
                new_gt_bboxes_list.append(curr_bboxes)

            # 3. 动态 Padding 对齐
            # 找到当前 batch 融合后数量最多的 GT 数量
            new_max_boxes = max([len(l) for l in new_gt_labels_list]) if new_gt_labels_list else 0

            # 创建新的、全零的 Padded Tensors
            if new_max_boxes > 0:
                padded_labels = torch.zeros((batch_size, new_max_boxes, 1), device=self.device, dtype=gt_labels.dtype)
                padded_probs = torch.zeros((batch_size, new_max_boxes, 1), device=self.device, dtype=gt_probs.dtype)
                padded_bboxes = torch.zeros((batch_size, new_max_boxes, 4), device=self.device, dtype=gt_bboxes.dtype)
                padded_mask = torch.zeros((batch_size, new_max_boxes, 1), device=self.device, dtype=torch.bool)

                # 将每张图的数据填入新的矩阵中
                for b in range(batch_size):
                    n = len(new_gt_labels_list[b])
                    if n > 0:
                        padded_labels[b, :n] = new_gt_labels_list[b]
                        padded_probs[b, :n] = new_gt_probs_list[b]
                        padded_bboxes[b, :n] = new_gt_bboxes_list[b]
                        padded_mask[b, :n, 0] = True

                # 重新覆盖原始变量，准备进入下一步的 TAL
                gt_labels = padded_labels
                gt_probs = padded_probs
                gt_bboxes = padded_bboxes
                mask_gt = padded_mask

        pred_distri, pred_scores = torch.cat([xi.view(batch_size, no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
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
        _, target_bboxes, target_scores, fg_mask, _ = self.main_assigner(
            pred_scores.detach().sigmoid(), (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt, gt_probs=gt_probs)

        target_scores_sum = max(target_scores.sum(), 1)

        # cls loss
        loss_cls = self.main_bce(pred_scores, target_scores.to(dtype))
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

    def __call__1(self, preds, batch, task, side_out=None):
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
            for side_pred in side_out.values():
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
        loss_cls_sum_before = loss_cls.sum()
        loss_cls = loss_cls * (~ignore_mask.unsqueeze(-1))
        print(f"loss_cls_sum: before {loss_cls_sum_before}, after {loss_cls.sum()}")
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


import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch  # 必须导入 torch 以便判断类型

pid = 0
def visualize_multi_level_response(
    img,                  
    anchor_points,
    target_scores,
    featmap_sizes=[(80,80), (40,40), (20,20)],     
    num_classes=6,
    strides=(8, 16, 32),
    alpha=0.5,
    save_name="1.jpg",
    tid="",
    is_bgr=False  # 根据你的调用代码，你传进来的 img 已经是 RGB 了，所以默认 False
):
    global pid
    save_name=f"out/{pid}{tid}.jpg"
    pid += 1
    # ==========================================
    # 1. 终极防御：强制清洗所有输入，保证纯正 Numpy 血统
    # ==========================================
    def ensure_numpy(data):
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        return np.array(data)

    # 洗掉 Tensor 属性
    anchor_points = ensure_numpy(anchor_points)
    target_scores = ensure_numpy(target_scores)

    # 消除可能存在的 Batch 维度
    if target_scores.ndim == 3:
        target_scores = target_scores[0]
    if anchor_points.ndim == 3:
        anchor_points = anchor_points[0]
    # ==========================================

    H, W = img.shape[:2]

    # 确保 img 是 uint8，防止 addWeighted 报错
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    num_points_per_level = [h * w for h, w in featmap_sizes]

    score_levels = []
    start = 0
    for n in num_points_per_level:
        end = start + n
        score_levels.append(target_scores[start:end])
        start = end

    fig, axes = plt.subplots(num_classes, len(strides), figsize=(12, 2 * num_classes), squeeze=False)

    for lvl in range(len(strides)):
        scores = score_levels[lvl]
        h, w = featmap_sizes[lvl]
        stride = strides[lvl]

        for cls_id in range(num_classes):
            ax = axes[cls_id, lvl]

            # ===== 强制转为 float32，避免 OpenCV 拒绝 float16 或 float64 =====
            heatmap = scores[:, cls_id].reshape(h, w).astype(np.float32)

            # normalize
            if heatmap.max() > 0:
                heatmap = heatmap / (heatmap.max() + 1e-6)

            # 此时 heatmap 绝对是纯正的 numpy array 且为 float32，cv2.resize 不会再报错了
            heatmap_up = cv2.resize(heatmap, (W, H))

            heatmap_color = cv2.applyColorMap(
                (heatmap_up * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )

            # 如果外部传入的是 RGB，我们需要把 OpenCV 默认生成的 BGR 热力图转成 RGB 再叠加
            if not is_bgr:
                heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            overlay = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)

            vis = overlay.copy()
            for x in range(0, W, stride):
                cv2.line(vis, (x, 0), (x, H), (128, 128, 128), 1)
            for y in range(0, H, stride):
                cv2.line(vis, (0, y), (W, y), (128, 128, 128), 1)

            if is_bgr:
                vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            else:
                vis_rgb = vis

            ax.imshow(vis_rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if cls_id == 0:
                ax.set_title(f"Level {lvl} (stride={stride})")

            if lvl == 0:
                ax.set_ylabel(f"Class {cls_id}", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    plt.close(fig)

def postprocess(self: SideMaskLoss, preds, batch, side_tid, anchor_points, stride_tensor):
    side_bboxes, side_scores = self.decode_side_head(preds, anchor_points, stride_tensor)

    s_scores = side_scores[0].detach()  # (8400, nc)
    s_bboxes = side_bboxes[0].detach()  # (8400, 4)

    # 获取每个 Anchor 最自信的类别和分数
    max_scores, class_indices = torch.max(s_scores, dim=-1)

    # 置信度初筛
    pseudo_conf_thresh = 0.25
    pseudo_iou_thresh = 0.50
    valid_mask = max_scores > pseudo_conf_thresh
    p_scores = max_scores[valid_mask]
    p_classes = class_indices[valid_mask]
    p_bboxes = s_bboxes[valid_mask]

    img = cv2.cvtColor((batch["img"][0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8').copy(), cv2.COLOR_BGR2RGB); 
    # NMS 去重 (如果该头上没有框超过阈值，直接跳过)
    if p_bboxes.shape[0] > 0:
        keep_idx = ops.nms(p_bboxes, p_scores, pseudo_iou_thresh)
        
        # 格式化张量并存入列表
        # ⚠️注意：如果你的辅助头类别索引需要偏移，需在这里加上 cls_offset
        p_classes[keep_idx] += self.model.task_id_range[side_tid][0]

        bboxes = p_bboxes[keep_idx]

        for xyxy in bboxes:
            cv2.rectangle(img, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0,255,0), 1)

        global pid
        pid += 1
        cv2.imwrite(f"out/{side_tid}{pid}.jpg", img)
