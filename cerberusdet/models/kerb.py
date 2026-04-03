# Date:   Mon Mar 30 10:50:17 PM 2026
# Mail:   lunar_ubuntu@qq.com
# Author: https://github.com/xiaoqixian

from typing import OrderedDict
import torch
from torch import nn
from cerberusdet.models.herb import BBNK, HeadInfo
from cerberusdet.models.yolo import Detect
import re

class MaskDetect(Detect):
    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)

    def forward(self, x, class_ids=None):
        """
        x: 输入的特征图
        class_ids: 允许输出的类别 ID 集合 (list 或 set)，例如 [0, 2]。为 None 时输出所有。
        """
        # 1. 直接复用父类的计算逻辑获取原始输出
        res = super().forward(x)
        
        # 2. 训练模式直接返回
        if self.training:
            return res
            
        # 3. 解析推理模式输出
        if self.export:
            y = res
            x_out = None
        else:
            y, x_out = res

        # 4. 根据传入的 class_ids 动态应用 Mask
        if class_ids is not None:
            mask = torch.zeros(self.nc, device=y.device, dtype=y.dtype)
            if len(class_ids) > 0:
                mask[list(class_ids)] = 1.0
            
            mask = mask.view(1, -1, 1)
            y[:, 4:4+self.nc, :] *= mask

        return y if self.export else (y, x_out)

class KerbDet(nn.Module):
    def __init__(self, cfg, task_ids, nc_list, names, detach_epoch=1):
        super().__init__()

        self.stride = torch.tensor((8, 16, 32))
        self.bbnk = BBNK(cfg)
        self.side_heads = nn.ModuleDict()
        self.names = names
        self.heads = {tid:HeadInfo(nc) for tid, nc in zip(task_ids, nc_list)}
        
        self.task_id_range = {}
        id = 0
        for tid, nc in zip(task_ids, nc_list):
            self.task_id_range[tid] = (id, id+nc) # 左闭右开
            id += nc
        
        ch = self.bbnk.out_ch
        total_nc = 0
        for tid, nc in zip(task_ids, nc_list):
            self.side_heads[tid] = Detect(nc=nc, ch=ch)
            self.side_heads[tid].stride = torch.tensor((8, 16, 32))
            self.side_heads[tid].bias_init()
            total_nc += nc

        self.main_head = Detect(nc=total_nc, ch=ch)
        self.main_head.stride = torch.tensor((8, 16, 32))
        self.main_head.bias_init()
        self.epoch = 0
        self.detach_epoch = detach_epoch
        self.detached = False

    def load_pretrained(self, state_dict: OrderedDict):
        bb_sd = OrderedDict()
        nk_sd = OrderedDict()
        for k, v in state_dict.items():
            match = re.search(r"model.(\d+)", k)
            assert match, f"unexpected key {k}"
            index = int(match.group(1))
            if index < 10:
                bb_sd[k.removeprefix("model.")] = v
            elif index < 22:
                nk_sd[k.replace(f"model.{index}", str(index-10), 1)] = v
            else: break

        self.bbnk.backbone.load_state_dict(bb_sd, strict=True)
        self.bbnk.neck.load_state_dict(nk_sd, strict=True)

    def freeze_bbnk(self):
        for p in self.bbnk.parameters():
            p.requires_grad = False

    def get_head(self, task_id):
        return self.side_heads[task_id]

    def info(self):
        return "KerbDet"

    def forward(self, x, task_id=None):
        x = self.bbnk(x)
        if task_id is None:
            task_id = next(iter(self.side_heads))
        if self.epoch <= self.detach_epoch:
            return None, self.side_heads[task_id](x)
        else:
            self.detached = True
            side_out = {}
            with torch.no_grad():
                for tid, head in self.side_heads.items():
                    if tid == task_id: continue
                    side_out[tid] = head(x)
            return self.main_head(x), side_out
