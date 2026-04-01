# Date:   Wed Mar 25 07:49:18 PM 2026
# Mail:   lunar_ubuntu@qq.com
# Author: https://github.com/xiaoqixian

import math, torch, time, re
from typing import Dict, OrderedDict
from torch import nn
import yaml

from cerberusdet.models.common import (
    C2f,
    Conv,
    SPPF,
    Concat,
    DWConv2
)
from cerberusdet.models.yolo import DFL, Detect
from cerberusdet.utils.tal import dist2bbox, make_anchors

cv2_time, cv3_time, post_time = 0, 0, 0
cerb_head_time = 0

class FiLM(nn.Module):
  def __init__(self, channels, num_datasets):
    super().__init__()
    
    self.gamma = nn.Embedding(num_datasets, channels)
    self.beta  = nn.Embedding(num_datasets, channels)

    # 初始化为 identity（非常关键）
    nn.init.zeros_(self.gamma.weight)
    nn.init.zeros_(self.beta.weight)

  def forward(self, x, dataset_id):
    if not torch.is_tensor(dataset_id):
        dataset_id = torch.tensor([dataset_id], device=x.device)
    # dataset_id: (B,)
    gamma = self.gamma(dataset_id).view(-1, x.size(1), 1, 1)
    beta  = self.beta(dataset_id).view(-1, x.size(1), 1, 1)

    # residual form（推荐）
    return x + gamma * x + beta

class SEBlock(nn.Module):
  def __init__(self, channel, reduction=16):
    super().__init__()
    
    mid = max(1, channel // reduction)

    self.avg_pool = nn.AdaptiveAvgPool2d(1)
    self.fc = nn.Sequential(
      nn.Conv2d(channel, mid, 1),
      nn.ReLU(inplace=True),
      nn.Conv2d(mid, channel, 1),
      nn.Sigmoid()
    )

  def forward(self, x):
    y = self.avg_pool(x)
    y = self.fc(y)
    return x * y

class DatasetSE(nn.Module):
  def __init__(self, channel, num_datasets, reduction=16):
    super().__init__()
    
    mid = max(1, channel // reduction)
    
    self.avg_pool = nn.AdaptiveAvgPool2d(1)
    
    self.fc = nn.Sequential(
      nn.Conv2d(channel, mid, 1),
      nn.ReLU(),
      nn.Conv2d(mid, channel, 1),
      nn.Sigmoid()
    )
    
    # dataset embedding → scaling
    self.embed = nn.Embedding(num_datasets, channel)

  def forward(self, x, dataset_id):
    y = self.avg_pool(x)
    y = self.fc(y)
    
    # dataset bias
    d = self.embed(dataset_id).view(-1, x.size(1), 1, 1)
    
    return x * y * torch.sigmoid(d)

# 辅助函数：确保通道数能被 divisor（通常是8）整除，这在硬件加速和模型裁剪中很常见
def make_divisible(x, divisor=8):
    return math.ceil(x / divisor) * divisor

class BBNK(nn.Module):
    def __init__(self, cfg, ch_in=3, out_layers=(15, 18, 21)):
        """
        ch_in: 输入图像的通道数，默认为3 (RGB)
        """
        super().__init__()
        self.cfg = cfg
        self.depth_mul = cfg.get("depth_multiple", 1.0)
        self.width_mul = cfg.get("width_multiple", 1.0)
        self.max_channels = cfg.get("max_channels", 1024)
        
        # 全局状态跟踪，用于跨层解析
        self.ch_list = [ch_in]  # 记录每一层输出的通道数，索引 0 是输入通道
        self.save_layers = []   # 记录需要被保存下来用于后续 Concat 或跨层连接的层索引
        self.layer_idx = 0      # 全局层索引
        
        self.out_layers = out_layers
        self.backbone = self._parse_backbone(cfg["backbone"])
        self.neck = self._parse_neck(cfg)
        
        # 【新增逻辑】：获取输出层的通道数
        # 因为 self.ch_list[0] 是初始输入通道，所以第 i 层的输出通道存在 self.ch_list[i + 1] 中。
        # 我们还做了一个兼容处理：如果 out_layers 中写了负数索引（如 -1），也能正确获取。
        self.out_ch = [self.ch_list[i + 1 if i >= 0 else i] for i in self.out_layers]

    def _parse_backbone(self, cfg_backbone):
        return self._build_layers(cfg_backbone)

    def _parse_neck(self, cfg):
        return self._build_layers(cfg["neck"])
        
    def _build_layers(self, layer_configs):
        layers = nn.ModuleList()
        for i, (f, n, m, args) in enumerate(layer_configs):
            # 1. 解析模块名
            m = eval(m) if isinstance(m, str) else m  
            
            # 2. 深度缩放
            n = max(round(n * self.depth_mul), 1) if n > 1 else n
            
            # 3. 计算输入通道数 (c1)
            if isinstance(f, int):
                try:
                    c1 = self.ch_list[f+1 if f >= 0 else f + len(self.ch_list)]
                except IndexError: breakpoint()
            else:
                c1 = sum([self.ch_list[x+1 if x >= 0 else x + len(self.ch_list)] for x in f])
            
            # 计算基础输出通道数 (c2)
            c2 = args[0] if len(args) > 0 and isinstance(args[0], int) else c1
            
            # 4. 宽度缩放
            if m.__name__ not in ['Upsample', 'Concat']: 
                c2 = make_divisible(min(c2, self.max_channels) * self.width_mul, 8)
                args = [c1, c2, *args[1:]]
                
                if m.__name__ in ['C2f', 'C3']:
                    args.insert(2, n)
                    n = 1 
            elif m.__name__ == 'Concat':
                c2 = c1 

            # 5. 构建模块实例
            if n > 1:
                layer = nn.Sequential(*(m(*args) for _ in range(n)))
            else:
                layer = m(*args)

            # 6. 附加路由信息
            layer.i = self.layer_idx
            layer.f = f             
            self.layer_idx += 1
            
            layers.append(layer)
            self.ch_list.append(c2) # 将当前层的真实输出通道保存进 ch_list
            
            # 7. 标记需要保存输出的层
            if isinstance(f, list):
                self.save_layers.extend(f)
            elif f != -1:
                self.save_layers.append(f)
                
        self.save_layers = [x % self.layer_idx for x in set(self.save_layers)]
        return layers

    def forward(self, x):
        """
        标准的 PyTorch forward 仅按顺序执行，但 YOLO 需要跨层路由。
        因此必须重写 forward，保存特定层的特征图并拼接到后面。
        """
        y = [] # 存储各个网络层的输出
        out = []
        
        # 依次通过 Backbone 和 Neck
        modules = list(self.backbone.children()) + list(self.neck.children())
        for i, m in enumerate(modules):
            # 判断当前层的数据来源
            if m.f != -1: 
                if isinstance(m.f, int):
                    x = y[m.f]
                else:
                    x = [x if j == -1 else y[j] for j in m.f]

            x = m(x)

            # 如果当前层是 "需要保存" 的层，则记录输出，否则存 None 以节约显存
            y.append(x if m.i in self.save_layers else None)

            if i in self.out_layers:
                out.append(x)
            
        return out

class HerbHead(nn.Module):
    anchors = {}
    strides = {}
    shape = {}
    export = False

    def __init__(self, task_nc: Dict, ch, separate_cv2 = False):
        super().__init__()
        self.reg_max = 16
        self.nl = len(ch)
        self.separate_cv2 = separate_cv2

        self.task_id_idx = {k:i for i, k in enumerate(task_nc.keys())}

        self.stride = torch.tensor((8., 16., 32.))
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        self.task_cv2 = nn.ModuleDict()
        if separate_cv2:
            for task_id in task_nc.keys():
                self.task_cv2[task_id] = nn.ModuleList(
                    nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
                )
        else:
            self.cv2 = nn.ModuleList(nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch)
        c3 = ch[0]
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3)) for x in ch
        )

        self.use_dataset_se = False
        if self.use_dataset_se:
            self.cv3_film = nn.ModuleList(FiLM(c3, 3) for _ in ch)
            self.cv3_se = nn.ModuleList(SEBlock(c3) for _ in ch)

        self.task_nc = task_nc
        self.task_cv3_ll = nn.ModuleDict() # cv3 last layer

        for task_id, nc in task_nc.items():
            if self.use_dataset_se:
                self.task_cv3_ll[task_id] = nn.ModuleList(nn.Sequential(nn.Conv2d(c3, nc, 1)) for _ in ch)
            else:
                self.task_cv3_ll[task_id] = nn.ModuleList(nn.Sequential(Conv(c3, c3, 3), nn.Conv2d(c3, nc, 1)) for _ in ch)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x, task_id):
        if self.training:
            if task_id is None:
                task_id = next(iter(self.task_nc.keys()))
            return self.forward_train(x, task_id)

        og_task_id = task_id
        if task_id is None:
            task_id = list(self.task_nc.keys())
        elif isinstance(task_id, str):
            task_id = [task_id]
        
        cv2_out = []
        if self.separate_cv2:
            for tid in task_id:
                cv2 = self.task_cv2[tid]
                cv2_out.append([cv2[i](x[i]) for i in range(len(x))])
        else:
            cv2_x = [self.cv2[i](x[i]) for i in range(len(x))]
            cv2_out = [cv2_x] * len(self.task_nc)

        cv3_mid = [self.cv3[i](x[i]) for i in range(len(x))]
        cv3_out = []
        if self.use_dataset_se:
            for tid in task_id:
                cv3_ll = self.task_cv3_ll[tid]
                tid_idx = self.task_id_idx[tid]
                ys = []
                for i in range(len(cv3_mid)):
                    y = self.cv3_film[i](cv3_mid[i], tid_idx)
                    y = self.cv3_se[i](y)
                    y = cv3_ll[i](y)
                    ys.append(y)

                cv3_out.append(ys)
        else:
            for tid in task_id:
                cv3_ll = self.task_cv3_ll[tid]
                cv3_out.append([cv3_ll[i](cv3_mid[i]) for i in range(len(cv3_mid))])

        out = []
        for i, (cv2_x, cv3_x) in enumerate(zip(cv2_out, cv3_out)):
            z = [torch.cat((cv2_x[i], cv3_x[i]), 1) for i in range(len(cv2_x))]
            anchors, strides = (a.transpose(0, 1) for a in make_anchors(z, self.stride, 0.5))
            shape = z[0].shape

            nc = self.task_nc[task_id[i]]
            no = self.reg_max * 4 + nc
            box, cls = torch.cat([xi.view(shape[0], no, -1) for xi in z], 2).split((self.reg_max*4, nc), 1)
            dbox = dist2bbox(self.dfl(box), anchors.unsqueeze(0), xywh=True, dim=1) * strides
            y = torch.cat((dbox, cls.sigmoid()), 1)
            out.append((y, z))

        if isinstance(og_task_id, str):
            return out[0]
        return out

    def forward_train(self, x, task_id):
        assert isinstance(task_id, str)
        assert task_id in self.task_cv3_ll, f"Unknown task_id {task_id}"

        cv2 = self.task_cv2[task_id] if self.separate_cv2 else self.cv2
        cv3_ll = self.task_cv3_ll[task_id]
        tid_idx = self.task_id_idx[task_id]
        if self.use_dataset_se:
            cv3_out = []
            for i in range(len(x)):
                y = self.cv3[i](x[i])
                y = self.cv3_film[i](y, tid_idx)
                y = self.cv3_se[i](y)
                y = cv3_ll[i](y)
                cv3_out.append(y)
            for i in range(len(x)):
                x[i] = torch.cat((cv2[i](x[i]), cv3_out[i]), 1)
        else:
            for i in range(len(x)):
                x[i] = torch.cat((cv2[i](x[i]), cv3_ll[i](self.cv3[i](x[i]))), 1)
        
        return x

    def bias_init(self):
        m = self

        if self.separate_cv2:
            for cv2 in m.task_cv2.values():
                for a in cv2:
                    a[-1].bias.data[:] = 1.0
        else:
            for a in self.cv2:
                a[-1].bias.data[:] = 1.0

        for task_id, cv3 in m.task_cv3_ll.items():
            for b, s in zip(cv3, m.stride):
                nc = m.task_nc[task_id]
                b[-1].bias.data[:nc] = math.log(5 / nc / (640 / s) ** 2)

class HeadInfo:
    def __init__(self, nc):
        self.nc = nc
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.tensor((8, 16, 32))

class HerbDet(nn.Module):
    def __init__(self, cfg, task_ids, nc_list, names):
        assert len(task_ids) == len(nc_list)
        super().__init__()
        self.stride = torch.tensor((8, 16, 32))
        self.bbnk = BBNK(cfg)
        task_nc = {task_ids[i]:nc_list[i] for i in range(len(task_ids))}
        self.head = HerbHead(task_nc, self.bbnk.out_ch)
        self.head.bias_init()
        self.names = names

        # just for training
        if self.training:
            self.heads = {}
            for task_id, nc in zip(task_ids, nc_list):
                self.heads[task_id] = HeadInfo(nc)
    
    def forward(self, x, task_id=None):
        x = self.bbnk(x)
        return self.head(x, task_id)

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

    def get_head(self, task_id):
        return self.heads[task_id]

    def info(self):
        return "HerbDet"

class CerbDet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.bbnk = BBNK(cfg)
        self.heads = nn.ModuleList()
        for nc in [1,2,2]:
            self.heads.append(Detect(nc=nc, ch=(192, 384, 576)))
    
    def forward(self, x, task_id):
        x = self.bbnk(x)
        p1 = time.perf_counter()
        for head in self.heads:
            head([xx for xx in x])

        global cerb_head_time
        cerb_head_time += time.perf_counter()-p1

if __name__ == "__main__":
    import sys, time
    with open(sys.argv[1]) as f:
        cfg = yaml.safe_load(f)

    if len(sys.argv) > 2 and sys.argv[2] == "cerb":
        model = CerbDet(cfg)
    else:
        model = HerbDet(cfg, ["smoke", "mask", "helmet"], [1,2,2], {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != 'cuda':
        print("警告: 当前未检测到 CUDA，正在使用 CPU 测速，结果可能无法反映真实性能。")
        
    model = model.to(device)
    model.eval()  # 必须开启 eval 模式，关闭 Dropout 并固定 BatchNorm
    
    # 2. 构造伪造输入 (Batch=1, Channels=3, H=640, W=640)
    dummy_input = torch.randn(1, 3, 640, 640).to(device)
    
    # 3. GPU 预热 (Warm-up)
    # 刚启动时，GPU 需要唤醒并分配显存，前几次推理会特别慢。必须先空跑几圈。
    print("正在预热 GPU (50次迭代)...")
    warmup_iters = 50
    with torch.no_grad(): # 关闭梯度追踪，节省显存并加速
        for _ in range(warmup_iters):
            _ = model(dummy_input, None)
            
    # 4. 正式测速
    test_iters = 200
    print(f"正式开始测速，循环 {test_iters} 次...")
    
    # 等待预热的所有流和核函数执行完毕
    if device.type == 'cuda':
        torch.cuda.synchronize() 
        
    cv2_time = 0
    cv3_time = 0
    post_time = 0
    start_time = time.perf_counter() # 使用高精度时钟
    
    with torch.no_grad():
        for _ in range(test_iters):
            _ = model(dummy_input, None)
            
    # 必须再次调用同步，强制 CPU 等待 GPU 把这 200 次全算完，再停止计时
    if device.type == 'cuda':
        torch.cuda.synchronize() 
        
    end_time = time.perf_counter()
    
    # 5. 计算并打印结果
    total_time = end_time - start_time
    avg_time_ms = (total_time / test_iters) * 1000  # 转换为毫秒
    fps = 1000 / avg_time_ms if avg_time_ms > 0 else 0

    avg_cv2_time = (cv2_time / test_iters) * 1000
    avg_cv3_time = (cv3_time / test_iters) * 1000
    avg_post_time = (post_time / test_iters) * 1000
    avg_cerb_time = (cerb_head_time / test_iters) * 1000
    
    print("-" * 40)
    print(f"运行设备: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"输入尺寸: {dummy_input.shape}")
    print(f"总耗时 ({test_iters} 次): {total_time:.4f} 秒")
    print(f"平均单张推理耗时: {avg_time_ms:.2f} 毫秒 (ms)")
    print(f"平均单张cv2推理耗时: {avg_cv2_time:.2f} 毫秒 (ms)")
    print(f"平均单张cv3推理耗时: {avg_cv3_time:.2f} 毫秒 (ms)")
    print(f"平均单张post推理耗时: {avg_post_time:.2f} 毫秒 (ms)")
    print(f"平均单张cerb推理耗时: {avg_cerb_time:.2f} 毫秒 (ms)")
    print(f"预估吞吐量 (FPS): {fps:.2f} 帧/秒")
    print("-" * 40)
