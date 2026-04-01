# Date:   Mon Mar 30 08:16:23 PM 2026
# Mail:   lunar_ubuntu@qq.com
# Author: https://github.com/xiaoqixian

import logging
import os
import random, copy
from typing import Union, List

import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
from cerberusdet.models.cerberus import CerberusDet
from cerberusdet.trainers.base_trainer import BaseTrainer
from cerberusdet.utils.general import colorstr, one_cycle
from cerberusdet.utils.plots import plot_lr_scheduler
from cerberusdet.utils.torch_utils import de_parallel, get_hyperparameter
from loguru import logger
from torch.cuda import amp
from tqdm import tqdm
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

LOGGER = logging.getLogger(__name__)
LOCAL_RANK = int(os.getenv("LOCAL_RANK", -1))

def apply_pcgrad_to_shared(shared_params, task_grads_list):
    """
    计算消除冲突后的 PCGrad 梯度。
    由于使用了 AMP (GradScaler)，传入的梯度是带有 scale 的，
    但由于投影公式的线性性质，scale 因子会在计算中抵消，最终返回的梯度依然保持正确的 scale。
    """
    num_tasks = len(task_grads_list)
    if num_tasks <= 1:
        return None  # 单任务无需处理

    # 将每个任务对共享参数的梯度展平为一维向量，方便计算点积
    flattened_grads = []
    for task_grads in task_grads_list:
        flat_g = torch.cat([g.view(-1) if g is not None else torch.zeros_like(p).view(-1) 
                            for g, p in zip(task_grads, shared_params)])
        flattened_grads.append(flat_g)

    modified_grads = copy.deepcopy(flattened_grads)
    task_indices = list(range(num_tasks))
    random.shuffle(task_indices) # 随机打乱任务顺序

    # 执行外科手术 (Gradient Surgery)
    for i in task_indices:
        for j in task_indices:
            if i == j: continue
            g_i = modified_grads[i]
            g_j = modified_grads[j]
            dot_product = torch.dot(g_i, g_j)
            if dot_product < 0: # 发生冲突
                g_j_norm_sq = torch.dot(g_j, g_j) + 1e-8
                modified_grads[i] = g_i - (dot_product / g_j_norm_sq) * g_j

    # 将无冲突的梯度相加
    total_flat_grad = sum(modified_grads)

    # 还原为各个参数的原始形状
    final_grads = []
    offset = 0
    for p in shared_params:
        if p.requires_grad:
            numel = p.numel()
            final_grads.append(total_flat_grad[offset : offset + numel].view_as(p).clone())
            offset += numel
        else:
            final_grads.append(None)

    return final_grads

class PCGradTrainer(BaseTrainer):
    """
    Gradient averaging
    """

    def __init__(self, device, model, model_manager, train_loaders, val_loaders, dataset, imgsz, gs, loss_weights=None):
        super().__init__(
            device=device,
            train_loaders=train_loaders,
            val_loaders=val_loaders,
            model_manager=model_manager,
            imgsz=imgsz,
            gs=gs,
            dataset=dataset,
        )

        self.cuda = device.type != "cpu"
        self.batch_size: Union[int, List[int]] = self.opt.batch_size
        self.use_batch_skipping = self.opt.skip_batches

        self.nbs = 64  # nominal batch size
        datasets_len = [len(train_loader) for train_loader in self.train_loaders]
        if LOCAL_RANK in [-1, 0]:
            logger.info(f"datasets sizes: {datasets_len} ")
        self.nb = max(datasets_len)

        if self.use_batch_skipping:
            max_size = max(datasets_len)
            self.iters_per_task = [max_size // datasets_len[i] for i in range(len(datasets_len))]
            if LOCAL_RANK in [-1, 0]:
                logger.info(f"viewing tasks iteration frequency: {self.iters_per_task}")

        # number of warmup iterations, max(3 epochs, 1k iterations)
        self.nw = max(round(get_hyperparameter(self.hyp, "warmup_epochs") * self.nb), 1000)

        self.optimizer = get_optimizer(model, self.hyp)
        self.scheduler, self.lf = get_lr_scedule(self.optimizer, self.hyp, self.opt.linear_lr, model_manager.epochs)
        self.scaler = amp.GradScaler(enabled=self.cuda)

        if loss_weights is None:
            loss_weights = dict(zip(self.task_ids, [1.0] * len(self.task_ids)))
            if LOCAL_RANK in [-1, 0]:
                logger.info(f"NOTE: Use tasks loss weights: {loss_weights} ")

        self.loss_weights = dict((k, torch.tensor(v, device=device)) for k, v in loss_weights.items())
        self.nc = self.model_manager.data_dict["nc"]

    def resume(self, ckpt):

        start_epoch = 0

        if ckpt is None:
            return start_epoch

        # Optimizer
        if ckpt.get("optimizer") is not None:
            if not isinstance(ckpt["optimizer"], list):
                ckpt_optimizer = ckpt["optimizer"]
            else:
                assert len(ckpt["optimizer"]) == 2
                ckpt_optimizer = ckpt["optimizer"]

            self.optimizer.load_state_dict(ckpt_optimizer)
            self.best_fitness = ckpt["best_fitness"]
            self.best_fitness_per_task = ckpt["best_fitness_per_task"]
            self.scheduler.last_epoch = start_epoch

        start_epoch = ckpt.get("epoch", -1) + 1
        return start_epoch

    def get_optimizer_dict(self):
        return self.optimizer.state_dict()

    def train_epoch(self, model, ema, epoch, local_rank, world_size):

        if hasattr(de_parallel(model), "heads"):  # CerberNet
            if epoch < self.opt.freeze_shared_till_epoch:
                CerberusDet.freeze_shared_layers(model)
            elif 0 < self.opt.freeze_shared_till_epoch == epoch:
                CerberusDet.unfreeze_shared_layers(model)

        plots = not self.opt.evolve
        model.train()

        loader_iterators = []
        for task_i, task in enumerate(self.task_ids):
            data_loader = self.train_loaders[task_i]

            if local_rank != -1:
                data_loader.sampler.set_epoch(epoch)
            loader_iterators.append(iter(data_loader))

        # start epoch
        self.reset_print_info(local_rank)
        pbar = enumerate(range(self.nb))

        progress_bar = tqdm(total=self.nb) if local_rank in [-1, 0] else None

        # save model for tests
        # self.model_manager.save_model(epoch, self.best_fitness_per_task, self.best_fitness, model, ema, self.get_optimizer_dict(), is_best=True)  # noqa: E501

        self.optimizer.zero_grad()
        log_step = self.nb // 10 if self.opt.evolve else 1
        shared_params = [p for n, p in model.named_parameters() 
            if p.requires_grad and not n.startswith("head.task_cv3_ll")]
        for i, batch_idx in pbar:
            # Warmup
            ni = i + self.nb * epoch  # number integrated batches (since train start)
            if ni <= self.nw:
                BaseTrainer.warmup_lr(ni, epoch, self.optimizer, self.nw, self.hyp, self.lf)

            printed_task_i = random.randint(0, len(self.task_ids) - 1)

            skipped_tasks = []
            task_shared_grads_list = []
            # for each task, calculate head grads and accumulate body grads
            for task_i, task_id in enumerate(self.task_ids):

                if self.use_batch_skipping and i % self.iters_per_task[task_i] != 0:
                    skipped_tasks.append(task_id)
                    continue

                try:
                    batch = next(loader_iterators[task_i])
                except StopIteration:
                    loader_iterators[task_i] = iter(self.train_loaders[task_i])
                    batch = next(loader_iterators[task_i])

                batch = self.preprocess_batch(batch)

                # Forward
                # do inference with backward
                with amp.autocast(enabled=self.cuda):
                    output = model(batch["img"], task_id)  # forward

                    loss, loss_items = self.compute_loss(output, batch, task_id)  # loss scaled by batch_size
                    if local_rank != -1:
                        loss *= world_size  # gradient averaged between devices in DDP mode

                    wloss = self.loss_weights[task_id] * loss

                # Backward
                self.scaler.scale(wloss).backward()
                
                # PCGrad 梯度提取与拦截
                current_task_shared_grads = []
                for p in shared_params:
                    if p.grad is not None:
                        # 1. 保存当前任务在共享参数上的梯度副本
                        current_task_shared_grads.append(p.grad.detach().clone())
                        # 2. 核心操作：清空该参数的梯度！
                        # 这样下一个任务 backward 时就不会与当前任务的梯度直接相加混淆
                        p.grad = None 
                    else:
                        current_task_shared_grads.append(None)
                task_shared_grads_list.append(current_task_shared_grads)

                n_lbls = batch["bboxes"].shape[0]
                self._log_info(epoch, task_id, local_rank, loss_items, n_lbls, batch["img"].shape[-1])

                if local_rank in [-1, 0]:
                    # print randomly one of the tasks' statistics
                    if printed_task_i == task_i and (i % log_step == 0 and i > 0 or i == self.nb - 1):
                        progress_bar.update(log_step)
                        progress_bar.set_description(self.stat[task_id])

                    # Plot
                    if plots:
                        self.model_manager.plot_train_images(i, task_id, batch, de_parallel(model))

            if self.use_batch_skipping:
                # update num branches for each block
                pass

            if len(task_shared_grads_list) > 1:
                modified_shared_grads = apply_pcgrad_to_shared(shared_params, task_shared_grads_list)
                # 将消除冲突后的梯度写回共享参数中
                for p, g in zip(shared_params, modified_shared_grads):
                    if g is not None:
                        p.grad = g
            elif len(task_shared_grads_list) == 1:
                # 如果只有一个任务没有被跳过，直接把梯度写回去
                for p, g in zip(shared_params, task_shared_grads_list[0]):
                    if g is not None:
                        p.grad = g
            #w0 = model.blocks[0].model[0].conv.weight.detach().clone()
            self.optimizer_step(model, ema)
            #w1 = model.blocks[0].model[0].conv.weight.detach()

        # Scheduler
        lr = [x["lr"] for x in self.optimizer.param_groups]  # for loggers
        self.scheduler.step()

        # Log
        if local_rank in [-1, 0]:
            for task_i, task in enumerate(self.task_ids):
                self.model_manager.train_log(task, lr, self.mloss_per_task[task_i], epoch, self.stat[task])

    def optimizer_step(self, model, ema):

        self.scaler.unscale_(self.optimizer)  # unscale gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)  # clip gradients

        # nt = len(model.heads)
        # # averaging out body gradients
        # for p_name, p in model.named_parameters():
        #     if not p.requires_grad or p.grad is None: continue
        #     if not p_name.startswith("head.task_cv3_ll"):
        #         p.grad /= nt

        self.scaler.step(self.optimizer)  # optimizer.step
        self.scaler.update()
        self.optimizer.zero_grad()
        if ema:
            ema.update(model)


def init_optimizer(g, lr, momentum, name="SGD"):

    if name == "Adam":
        optimizer = torch.optim.Adam(g[2], lr=lr, betas=(momentum, 0.999))  # adjust beta1 to momentum
    elif name == "AdamW":
        optimizer = torch.optim.AdamW(g[2], lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
    elif name == "RMSProp":
        optimizer = torch.optim.RMSprop(g[2], lr=lr, momentum=momentum)
    elif name == "SGD":
        optimizer = torch.optim.SGD(g[2], lr=lr, momentum=momentum, nesterov=True)
    else:
        raise NotImplementedError(f"Optimizer {name} not implemented.")

    return optimizer

def __get_optimizer(model, hyp, name="SGD"):
    decay = get_hyperparameter(hyp, "weight_decay")
    lr = get_hyperparameter(hyp, "lr0")
    momentum = get_hyperparameter(hyp, "momentum")

    g0, g1, g2 = [], [], []  # decay, no_decay, bias
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)

    for name, m in model.named_modules():
        if hasattr(m, "bias") and isinstance(m.bias, nn.Parameter) and m.bias.requires_grad:
            print(f"add {name} to g2")
            g2.append(m.bias)

        if isinstance(m, bn):
            if m.weight is not None and m.weight.requires_grad:
                g1.append(m.weight)
        elif hasattr(m, "weight") and isinstance(m.weight, nn.Parameter) and m.weight.requires_grad:
            g0.append(m.weight)

    g = g0, g1, g2
    optimizer = init_optimizer(g, lr, momentum, name)

    optimizer.add_param_group({"params": g[0], "weight_decay": decay})  # add g0 with weight_decay
    optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})  # add g1 (BatchNorm2d weights)
    LOGGER.info(
        f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}) with parameter groups "
        f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias"
    )

    return optimizer

def get_optimizer(model, hyp, name="SGD"):

    # Optimizer
    decay = get_hyperparameter(hyp, "weight_decay")
    lr = get_hyperparameter(hyp, "lr0")
    momentum = get_hyperparameter(hyp, "momentum")

    g = [], [], []  # optimizer parameter groups
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()

    for _, v in model.named_modules():
        if hasattr(v, "bias") and isinstance(v.bias, nn.Parameter):  # bias (no decay)
            g[2].append(v.bias)
        if isinstance(v, bn):  # weight (no decay)
            g[1].append(v.weight)
        elif hasattr(v, "weight") and isinstance(v.weight, nn.Parameter):  # weight (with decay)
            g[0].append(v.weight)

    optimizer = init_optimizer(g, lr, momentum, name)

    optimizer.add_param_group({"params": g[0], "weight_decay": decay})  # add g0 with weight_decay
    optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})  # add g1 (BatchNorm2d weights)
    LOGGER.info(
        f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}) with parameter groups "
        f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias"
    )

    return optimizer


def get_lr_scedule(optimizer, hyp, use_linear_lr, epochs):
    # Scheduler https://arxiv.org/pdf/1812.01187.pdf
    # https://pytorch.org/docs/stable/_modules/torch/optim/lr_scheduler.html#OneCycleLR
    lrf = get_hyperparameter(hyp, "lrf")
    if use_linear_lr:
        # linear
        lf = lambda x: (1 - x / (epochs - 1)) * (1.0 - lrf) + lrf  # noqa: E731
    else:
        lf = one_cycle(1, lrf, epochs)  # cosine 1->lrf
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    plot_lr_scheduler(optimizer, scheduler, epochs)

    return scheduler, lf
