# ========== 代码总架构 ==========
# 生成时间: /vol/lh/HSMS/CYformer_aelf2/txt.py
# 排除的文件夹: __pycache__, .git, venv, .venv, node_modules, dist, build
# 目标文件类型: .py
# ================================

📦 项目结构
├── 📄 CITM.py
├── 📄 common.py
├── 📄 data_loader.py
├── 📄 main.py
├── 📄 metrics.py
├── 📄 network.py
├── 📄 test.py
├── 📄 train.py
└── 📄 utils.py

================================================================================

# ==============================================================================
# 文件 1/9: metrics.py
# ==============================================================================

import torch
import numpy as np
from math import exp
from torch.autograd import Variable
import torch.nn.functional as F
import sewar as sewar_api
from skimage.metrics import structural_similarity
import cv2


def calc_ergas(img_tgt, img_fus, scale_ratio):
    img_tgt = np.squeeze(img_tgt)
    img_fus = np.squeeze(img_fus)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)

    rmse = np.mean((img_tgt-img_fus)**2, axis=1)
    rmse = rmse**0.5
    mean = np.mean(img_tgt, axis=1)

    ergas = np.mean((rmse/mean)**2)
    ergas = 100/scale_ratio*ergas**0.5

    return ergas

def calc_psnr(img_tgt, img_fus):
    mse = np.mean((img_tgt-img_fus)**2)
    img_max = np.max(img_tgt)
    psnr = 10*np.log10(img_max**2/mse)

    return psnr

def calc_rmse(img_tgt, img_fus):
    rmse = np.sqrt(np.mean((img_tgt-img_fus)**2))

    return rmse

def calc_sam(img_tgt, img_fus):
    img_tgt = np.squeeze(img_tgt)
    img_fus = np.squeeze(img_fus)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)
    img_tgt = img_tgt / np.max(img_tgt)
    img_fus = img_fus / np.max(img_fus)

    A = np.sqrt(np.sum(img_tgt**2, axis=0))
    B = np.sqrt(np.sum(img_fus**2, axis=0))
    AB = np.sum(img_tgt*img_fus, axis=0)

    sam = AB/(A*B)
    sam = np.arccos(sam)
    sam = np.mean(sam)*180/3.1415926535

    return sam

def calc_cc_cuda(H_ref, H_fuse):
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.view(N_spectral, -1)
    H_ref_reshaped = H_ref.view(N_spectral, -1)

    # Calculating mean value
    mean_fuse = torch.mean(H_fuse_reshaped, 1).unsqueeze(1)
    mean_ref = torch.mean(H_ref_reshaped, 1).unsqueeze(1)

    CC = torch.sum((H_fuse_reshaped- mean_fuse)*(H_ref_reshaped-mean_ref), 1)/torch.sqrt(torch.sum((H_fuse_reshaped- mean_fuse)**2, 1)*torch.sum((H_ref_reshaped-mean_ref)**2, 1))

    CC = torch.mean(CC)
    return CC

def calc_cc(H_ref, H_fuse):
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.reshape(N_spectral, -1)
    H_ref_reshaped = H_ref.reshape(N_spectral, -1)

    # Calculating mean value
    mean_fuse = np.mean(H_fuse_reshaped, 1)[:, np.newaxis]
    mean_ref = np.mean(H_ref_reshaped, 1)[:, np.newaxis]

    CC = np.sum((H_fuse_reshaped- mean_fuse)*(H_ref_reshaped-mean_ref), 1)/np.sqrt(np.sum((H_fuse_reshaped- mean_fuse)**2, 1)*np.sum((H_ref_reshaped-mean_ref)**2, 1))

    CC = np.mean(CC)
    return CC

def calc_uiqi(img_tgt, img_fus):
    """
    计算 UIQI（Universal Image Quality Index）
    输入：
        img_tgt: 原图，形状可为 (H, W) 或 (C, H, W)
        img_fus: 对比图（重建/融合图）
    输出：
        uiqi: 单个数值, 两个图像的整体UIQI评分
    """
    img_tgt = np.squeeze(img_tgt).astype(np.float64)
    img_fus = np.squeeze(img_fus).astype(np.float64)

    # 如果是多通道图像，转换为 (C, H*W)
    if img_tgt.ndim == 3:
        C, H, W = img_tgt.shape
        img_tgt = img_tgt.reshape(C, -1)
        img_fus = img_fus.reshape(C, -1)
    else:
        img_tgt = img_tgt.reshape(1, -1)
        img_fus = img_fus.reshape(1, -1)

    uiqi_all = []

    for i in range(img_tgt.shape[0]):
        x = img_tgt[i]
        y = img_fus[i]

        mean_x = np.mean(x)
        mean_y = np.mean(y)
        var_x = np.var(x)
        var_y = np.var(y)
        cov_xy = np.mean((x - mean_x) * (y - mean_y))

        numerator = 4 * cov_xy * mean_x * mean_y
        denominator = (var_x + var_y) * (mean_x**2 + mean_y**2) + 1e-8  # 避免除零
        uiqi = numerator / denominator
        uiqi_all.append(uiqi)

    return np.mean(uiqi_all)
#### SSIM ####
# def gaussian(window_size, sigma):
#     gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
#     return gauss/gauss.sum()
#
# def create_window(window_size, channel):
#     _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
#     _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
#     window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
#     return window
#
# def _ssim(img1, img2, window, window_size, channel, size_average = True, stride=None):
#     mu1 = F.conv2d(img1, window, padding = (window_size-1)//2, groups = channel, stride=stride)
#     mu2 = F.conv2d(img2, window, padding = (window_size-1)//2, groups = channel, stride=stride)
#
#     mu1_sq = mu1.pow(2)
#     mu2_sq = mu2.pow(2)
#     mu1_mu2 = mu1*mu2
#
#     sigma1_sq = F.conv2d(img1*img1, window, padding = (window_size-1)//2, groups = channel, stride=stride) - mu1_sq
#     sigma2_sq = F.conv2d(img2*img2, window, padding = (window_size-1)//2, groups = channel, stride=stride) - mu2_sq
#     sigma12 = F.conv2d(img1*img2, window, padding = (window_size-1)//2, groups = channel, stride=stride) - mu1_mu2
#
#     C1 = 0.01**2
#     C2 = 0.03**2
#
#     ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
#
#     if size_average:
#         return ssim_map.mean()
#     else:
#         return ssim_map.mean(1).mean(1).mean(1)
#
# def calc_ssim(img1, img2, window_size = 11, size_average = True):
#     # (_, channel, _, _) = img1.size()
#     (_, channel, _, _) = img1.shape
#     window = create_window(window_size, channel)
#
#     if img1.is_cuda:
#         window = window.cuda(img1.get_device())
#     window = window.type_as(img1)
#
#     return _ssim(img1, img2, window, window_size, channel, size_average)


#### version 2 ####
# def calc_ssim2(x_true, x_pred, data_range=255, sewar=False):
#     r"""
#     Args:
#         x_true (np.ndarray): target image, shape like [H, W, C]
#         x_pred (np.ndarray): predict image, shape like [H, W, C]
#         data_range (int): max_value of the image
#         此处因为转换为灰度值之后的图像范围是0-255，所以data_range为255，如果转化为浮点数，且是0-1的范围，则data_range应为1
#         sewar (bool): use the api from sewar, Default: False
#     Returns:
#         float: SSIM value
#     """
#     if sewar:
#         return sewar_api.ssim(x_true, x_pred, MAX=data_range)[0]
#
#     return structural_similarity(x_true, x_pred, data_range=data_range, multichannel=True)

#### version 3 ####
def normalize_img(img):
    img_min = img.min()
    img_max = img.max()
    return (img - img_min) / (img_max - img_min + 1e-8)

def to_uint8(img):
    img = np.squeeze(img)  # 如果你图像有多余维度，先 squeeze 一下
    img_min = img.min()
    img_max = img.max()
    img_norm = (img - img_min) / (img_max - img_min + 1e-8)  # 归一化到 [0, 1]
    img_uint8 = (img_norm * 255).round().astype(np.uint8)   # 映射到 [0, 255]
    return img_uint8

def calc_ssim(img_tgt, img_fus, win_size=11 ):
    '''
    :param reference:
    :param target:
    :return:
    '''

    img_tgt = np.squeeze(img_tgt)
    img_tgt = img_tgt.reshape(img_tgt.shape[0], -1)
    img_fus = np.squeeze(img_fus)
    img_fus = img_fus.reshape(img_fus.shape[0], -1)
    # img_tgt = img_tgt.cpu().numpy()
    # img_fus = img_fus.cpu().numpy()
    
    img_tgt = to_uint8(img_tgt)
    img_fus = to_uint8(img_fus)
    ssim = structural_similarity(img_tgt, img_fus,win_size=win_size)

    return ssim

# ==============================================================================
# 文件 2/9: network.py
# ==============================================================================

import torch
import math
import torch.nn as nn
from common import *
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_
import scipy.io as sio
from CITM import *


class Net(nn.Module):
    """
    CYformer backbone under AELF-style experimental condition.
    仅修改：
    1) 支持可配置 msi_channels
    2) forward 的第二输入从 rgb 泛化为 msi
    其余结构保持 CYformer 原样
    """

    def __init__(self,
                 inp_channels=31,
                 msi_channels=4,
                 dim=60,
                 depths=[1, 1, 1, 1, 1, 1],
                 num_heads=[6, 6, 6, 6, 6, 6],
                 mlp_ratio=2,
                 qkv_bias=True,
                 qk_scale=None,
                 bias=False,
                 drop_path_rate=0.1,
                 scale=4):
        super(Net, self).__init__()

        self.conv_first1 = nn.Conv2d(inp_channels, dim, 3, 1, 1)
        self.conv_first2 = nn.Conv2d(msi_channels, dim, 3, 1, 1)

        self.num_layers = depths
        self.hsi_module = nn.ModuleList()
        print("network depth:", len(self.num_layers))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        for i_layer in range(len(self.num_layers)):
            layer1 = CITM(
                dim=dim,
                window_size=8,
                depth=depths[i_layer],
                num_head=num_heads[i_layer],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                bias=bias,
                n_scale=scale
            )
            self.hsi_module.append(layer1)

        skip_conv = default_conv(inp_channels, dim, 3)
        self.tail = default_conv(dim * 3, inp_channels, 3)
        self.conv = default_conv(2 * dim, dim, 1)
        self.bicubicsample = torch.nn.Upsample(scale_factor=scale, mode='bicubic', align_corners=False)
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)
        self.sc = default_conv(dim, dim, 3)

        # 为了和原文件对齐，保留该变量定义，即使当前 forward 没显式使用
        self.skip_conv = skip_conv

    def forward(self, lr_hsi, msi):
        hr_hsi = self.bicubicsample(lr_hsi)

        x1 = self.conv_first1(hr_hsi)
        x2 = self.conv_first2(msi)

        x = torch.cat([x1, x2], dim=1)

        x2 = self.dw(x2)
        x1 = self.sc(x1)
        x = self.conv(x)

        for i_layer in range(len(self.num_layers)):
            x = self.hsi_module[i_layer](x, x2, x1)

        x = torch.cat([x, x2, x1], dim=1)
        x = self.tail(x)
        return x


class BSConvU(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 dilation=1, bias=True, padding_mode="zeros", with_ln=False, bn_kwargs=None):
        super().__init__()
        self.with_ln = with_ln
        # check arguments
        if bn_kwargs is None:
            bn_kwargs = {}

        # pointwise
        self.pw = torch.nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                dilation=1,
                groups=1,
                bias=False,
        )

        # depthwise
        self.dw = torch.nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=out_channels,
                bias=bias,
                padding_mode=padding_mode,
        )

    def forward(self, fea):
        fea = self.pw(fea)
        fea = self.dw(fea)
        return fea

class Updownblock(nn.Module):
    def __init__(self):
        super(Updownblock, self).__init__()
        self.down = nn.AvgPool2d(kernel_size=2)
        self.act = nn.PReLU()

    def forward(self, x):
        x1 = self.down(x)
        high = x - F.interpolate(x1, size = x.size()[-2:], mode='bilinear', align_corners=True)
        return self.act(high)



# ==============================================================================
# 文件 3/9: main.py
# ==============================================================================

# -*- coding: utf-8 -*-
import time
import random
import datetime
from pathlib import Path
import argparse

import numpy as np
import torch
import torch.nn as nn

from utils import initialize_logger, time2file_name
from data_loader import build_datasets
from train import train, validate, build_crop_coords
from network import Net


def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('-arch', type=str, default='CYformer_AELFCond')
    parser.add_argument('-dataset', type=str, default='Pavia',
                        choices=['Pavia', 'Houston2018', 'Chikusei'])

    # ===== 新增：统一数据根目录 =====
    parser.add_argument('--data_root', type=str, default='/vol/lh/HSMS/Datasets',
                        help='root directory of datasets')

    parser.add_argument('--scale_ratio', type=int, default=4)
    parser.add_argument('--n_select_bands', type=int, default=4)
    parser.add_argument('--model_path', type=str, default='./checkpoints',
                        help='path for saving trained models')
    parser.add_argument('--pretrained_model_path', type=str, default=None)

    # ===== 训练设置 =====
    parser.add_argument('--n_epochs', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--n_feats', type=int, default=90)
    parser.add_argument('--seed', type=int, default=123)

    # ===== 新增：与 LocalOp_V10 对齐 =====
    parser.add_argument('--steps_per_epoch', type=int, default=64,
                        help='number of fixed crop patches per epoch')

    parser.add_argument('--crop_coord_dir', type=str, default='./crop_coords',
                        help='directory for saving/loading fixed crop coordinates')

    parser.add_argument('--save_every', type=int, default=500,
                        help='start saving when epoch >= save_every and val improves')
    parser.add_argument('--log_every', type=int, default=20)

    # 与原 CYformer 保持一致
    parser.add_argument('--depths', nargs='+', type=int, default=[2, 2, 2, 2])
    parser.add_argument('--num_heads', nargs='+', type=int, default=[6, 6, 6, 6])

    args = parser.parse_args()
    return args


def dataset_bands(name: str) -> int:
    mapping = {
        "Pavia": 102,
        "Houston2018": 48,
        "Chikusei": 128,
    }
    if name not in mapping:
        raise ValueError(f"Unknown dataset: {name}")
    return mapping[name]


def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 可选：增强可复现性
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_model(args) -> torch.nn.Module:
    model = Net(
        inp_channels=args.n_bands,
        msi_channels=args.n_select_bands,
        dim=args.n_feats,
        depths=args.depths,
        num_heads=args.num_heads,
        scale=args.scale_ratio
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)


def main():
    args = args_parser()
    print(args)

    set_seed(args.seed)

    # ===== 数据路径改为 /vol/lh/HSMS/Datasets/{dataset} =====
    args.root = str(Path(args.data_root) / args.dataset)
    args.n_bands = dataset_bands(args.dataset)

    # 构建数据
    train_list, test_list = build_datasets(
        args.root,
        args.dataset,
        args.image_size,
        args.n_select_bands,
        args.scale_ratio
    )

    model = build_model(args)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.L1Loss().to(device)

    num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Info] Model size: {num_params_m:.3f}M")

    timestamp = time2file_name(str(datetime.datetime.now()))
    arch_name = args.arch

    out_dir = Path(args.model_path) / arch_name / f"{args.dataset}×{args.scale_ratio}" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = initialize_logger(str(out_dir / "train.log"))

    logger.info("========== Experiment Args ==========")
    for k, v in vars(args).items():
        logger.info(f"{k:35s}: {v}")
    logger.info("====================================")

    # resume / finetune
    if args.pretrained_model_path is not None and Path(args.pretrained_model_path).is_file():
        state = torch.load(args.pretrained_model_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[Info] Loaded checkpoint: {args.pretrained_model_path}")

        if len(missing) > 0:
            print("[Warn] Missing keys:")
            for k in missing:
                print("   ", k)

        if len(unexpected) > 0:
            print("[Warn] Unexpected keys:")
            for k in unexpected:
                print("   ", k)

        rmse, psnr, ergas, sam = validate(test_list, args.scale_ratio, model)
        print(f"[Resume Init] rmse:{rmse:.4f} psnr:{psnr:.4f} ergas:{ergas:.4f} sam:{sam:.4f}")

    # initial evaluation
    rmse, best_psnr, ergas, sam = validate(test_list, args.scale_ratio, model)
    print(f"[Init Eval] rmse:{rmse:.4f} psnr:{best_psnr:.4f} ergas:{ergas:.4f} sam:{sam:.4f}")

    # =========================================================
    # 固定 crop 坐标：与 LocalOp_V10 命名方式保持一致
    # =========================================================
    crop_coord_dir = Path(args.crop_coord_dir)
    crop_coord_dir.mkdir(parents=True, exist_ok=True)

    crop_file = crop_coord_dir / (
        f"crop_coords_"
        f"{args.dataset}_"
        f"x{args.scale_ratio}_"
        f"patch{args.image_size}_"
        f"seed{args.seed}_"
        f"epochs{args.n_epochs}_"
        f"steps{args.steps_per_epoch}.npy"
    )

    if crop_file.is_file():
        crop_coords = np.load(crop_file)
        crop_coords = [tuple(coord) for coord in crop_coords]
        print(f"[Info] Loaded fixed crop coords: {crop_file}")
    else:
        crop_coords = build_crop_coords(
            train_ref=train_list[0],
            image_size=args.image_size,
            n_epochs=args.n_epochs,
            steps_per_epoch=args.steps_per_epoch,
            seed=args.seed
        )
        np.save(crop_file, np.array(crop_coords, dtype=np.int32))
        print(f"[Info] Saved fixed crop coords: {crop_file}")

    print(f"[Info] Total fixed crop coords: {len(crop_coords)}")
    print("[Info] First 5 crop coords:", crop_coords[:5])

    print("[Info] Start Training")
    best_epoch = -1
    t0 = time.time()

    for epoch in range(args.n_epochs):
        print(f"[Train] Epoch {epoch}")

        loss_info = train(
            train_list=train_list,
            image_size=args.image_size,
            scale_ratio=args.scale_ratio,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            epoch=epoch,
            n_epochs=args.n_epochs,
            args=args,
            crop_coords=crop_coords
        )

        rmse, psnr, ergas, sam = validate(test_list, args.scale_ratio, model)

        print(
            f"[Val] total:{loss_info['total']:.6f} "
            f"l1:{loss_info['l1']:.6f} "
            f"rmse:{rmse:.4f} psnr:{psnr:.4f} "
            f"ergas:{ergas:.4f} sam:{sam:.4f} best:{best_psnr:.4f}"
        )

        if epoch % args.log_every == 0:
            logger.info(
                f"Epoch [{epoch}/{args.n_epochs}] "
                f"total:{loss_info['total']:.6f} "
                f"l1:{loss_info['l1']:.6f} "
                f"rmse:{rmse:.6f} "
                f"psnr:{psnr:.6f} "
                f"ergas:{ergas:.6f} "
                f"sam:{sam:.6f} "
                f"best:{best_psnr:.6f}"
            )

        if psnr > best_psnr:
            best_psnr = psnr
            best_epoch = epoch

            best_ckpt = out_dir / "best.pth"
            torch.save(model.state_dict(), best_ckpt)
            print(f"[Save Best] {best_ckpt}")

            # 可选：保留历史最佳快照
            (out_dir / "checkpoints").mkdir(exist_ok=True)
            hist_ckpt = out_dir / "checkpoints" / f"net_best_{epoch}epoch.pth"
            torch.save(model.state_dict(), hist_ckpt)
            print(f"[Save Hist Best] {hist_ckpt}")

    elapsed = time.time() - t0
    print(f"[Done] best_psnr:{best_psnr:.4f} at epoch {best_epoch} | time(s): {elapsed:.1f}")
    print(f"[Info] Model size: {num_params_m:.3f}M")


if __name__ == "__main__":
    main()

# ==============================================================================
# 文件 4/9: test.py
# ==============================================================================

# -*- coding: utf-8 -*-
import os
from pathlib import Path
from time import time
import argparse

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import savemat

from metrics import calc_psnr, calc_rmse, calc_ergas, calc_sam, calc_cc, calc_ssim, calc_uiqi
from data_loader import build_datasets
from network import Net


def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('-arch', type=str, default='CYformer_AELFCond')
    parser.add_argument('-dataset', type=str, default='Pavia',
                        choices=['Pavia', 'Houston2018', 'Chikusei'])
    parser.add_argument('--scale_ratio', type=int, default=4)
    parser.add_argument('--n_select_bands', type=int, default=4)
    parser.add_argument('--pretrained_model_path', type=str, required=True)

    parser.add_argument('--data_root', type=str, default='/vol/lh/HSMS/Datasets',
                        help='root directory of datasets')


    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--n_feats', type=int, default=90)
    parser.add_argument('--depths', nargs='+', type=int, default=[2, 2, 2, 2])
    parser.add_argument('--num_heads', nargs='+', type=int, default=[6, 6, 6, 6])

    args = parser.parse_args()
    return args


def dataset_bands(name: str) -> int:
    mapping = {"Pavia": 102, "Houston2018": 48, "Chikusei": 128}
    if name not in mapping:
        raise ValueError(f"Unknown dataset: {name}")
    return mapping[name]


def build_model(args):
    model = Net(
        inp_channels=args.n_bands,
        msi_channels=args.n_select_bands,
        dim=args.n_feats,
        depths=args.depths,
        num_heads=args.num_heads,
        scale=args.scale_ratio
    )
    return model


def save_rgb_image_highres(tensor, red, green, blue, save_path_svg, resize_shape=None):
    img = np.squeeze(tensor)
    if img.ndim != 3:
        raise ValueError(f"Expected [C,H,W], but got shape={img.shape}")

    img_red = img[red, :, :][:, :, np.newaxis]
    img_green = img[green, :, :][:, :, np.newaxis]
    img_blue = img[blue, :, :][:, :, np.newaxis]
    img_rgb = np.concatenate((img_blue, img_green, img_red), axis=2)

    img_rgb = 255 * (img_rgb - np.min(img_rgb)) / (np.max(img_rgb) - np.min(img_rgb) + 1e-8)
    img_rgb = img_rgb.astype(np.uint8)

    if resize_shape is not None:
        img_rgb = cv2.resize(img_rgb, resize_shape, interpolation=cv2.INTER_NEAREST)

    fig, ax = plt.subplots()
    ax.axis('off')
    ax.imshow(img_rgb)
    plt.savefig(save_path_svg, format='svg', bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

    return img_rgb


def save_mat(data, save_path, key):
    savemat(save_path, {key: data})


def save_difference_map(img1, img2, save_path, vmin=0, vmax=1):
    diff = 10 * np.abs(img1.astype(np.float32) - img2.astype(np.float32))
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    gray_norm = gray_diff / 255.0

    plt.figure(figsize=(6, 5))
    im = plt.imshow(gray_norm, cmap='jet', vmin=vmin, vmax=vmax)
    plt.axis('off')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.savefig(save_path, format='svg', bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()


def generate_sam_map(output, reference):
    """
    output/reference: [H, W, C]
    """
    eps = 1e-8
    dot = np.sum(output * reference, axis=2)
    norm1 = np.linalg.norm(output, axis=2)
    norm2 = np.linalg.norm(reference, axis=2)
    cos = dot / (norm1 * norm2 + eps)
    cos = np.clip(cos, -1, 1)
    sam_map = np.arccos(cos) * 180.0 / np.pi
    return sam_map, np.mean(sam_map)


def save_sam_map(sam_map, save_path, vmin=0, vmax=10):
    plt.figure(figsize=(6, 5))
    im = plt.imshow(sam_map, cmap='jet', vmin=vmin, vmax=vmax)
    plt.axis('off')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.savefig(save_path, format='svg', bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()


def get_band_setting(dataset):
    if dataset == 'Pavia':
        return 30, 20, 10, 8, 0.3
    elif dataset == 'Houston2018':
        return 20, 10, 5, 8, 0.3
    elif dataset == 'Chikusei':
        return 41, 21, 8, 8, 0.5
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def main():
    args = args_parser()
    print(args)


    args.root = str(Path(args.data_root) / args.dataset)
    args.n_bands = dataset_bands(args.dataset)

    _, test_list = build_datasets(
        args.root,
        args.dataset,
        args.image_size,
        args.n_select_bands,
        args.scale_ratio
    )

    model = build_model(args)

    if not os.path.isfile(args.pretrained_model_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.pretrained_model_path}")

    state = torch.load(args.pretrained_model_path, map_location='cpu')
    missing, unexpected = model.load_state_dict(state, strict=False)

    print(f'[Info] Loaded checkpoint: {args.pretrained_model_path}')
    if len(missing) > 0:
        print('[Warn] Missing keys:')
        for k in missing:
            print('   ', k)
    if len(unexpected) > 0:
        print('[Warn] Unexpected keys:')
        for k in unexpected:
            print('   ', k)

    test_ref, test_lr, test_hr = test_list

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    ref = test_ref.float().detach().cpu()
    lr = test_lr.float().detach().to(device)
    hr = test_hr.float().detach().to(device)

    print()
    average_times = 10

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time()
    with torch.no_grad():
        for _ in range(average_times):
            out = model(lr, hr)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time()

    print('average times:', average_times)
    print('test time(s):', (t1 - t0) / average_times)
    print()

    print('Dataset:', args.dataset)
    print('Arch:', args.arch)
    print()

    ref = ref.detach().cpu().numpy()
    out = out.detach().cpu().numpy()

    psnr = calc_psnr(ref, out)
    rmse = calc_rmse(ref, out)
    ergas = calc_ergas(ref, out, args.scale_ratio)
    sam = calc_sam(ref, out)
    cc = calc_cc(ref, out)
    ssim = calc_ssim(ref, out)
    uiqi = calc_uiqi(ref, out)

    print('RMSE:   {:.6f};'.format(rmse))
    print('PSNR:   {:.6f};'.format(psnr))
    print('ERGAS:  {:.6f};'.format(ergas))
    print('CC:     {:.6f};'.format(cc))
    print('SAM:    {:.6f};'.format(sam))
    print('SSIM:   {:.6f};'.format(ssim))
    print('UIQI:   {:.6f};'.format(uiqi))

    red, green, blue, vmax_sam, vmax_dif = get_band_setting(args.dataset)

    save_path = os.path.join('./figs', args.dataset + '×' + str(args.scale_ratio))
    os.makedirs(save_path, exist_ok=True)

    lr_np = np.squeeze(test_lr.detach().cpu().numpy())
    _ = save_rgb_image_highres(
        lr_np, red, green, blue,
        os.path.join(save_path, f'{args.dataset}_lr.svg'),
        resize_shape=(out.shape[3], out.shape[2])
    )

    out_sq = np.squeeze(out)
    save_mat(out_sq, os.path.join(save_path, f'{args.dataset}_{args.arch}_output.mat'), 'output')
    out_img = save_rgb_image_highres(
        out_sq, red, green, blue,
        os.path.join(save_path, f'{args.dataset}_{args.arch}_out.svg')
    )

    ref_sq = np.squeeze(ref)
    save_mat(ref_sq, os.path.join(save_path, f'{args.dataset}_ref.mat'), 'ref')
    ref_img = save_rgb_image_highres(
        ref_sq, red, green, blue,
        os.path.join(save_path, f'{args.dataset}_ref.svg')
    )

    save_difference_map(
        out_img, ref_img,
        os.path.join(save_path, f'{args.dataset}_{args.arch}_out_dif.svg'),
        vmin=0, vmax=vmax_dif
    )

    sam_map, out_sam_avg = generate_sam_map(
        out_sq.transpose(1, 2, 0),
        ref_sq.transpose(1, 2, 0)
    )
    save_sam_map(
        sam_map,
        os.path.join(save_path, f'{args.dataset}_{args.arch}_sam.svg'),
        vmin=0, vmax=vmax_sam
    )

    print(f'[Info] SAM map mean: {out_sam_avg:.6f}')


if __name__ == "__main__":
    main()

# ==============================================================================
# 文件 5/9: common.py
# ==============================================================================

import torch.nn as nn
import math
import torch
import torch.nn.functional as F


def default_conv(in_channels, out_channels, kernel_size, stride=1, bias=True, dilation=1, groups=1):
    if dilation==1:
       return nn.Conv2d(
           in_channels, out_channels, kernel_size,
           padding=(kernel_size//2), bias=bias, groups=groups)
    elif dilation==2:
       return nn.Conv2d(
           in_channels, out_channels, kernel_size,
           padding=2, bias=bias, dilation=dilation, groups=groups)

    else:
       padding = int((kernel_size - 1) / 2) * dilation
       return nn.Conv2d(
           in_channels, out_channels, kernel_size,
           stride, padding=padding, bias=bias, dilation=dilation, groups=groups)


class Scale(nn.Module):

    def __init__(self, init_value=1e-3):
        super().__init__()
        self.scale = nn.Parameter(torch.FloatTensor([init_value]))

    def forward(self, input):
        return input * self.scale


class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
                nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


def mean_channels(F):
    assert(F.dim() == 4)
    spatial_sum = F.sum(3, keepdim=True).sum(2, keepdim=True)
    return spatial_sum / (F.size(2) * F.size(3))


def stdv_channels(F):
    assert(F.dim() == 4)
    F_mean = mean_channels(F)
    F_variance = (F - F_mean).pow(2).sum(3, keepdim=True).sum(2, keepdim=True) / (F.size(2) * F.size(3))
    return F_variance.pow(0.5)


class Upsampler(nn.Sequential):
    def __init__(self, conv, scale, n_feats, bn=False, act=False, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:    # Is scale = 2^n?
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act == 'relu':
                    m.append(nn.ReLU(True))
                elif act == 'prelu':
                    m.append(nn.PReLU(n_feats))

        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act == 'relu':
                m.append(nn.ReLU(True))
            elif act == 'prelu':
                m.append(nn.PReLU(n_feats))
        else:
            raise NotImplementedError

        super(Upsampler, self).__init__(*m)


class ResAttentionBlock(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True, bn=False, act=nn.ReLU(True), res_scale=1):
        super(ResAttentionBlock, self).__init__()
        m = []
        for i in range(2):
            m.append(conv(n_feats, n_feats, kernel_size, bias=bias))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if i == 0:
                m.append(act)

        m.append(CALayer(n_feats, 16))

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        res += x
        return res


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

# ==============================================================================
# 文件 6/9: CITM.py
# ==============================================================================

import torch
import math
import torch.nn as nn
from common import *
from einops import rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

class CITM(nn.Module):
    def __init__(self,
                 dim=90,
                 window_size=8,
                 depth=6,
                 num_head=6,
                 mlp_ratio=2,
                 qkv_bias=True, qk_scale=None,
                 drop_path=0.0,
                 bias=False,
                 n_scale=4):
        super(CITM, self).__init__()
        self.depth = depth
        self.sstblock = nn.ModuleList()
        for i in range(self.depth):
            self.sstblock.append(SSMA(dim=dim, input_resolution=[64//n_scale, 64//n_scale], num_heads=num_head, window_size=window_size,
                   shift_size=0 if (i % 2 == 0) else window_size // 2,
                   mlp_ratio=mlp_ratio,
                   drop_path=drop_path[i],
                   qkv_bias=qkv_bias, qk_scale=qk_scale, bias=bias))

        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        self.act = nn.PReLU()

    def forward(self, x, y=None, z=None):
        out = self.sstblock[0](x, y, z)
        for i in range(1, self.depth):
            out = self.sstblock[i](out, y, z)
        out = self.conv(out) + x
        return out


class SSMA(nn.Module):
    r"""  Transformer Block:Spatial-Spectral Multi-head self-Attention (SSMA)
        Args:
            dim (int): Number of input channels.
            input_resolution (tuple[int]): Input resulotion.
            num_heads (int): Number of attention heads.
            window_size (int): Window size.
            shift_size (int): Shift size for SW-MSA.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
            qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
            drop (float, optional): Dropout rate. Default: 0.0
            attn_drop (float, optional): Attention dropout rate. Default: 0.0
            drop_path (float, optional): Stochastic depth rate. Default: 0.0
            act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
            norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0, drop_path=0.0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., act_layer=nn.GELU, bias=False):
        super(SSMA, self).__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.mlp1 = GFFN(in_features=dim, drop=drop)
        self.mlp2 = GFFN(in_features=dim, drop=drop)

        self.attn = WMSA(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

        self.num_heads = num_heads

        self.spectral_attn = RSCM(dim, num_heads, bias)

        self.dwconv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )

        """ self.SEAI = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 8, kernel_size=1),
            nn.BatchNorm2d(dim // 8),
            nn.GELU(),
            nn.Conv2d(dim // 8, dim, kernel_size=1),
        ) """
        mid_channels = max(dim // 8, 4)

        self.SEAI = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, mid_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.GroupNorm(1, mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, dim, kernel_size=1, stride=1, padding=0, bias=True)
        )

        self.SAAI = nn.Sequential(
            nn.Conv2d(dim, dim // 18, kernel_size=1),
            nn.BatchNorm2d(dim // 18),
            nn.GELU(),
            nn.Conv2d(dim // 18, 1, kernel_size=1)
        )


    def calculate_mask(self, x_size):
        # calculate attention mask for SW-MSA
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x, y=None, z=None):
        B, C, H, W = x.shape   # B, C, H*W
        x = x.flatten(2).transpose(1, 2)   # B, H*W, C
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C


        attn_windows = self.attn(x_windows)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)

        # Adaptive Interaction Module (AIM)
        # S-Map (before sigmoid)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp1(self.norm2(x), H, W))

        if y is not None:
            x = x.transpose(1, 2).view(B, C, H, W)
            y = self.norm1(y.flatten(2).transpose(1, 2).contiguous())
            y = y.transpose(1, 2).view(B, C, H, W).contiguous()
            y = self.dwconv(y)
            spatial_map = self.SAAI(y)
            # S-I
            x = x + torch.sigmoid(spatial_map) * x

        x = x.flatten(2).transpose(1, 2)
        shortcut2 = x
        x = self.norm1(x)

        x = x.transpose(1, 2).view(B, C, H, W)
        if z is not None:
            z = self.norm1(z.flatten(2).transpose(1, 2))
            z = z.transpose(1, 2).view(B, C, H, W)

        x = self.spectral_attn(x, z)  # global spectral attention
        x = x.flatten(2).transpose(1, 2)
        # FFN
        x = shortcut2 + self.drop_path(x)
        x = x + self.drop_path(self.mlp2(self.norm2(x), H, W))

        if z is not None:
            # C-Map (before sigmoid)
            x = x.transpose(1, 2).view(B, C, H, W).contiguous()
            channel_map = self.SEAI(z).permute(0, 2, 3, 1).contiguous().view(B, 1, C)
            # C-I
            x = x.flatten(2).transpose(1, 2)
            x = x + x * torch.sigmoid(channel_map)
            x = x.transpose(1, 2).view(B, C, H, W)
        return x


class WMSA(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super(WMSA, self).__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, y=None, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if y is not None:
            q = self.q(y).reshape(B_, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class RSCM(nn.Module):
    """global spectral attention (GSA)
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads
        bias (bool): If True, add a learnable bias to projection
    """

    def __init__(self, dim, num_heads, bias):
        super(RSCM, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y=None):
        b, c, h, w = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)

        if y is not None:
            q = self.q(y)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = (-attn).softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


class GFFN(nn.Module):
    """ Spatial-Gate Feed-Forward Network.
    Args:
        in_features (int): Number of input channels.
        hidden_features (int | None): Number of hidden channels. Default: None
        out_features (int | None): Number of output channels. Default: None
        act_layer (nn.Module): Activation layer. Default: nn.GELU
        drop (float): Dropout rate. Default: 0.0
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.sg = SpatialGate(hidden_features//2)
        self.fc2 = nn.Linear(hidden_features//2, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        """
        Input: x: (B, H*W, C), H, W
        Output: x: (B, H*W, C)
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)

        x = self.sg(x, H, W)
        x = self.drop(x)

        x = self.fc2(x)
        x = self.drop(x)
        return x


class SpatialGate(nn.Module):
    """ Spatial-Gate.
    Args:
        dim (int): Half of input channels.
    """
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim) # DW Conv
        self.pconv = nn.Conv2d(dim, dim, 1)

    def forward(self, x, H, W):
        # Split
        x1, x2 = x.chunk(2, dim = -1)
        B, N, C = x.shape
        x2 = self.pconv(self.conv(self.norm(x2).transpose(1, 2).contiguous().view(B, C//2, H, W))).flatten(2).transpose(-1, -2).contiguous()

        return x1 * x2





# ==============================================================================
# 文件 7/9: data_loader.py
# ==============================================================================

# -*- coding: utf-8 -*-

from torch.nn import functional as F
import os
import cv2
import torch
import numpy as np
import scipy.io as scio
import pandas as pd
import h5py
from scipy.interpolate import interp1d
from scipy.io import savemat


def load_srf_from_txt(filepath):
    df = pd.read_excel(filepath, header=None).dropna()
    wavelengths_nm = df.iloc[:, 0].values
    srf_list = []
    for i in range(2, df.shape[1]):  # pan:1; msi:2-5
        srf_list.append({
            "wavelengths": wavelengths_nm,
            "responses": df.iloc[:, i].values
        })
    return srf_list


def generate_MSI(hsi_cube, hsi_wavelengths, srf_list):
    """
    hsi_cube: [H, W, B]
    hsi_wavelengths: [B]
    """
    H, W, B = hsi_cube.shape
    N = len(srf_list)
    msi_cube = np.zeros((H, W, N), dtype=np.float32)

    for i, srf in enumerate(srf_list):
        interp_func = interp1d(
            srf["wavelengths"],
            srf["responses"],
            kind="linear",
            bounds_error=False,
            fill_value=0
        )
        weights = interp_func(hsi_wavelengths).astype(np.float32)

        if np.sum(weights) == 0:
            print(f"There is no overlap between the SRF and HSI bands of channel {i}! Return to 0")
            continue

        weights /= (np.sum(weights) + 1e-12)
        msi_cube[:, :, i] = np.tensordot(hsi_cube, weights, axes=([2], [0]))

    return msi_cube


def _load_mat_auto(filepath, key):
    """
    自动兼容：
    - 普通 mat: scipy.io.loadmat
    - MATLAB v7.3 mat: h5py
    """
    try:
        data = scio.loadmat(filepath)
        if key not in data:
            raise KeyError(f"Key '{key}' not found in {filepath}. Available keys: {list(data.keys())}")
        arr = data[key]
        return np.array(arr, dtype=np.float32)
    except NotImplementedError:
        with h5py.File(filepath, 'r') as f:
            if key not in f:
                raise KeyError(f"Key '{key}' not found in {filepath}. Available keys: {list(f.keys())}")
            arr = np.array(f[key], dtype=np.float32)
        return arr


def _ensure_hwc(img, expected_bands=None):
    """
    将读出的高光谱数据整理为 (H, W, C)
    """
    img = np.array(img, dtype=np.float32)

    if img.ndim != 3:
        raise ValueError(f"Expected a 3D hyperspectral cube, but got shape={img.shape}")

    # 已经是 HWC
    if expected_bands is not None and img.shape[2] == expected_bands:
        return img

    # 是 CHW -> HWC
    if expected_bands is not None and img.shape[0] == expected_bands:
        return np.transpose(img, (1, 2, 0))

    # 兜底：最小维通常是光谱维
    band_axis = int(np.argmin(img.shape))
    if band_axis == 0:
        img = np.transpose(img, (1, 2, 0))
    elif band_axis == 1:
        img = np.transpose(img, (0, 2, 1))

    return img.astype(np.float32)


def _load_hsi_cube(root, dataset):
    """
    return:
        img: [H, W, C]
        wavenumbers: [C]
    """
    if dataset == 'Pavia':
        filepath = os.path.join(root, 'Pavia.mat')
        img = _load_mat_auto(filepath, 'pavia')
        img = _ensure_hwc(img, expected_bands=102)
        wavenumbers = np.linspace(430, 860, 102, dtype=np.float32)

    elif dataset == 'Houston2018':
        filepath = os.path.join(root, 'Houston2018.mat')
        img = _load_mat_auto(filepath, 'Houston2018')
        img = _ensure_hwc(img, expected_bands=48)
        wavenumbers = np.linspace(380, 1050, 48, dtype=np.float32)

    elif dataset == 'Chikusei':
        filepath = os.path.join(root, 'Chikusei.mat')
        img = _load_mat_auto(filepath, 'chikusei')
        img = _ensure_hwc(img, expected_bands=128)
        wavenumbers = np.linspace(343, 1018, 128, dtype=np.float32)

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return img.astype(np.float32), wavenumbers


def build_datasets(root, dataset, size, n_select_bands, scale_ratio):
    img, wavenumbers = _load_hsi_cube(root, dataset)


    srf_list = load_srf_from_txt('/vol/lh/HSMS/Datasets/GF-2-PMS-1.xls')

    print(img.shape)
    max_v = np.max(img)
    min_v = np.min(img)
    img = 255.0 * ((img - min_v) / (max_v - min_v + 1e-8))
    img = img.astype(np.float32)

    # throwing up the edge
    w_edge = img.shape[0] // scale_ratio * scale_ratio - img.shape[0]
    h_edge = img.shape[1] // scale_ratio * scale_ratio - img.shape[1]
    w_edge = -1 if w_edge == 0 else w_edge
    h_edge = -1 if h_edge == 0 else h_edge
    img = img[:w_edge, :h_edge, :]

    # cropping area
    width, height, n_bands = img.shape
    w_str = (width - size) // 2
    h_str = (height - size) // 2
    w_end = w_str + size
    h_end = h_str + size
    img_copy = img.copy()

    # test sample
    gap_bands = n_bands / (n_select_bands - 1.0)  # 保留原工程逻辑
    test_ref = img_copy[w_str:w_end, h_str:h_end, :].copy()
    test_lr = cv2.GaussianBlur(test_ref, (7, 7), 2)
    test_lr = cv2.resize(test_lr, (size // scale_ratio, size // scale_ratio))
    test_hr = generate_MSI(test_ref, wavenumbers, srf_list)

    # training sample
    img[w_str:w_end, h_str:h_end, :] = 0
    train_ref = img
    train_lr = cv2.GaussianBlur(train_ref, (7, 7), 2)
    train_lr = cv2.resize(
        train_lr,
        (train_lr.shape[1] // scale_ratio, train_lr.shape[0] // scale_ratio)
    )
    train_hr = generate_MSI(train_ref, wavenumbers, srf_list)

    train_ref = torch.from_numpy(train_ref).permute(2, 0, 1).unsqueeze(dim=0).float()
    train_lr  = torch.from_numpy(train_lr).permute(2, 0, 1).unsqueeze(dim=0).float()
    train_hr  = torch.from_numpy(train_hr).permute(2, 0, 1).unsqueeze(dim=0).float()

    test_ref  = torch.from_numpy(test_ref).permute(2, 0, 1).unsqueeze(dim=0).float()
    test_lr   = torch.from_numpy(test_lr).permute(2, 0, 1).unsqueeze(dim=0).float()
    test_hr   = torch.from_numpy(test_hr).permute(2, 0, 1).unsqueeze(dim=0).float()

    return [train_ref, train_lr, train_hr], [test_ref, test_lr, test_hr]

# ==============================================================================
# 文件 8/9: train.py
# ==============================================================================

# -*- coding: utf-8 -*-
import random
import torch

from metrics import calc_psnr, calc_rmse, calc_ergas, calc_sam


# =========================================================
# 固定 crop 坐标生成
# =========================================================
def build_crop_coords(train_ref, image_size, n_epochs, steps_per_epoch, seed=123):
    """
    生成固定 crop 坐标序列。

    输入:
        train_ref: [1, C, H, W]
        image_size: patch size
        n_epochs: 总 epoch 数
        steps_per_epoch: 每个 epoch 的训练 patch 数
        seed: 随机种子

    返回:
        crop_coords: [(top, left), ...]
    """
    _, _, H, W = train_ref.shape
    patch = image_size

    if H < patch or W < patch:
        raise ValueError(
            f"image_size={patch} is larger than train_ref spatial size {(H, W)}"
        )

    rng = random.Random(seed)

    crop_coords = []
    total_steps = n_epochs * steps_per_epoch

    for _ in range(total_steps):
        top = rng.randint(0, H - patch)
        left = rng.randint(0, W - patch)
        crop_coords.append((top, left))

    return crop_coords


# =========================================================
# 随机 crop：保留备用，正式公平对比时不使用
# =========================================================
def _random_crop_pair(ref, lr, hr, image_size, scale_ratio):
    """
    随机裁剪 patch。

    ref: [1, C_hsi, H, W]       GT-HSI
    lr : [1, C_hsi, H/s, W/s]   LR-HSI
    hr : [1, C_msi, H, W]       HR-MSI
    """
    _, _, H, W = ref.shape
    patch = image_size
    scale = scale_ratio
    lr_patch_size = patch // scale

    if H < patch or W < patch:
        raise ValueError(
            f"image_size={patch} is larger than ref size {(H, W)}"
        )

    top = random.randint(0, H - patch)
    left = random.randint(0, W - patch)

    lr_top = top // scale
    lr_left = left // scale

    ref_patch = ref[:, :, top:top + patch, left:left + patch]
    hr_patch = hr[:, :, top:top + patch, left:left + patch]
    lr_patch = lr[:, :, lr_top:lr_top + lr_patch_size, lr_left:lr_left + lr_patch_size]

    return ref_patch, lr_patch, hr_patch


# =========================================================
# 固定坐标 crop：正式使用
# =========================================================
def _crop_pair_by_coord(ref, lr, hr, image_size, scale_ratio, top, left):
    """
    根据固定坐标裁剪 patch。

    ref: [1, C_hsi, H, W]       GT-HSI
    lr : [1, C_hsi, H/s, W/s]   LR-HSI
    hr : [1, C_msi, H, W]       HR-MSI
    """
    patch = image_size
    scale = scale_ratio
    lr_patch_size = patch // scale

    lr_top = top // scale
    lr_left = left // scale

    ref_patch = ref[:, :, top:top + patch, left:left + patch]
    hr_patch = hr[:, :, top:top + patch, left:left + patch]
    lr_patch = lr[:, :, lr_top:lr_top + lr_patch_size, lr_left:lr_left + lr_patch_size]

    return ref_patch, lr_patch, hr_patch


# =========================================================
# 数据增强：保留但不调用
# =========================================================
def _augment(ref, lr, hr):
    """
    随机旋转 / 翻转增强。

    注意：
        为了和 LocalOp_V10 公平对比，当前 train() 中不调用该函数。
    """
    k = random.randint(0, 3)
    if k > 0:
        ref = torch.rot90(ref, k, dims=[-2, -1])
        lr = torch.rot90(lr, k, dims=[-2, -1])
        hr = torch.rot90(hr, k, dims=[-2, -1])

    if random.random() < 0.5:
        ref = torch.flip(ref, dims=[-1])
        lr = torch.flip(lr, dims=[-1])
        hr = torch.flip(hr, dims=[-1])

    if random.random() < 0.5:
        ref = torch.flip(ref, dims=[-2])
        lr = torch.flip(lr, dims=[-2])
        hr = torch.flip(hr, dims=[-2])

    return ref, lr, hr


# =========================================================
# 训练
# =========================================================
def train(train_list,
          image_size,
          scale_ratio,
          model,
          optimizer,
          criterion,
          epoch,
          n_epochs,
          args,
          crop_coords=None):
    """
    固定 crop 坐标训练版本。

    修改点:
        1. 使用 args.steps_per_epoch 控制每个 epoch 的训练次数；
        2. 如果 crop_coords 不为空，则使用固定坐标裁剪；
        3. 不调用 _augment()，即不使用随机旋转 / 翻转增强。
    """
    model.train()
    device = next(model.parameters()).device

    train_ref, train_lr, train_hr = train_list

    train_ref = train_ref.float().to(device)
    train_lr = train_lr.float().to(device)
    train_hr = train_hr.float().to(device)

    steps_per_epoch = getattr(args, "steps_per_epoch", 64)

    total_loss = 0.0
    total_l1 = 0.0

    for step in range(steps_per_epoch):

        if crop_coords is not None:
            global_step = epoch * steps_per_epoch + step

            if global_step >= len(crop_coords):
                raise IndexError(
                    f"crop_coords length is not enough: "
                    f"global_step={global_step}, len(crop_coords)={len(crop_coords)}"
                )

            top, left = crop_coords[global_step]

            gt_patch, lr_patch, hr_patch = _crop_pair_by_coord(
                ref=train_ref,
                lr=train_lr,
                hr=train_hr,
                image_size=image_size,
                scale_ratio=scale_ratio,
                top=top,
                left=left
            )

        else:
            gt_patch, lr_patch, hr_patch = _random_crop_pair(
                train_ref, train_lr, train_hr, image_size, scale_ratio
            )

        # =====================================================
        # 为公平对比，关闭随机旋转 / 翻转增强
        # 如果以后想启用增强，再取消下面注释即可：
        # gt_patch, lr_patch, hr_patch = _augment(gt_patch, lr_patch, hr_patch)
        # =====================================================

        out = model(lr_patch, hr_patch)

        l1 = criterion(out, gt_patch)
        loss = l1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_l1 += l1.item()

    return {
        "total": total_loss / steps_per_epoch,
        "l1": total_l1 / steps_per_epoch,
    }


# =========================================================
# 验证
# =========================================================
@torch.no_grad()
def validate(test_list, scale_ratio, model):
    model.eval()
    device = next(model.parameters()).device

    test_ref, test_lr, test_hr = test_list

    ref = test_ref.float().to(device)
    lr = test_lr.float().to(device)
    hr = test_hr.float().to(device)

    out = model(lr, hr)

    ref_np = ref.detach().cpu().numpy()
    out_np = out.detach().cpu().numpy()

    rmse = calc_rmse(ref_np, out_np)
    psnr = calc_psnr(ref_np, out_np)
    ergas = calc_ergas(ref_np, out_np, scale_ratio)
    sam = calc_sam(ref_np, out_np)

    return rmse, psnr, ergas, sam

# ==============================================================================
# 文件 9/9: utils.py
# ==============================================================================

import os
import numpy as np
import json
import torch
import h5py
from cv2 import imread, resize
from tqdm import tqdm
from collections import Counter
from random import seed, choice, sample
import torch
import torch.nn as nn
from torch.autograd import Variable 
from torch.nn.utils.rnn import pack_padded_sequence
import logging



def to_var(x, volatile=False):
    if torch.cuda.is_available():
        x = x.cuda().float()
    return Variable(x, volatile=volatile)

class AverageMeter(object):
    """
    Keeps track of most recent, average, sum, and count of a metric.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def adjust_learning_rate(optimizer, shrink_factor):
    """
    Shrinks learning rate by a specified factor.

    :param optimizer: optimizer whose learning rate must be shrunk.
    :param shrink_factor: factor in interval (0, 1) to multiply learning rate with.
    """

    print("\nDECAYING learning rate.")
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr'] * shrink_factor
    print("The new learning rate is %f\n" % (optimizer.param_groups[0]['lr'],))


def accuracy(scores, targets, k):
    """
    Computes top-k accuracy, from predicted and true labels.

    :param scores: scores from the model
    :param targets: true labels
    :param k: k in top-k accuracy
    :return: top-k accuracy
    """

    batch_size = targets.size(0)
    _, ind = scores.topk(k, 1, True, True)
    correct = ind.eq(targets.view(-1, 1).expand_as(ind))
    correct_total = correct.view(-1).float().sum()  # 0D tensor
    return correct_total.item() * (100.0 / batch_size)


def batch_ids2words(batch_ids, vocab):

    batch_words = []
    for i in range(batch_ids.size(0)):
        sampled_caption = []
        ids = batch_ids[i,::].cpu().data.numpy()

        for j in range(len(ids)):
            id = ids[j]
            word = vocab.idx2word[id]
            # if word == '.':
            #     print ('.: ', id)
            if word == '<end>':
                break
            if '<start>' not in word:
                sampled_caption.append(word)

        for k in sampled_caption:
            if  k==sampled_caption[0]:
                sentence = k     
            else:
                sentence = sentence + ' ' + k

        sentence = u'{}'.format(sentence)   if sampled_caption!=[]  else  u'.'
        batch_words.append(sentence)

    return batch_words

def time2file_name(time):
    year = time[0:4]
    month = time[5:7]
    day = time[8:10]
    hour = time[11:13]
    minute = time[14:16]
    second = time[17:19]
    time_filename = year + '_' + month + '_' + day + '_' + hour + '_' + minute + '_' + second
    return time_filename

def initialize_logger(file_dir):
    logger = logging.getLogger()
    fhandler = logging.FileHandler(filename=file_dir, mode='a')
    formatter = logging.Formatter('%(asctime)s - %(message)s', "%Y-%m-%d %H:%M:%S")
    fhandler.setFormatter(formatter)
    logger.addHandler(fhandler)
    logger.setLevel(logging.INFO)
    return logger

def save_checkpoint(model_path, epoch, iteration, model, optimizer):
    state = {
        'epoch': epoch,
        'iter': iteration,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }

    torch.save(state, os.path.join(model_path, 'net_%depoch.pth' % epoch))