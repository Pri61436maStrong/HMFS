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

            
    elapsed = time.time() - t0
    print(f"[Done] best_psnr:{best_psnr:.4f} at epoch {best_epoch} | time(s): {elapsed:.1f}")
    print(f"[Info] Model size: {num_params_m:.3f}M")


if __name__ == "__main__":
    main()