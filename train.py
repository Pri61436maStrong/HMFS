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