# 去掉原本的代码使用的数据增强部分，以及使用了固定的crop
cd /vol/lh/HSMS/CYformer_aelf2

python main.py \
  -dataset Pavia \
  --data_root /vol/lh/HSMS/Datasets \
  --scale_ratio 4 \
  --n_select_bands 4 \
  --image_size 128 \
  --n_epochs 1000 \
  --steps_per_epoch 64 \
  --lr 1e-4 \
  --seed 123 \
  --crop_coord_dir /vol/lh/HSMS/CYformer_aelf2/crop_coords \
  --model_path ./checkpoints

nohup python main.py \
  -dataset Pavia \
  --data_root /vol/lh/HSMS/Datasets \
  --scale_ratio 4 \
  --n_select_bands 4 \
  --image_size 128 \
  --n_epochs 1000 \
  --steps_per_epoch 64 \
  --lr 1e-4 \
  --seed 123 \
  --crop_coord_dir /vol/lh/HSMS/CYformer_aelf2/crop_coords \
  --model_path ./checkpoints > run1000.log 2>&1 &
[1] 3677527

nohup python main.py \
  -dataset Pavia \
  --data_root /vol/lh/HSMS/Datasets \
  --scale_ratio 4 \
  --n_select_bands 4 \
  --image_size 128 \
  --n_epochs 3000 \
  --steps_per_epoch 64 \
  --lr 1e-4 \
  --seed 123 \
  --crop_coord_dir /vol/lh/HSMS/CYformer_aelf2/crop_coords \
  --model_path ./checkpoints > run1000.log 2>&1 &
[2] 3680302

  python test.py \
  -dataset Pavia \
  --scale_ratio 4 \
  --n_select_bands 4 \
  --image_size 128 \
  --n_feats 90 \
  --depths 2 2 2 2 \
  --num_heads 6 6 6 6 \
  --pretrained_model_path /vol/lh/HSMS/CYformer_aelf2/checkpoints/CYformer_AELFCond/Pavia×4/2026_05_16_23_06_09/best.pth
  
  
/vol/lh/HSMS/CYformer_aelf2/checkpoints/CYformer_AELFCond/Pavia×4/2026_05_15_20_42_28/best.pth

average times: 10
test time(s): 0.10747475624084472

Dataset: Pavia
Arch: CYformer_AELFCond

RMSE:   2.203031;
PSNR:   41.270392;
ERGAS:  2.514300;
CC:     0.993957;
SAM:    3.290914;
SSIM:   0.715718;
UIQI:   0.993813;
  /vol/lh/HSMS/CYformer_aelf2/checkpoints/CYformer_AELFCond/Pavia×4/2026_05_16_23_05_13/best.pth
test time(s): 0.11095094680786133

Dataset: Pavia
Arch: CYformer_AELFCond

RMSE:   2.203031;
PSNR:   41.270392;
ERGAS:  2.514300;
CC:     0.993957;
SAM:    3.290914;
SSIM:   0.715718;
UIQI:   0.993813;

/vol/lh/HSMS/CYformer_aelf2/checkpoints/CYformer_AELFCond/Pavia×4/2026_05_16_23_06_09/best.pth
average times: 10
test time(s): 0.11214783191680908

Dataset: Pavia
Arch: CYformer_AELFCond

RMSE:   2.199965;
PSNR:   41.282488;
ERGAS:  2.516605;
CC:     0.993931;
SAM:    3.285750;
SSIM:   0.717618;
UIQI:   0.993800;