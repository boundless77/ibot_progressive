cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fsfm



# 换成此次新训练的 Stage1 checkpoint，不能使用旧 decoder 权重。
STAGE1_CKPT="/mnt/data/fuanlan/project/ibot_progressive/outputs/ms1mv3_stage1/xxx/checkpoint.pth"


CUDA_VISIBLE_DEVICES=0,1 torchrun --nnodes=1 --nproc_per_node=2 --rdzv_backend=static --master_addr=127.0.0.1 --master_port=29501 \
    tools/finetune_arcface.py --config configs/ms1mv3_stage2_online.json --checkpoint "$STAGE1_CKPT"  --batch_size 256 --num_workers 8 \
    --verbose 2000 --output /mnt/data/fuanlan/project/ibot_progressive/outputs/ms1mv3_stage2
