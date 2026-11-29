cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fsfm

CUDA_VISIBLE_DEVICES=0,1 torchrun --nnodes=1 --nproc_per_node=2 --rdzv_backend=static --master_addr=127.0.0.1 --master_port=29500 \
    run_train.py --config configs/ms1mv3_stage1.json --batch_size_per_gpu 256 --num_workers 8 \
    --output_dir /mnt/data/fuanlan/project/ibot_progressive/outputs/ms1mv3_stage1
