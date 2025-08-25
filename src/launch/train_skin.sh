export LD_LIBRARY_PATH=/usr/local/mpi/lib:$LD_LIBRARY_PATH
cd src
export WANDB_API_KEY=''
export HTTP_PROXY=''
export HTTPS_PROXY=''
export HARD=1
export CUDA_VISIBLE_DEVICES="0"
python train_skin_baseline.py \
    --train_data_list data/train_list.txt \
    --val_data_list data/val_list.txt \
    --batch_size 128 \
    --save_freq 20 \
    --learning_rate 0.0002 \
    --weight_decay 0.0001 \
    --data_root data \
    --model_name pct \
    --output_dir output/skin_baseline_1st_2  \
    --random_pose 1  \
    --wandb_project "skin-baseline" \
    --pretrained_model output/skin_baseline_1st_2/best_model.pkl \
    --wandb_run_name "x1pctnn_adv""$@"
