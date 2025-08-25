CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
mpirun -np 8 -x PATH -x LD_LIBRARY_PATH \
python train_skeleton.py \
    --train_data_list data/train_list.txt \
    --val_data_list data/val_list.txt \
    --batch_size 128 \
    --epochs 100 \
    --learning_rate 0.001 \
    --weight_decay 0.0001 \
    --momentum 0.9 \
    --optimizer adam \
    --symmetry_type structure \
    --data_root data \
    --model_name pct \
    --output_dir output/skeleton \
    "$@"
