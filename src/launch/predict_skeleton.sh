export HARD=1
export LD_LIBRARY_PATH=/usr/local/mpi/lib:$LD_LIBRARY_PATH
python predict_skeleton.py \
    --predict_data_list data/test_list.txt \
    --data_root data \
    --model_name ptcnn_adv \
    --model_type enhanced \
    --pretrained_model '' \
    --predict_output_dir predict \
    --batch_size 16
