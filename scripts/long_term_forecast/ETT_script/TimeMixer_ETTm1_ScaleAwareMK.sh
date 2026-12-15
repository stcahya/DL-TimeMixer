export CUDA_VISIBLE_DEVICES=0

# Otomatis deteksi Python dari .venv Windows (Git Bash / WSL) atau python/python3 (Linux/Colab/Kaggle)
if [ -x "./.venv/Scripts/python.exe" ]; then
  PYTHON_CMD="./.venv/Scripts/python.exe"
  NUM_WORKERS=0
elif command -v python >/dev/null 2>&1; then
  PYTHON_CMD="python"
  NUM_WORKERS=2
else
  PYTHON_CMD="python3"
  NUM_WORKERS=2
fi

model_name=TimeMixer

seq_len=96
e_layers=2
down_sampling_layers=3
down_sampling_window=2
learning_rate=0.01
d_model=16
d_ff=32
batch_size=128
train_epochs=10
patience=10
itr=3

for pred_len in 96 192 336 720
do
  $PYTHON_CMD -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTm1.csv \
    --model_id ETTm1_${seq_len}_${pred_len} \
    --model $model_name \
    --data ETTm1 \
    --features M \
    --seq_len $seq_len \
    --label_len 0 \
    --pred_len $pred_len \
    --e_layers $e_layers \
    --enc_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --itr $itr \
    --d_model $d_model \
    --d_ff $d_ff \
    --batch_size $batch_size \
    --learning_rate $learning_rate \
    --train_epochs $train_epochs \
    --patience $patience \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_method avg \
    --down_sampling_window $down_sampling_window \
    --decomp_method scale_aware_masked_mk \
    --mk_kernels 5 13 25 49 \
    --mk_temp 0.5 \
    --num_workers $NUM_WORKERS \
    --comment 'exp3b_scale_aware_mk'
done
