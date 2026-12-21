export CUDA_VISIBLE_DEVICES=$1

method=$2
attn_implementation=$4
source_path=$5
model_path=$6
save_dir=${source_path}"results_long_bench" # path to result save_dir

for max_capacity_prompts in 64 128 256 512 1024
do
python3 run_longbench.py \
    --method ${method} \
    --model_path "${model_path}" \
    --max_capacity_prompts ${max_capacity_prompts} \
    --attn_implementation ${attn_implementation} \
    --save_dir "${save_dir}" \
    --use_cache True \
    --diversity_weight 0.5 \
    --oversample_factor 3 \
    --consensus_ratio 0.4 \
    --span_k 1
done
