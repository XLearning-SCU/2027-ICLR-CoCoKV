export CUDA_VISIBLE_DEVICES=0

method="CoCoKV"
max_capacity_prompts=64
attn_implementation="flash_attention_2"
source_path="results/"
model_path="meta-llama/Meta-Llama-3-8B-Instruct"
save_dir=${source_path}"long_bench" # path to result save_dir

python3 run_longbench.py \
    --method ${method} \
    --model_name "Llama-3-8B-Instruct" \
    --model_path "${model_path}" \
    --max_capacity_prompts ${max_capacity_prompts} \
    --attn_implementation ${attn_implementation} \
    --save_dir "${save_dir}" \
    --use_cache True \
    --diversity_weight 0.5 \
    --oversample_factor 3 \
    --consensus_ratio 0.3 \
    --case_id 2
