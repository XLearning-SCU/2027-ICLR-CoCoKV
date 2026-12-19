export CUDA_VISIBLE_DEVICES=0

max_capacity_prompts=64
attn_implementation="flash_attention_2"
source_path="results/"

model_path="meta-llama/Meta-Llama-3-8B-Instruct"
save_dir=${source_path}"long_bench" # path to result save_dir

python3 eval.py \
    --results_dir "${save_dir}" \
    --model_path "${model_path}" \
    --max_capacity_prompts ${max_capacity_prompts} \
    --method CoCoKV \
    --case_id 1
