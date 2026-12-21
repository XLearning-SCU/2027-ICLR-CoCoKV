export CUDA_VISIBLE_DEVICES=0

attn_implementation="flash_attention_2"
TAG=test
model_name="meta-llama/Meta-Llama-3-8B-Instruct"

METHOD='cocokv'
MAX_CAPACITY_PROMPT=64

python3 run_needle_in_haystack.py \
  --s_len 1000 \
  --e_len 8001 \
  --model_provider LLaMA3 \
  --model_name "$model_name" \
  --attn_implementation $attn_implementation \
  --step 100 \
  --method $METHOD \
  --max_capacity_prompt $MAX_CAPACITY_PROMPT \
  --oversample_factor 3 \
  --diversity_weight 0.5 \
  --value_norm 0 \
  --consensus_ratio 0.4 \
  --span_k 1 \
  --model_version LlaMA3_${METHOD}_${MAX_CAPACITY_PROMPT}_${TAG}_1
