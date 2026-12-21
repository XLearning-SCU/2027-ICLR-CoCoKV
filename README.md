# CoCoKV


This repository contains the code for the ICLR 2027 paper:

**CoCoKV: Consensus- and Completeness-Aware KV Cache Compression for LLM Inference**

<p align="center">
  <img src="figure 1.png" width="90%">
</p>

<!-- <img src="figure 2.png" width="70%"> -->

We sincerely thank [PyramidKV](https://github.com/Zefan-Cai/PyramidKV) for their excellent open-source implementation.

Run the commands below from the directory containing `run_longbench.py`. Edit the arguments in the corresponding shell script to change an experiment.

## Setup

Use Python 3.10 with an NVIDIA GPU. The commands below use the CUDA 12.1 build of PyTorch.

```bash
python3 -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python3 -m pip install -r requirements.txt
python3 -m pip install flash-attn==2.8.3 --no-build-isolation
```

Place [LongBench](https://github.com/Zefan-Cai/PyramidKV/tree/ffac1607dadba931c909aa6ec423d12d84623be8/data/LongBench) JSONL files in `data/LongBench/` and [Paul Graham essays](https://github.com/Zefan-Cai/PyramidKV/tree/ffac1607dadba931c909aa6ec423d12d84623be8/data/PaulGrahamEssays) in `data/PaulGrahamEssays/`.


## LongBench

```bash
bash run_longbench.sh           # Llama-3-8B-Instruct
```

Each script runs the 16 tasks listed in [run_longbench.py](run_longbench.py). To try one example and score it, run both commands with matching model, budget and case ID.

```bash
model_path="meta-llama/Meta-Llama-3-8B-Instruct"
python3 run_longbench.py --method CoCoKV --model_path "$model_path" \
    --dataset qasper --max_num_examples 1 --save_dir results/quick \
    --attn_implementation flash_attention_2 --use_cache True \
    --max_capacity_prompts 64 --consensus_ratio 0.4 \
    --oversample_factor 3 --diversity_weight 0.5 --span_k 1 --case_id 1

python3 eval.py --method CoCoKV --model_path "$model_path" \
    --dataset qasper --results_dir results/quick \
    --max_capacity_prompts 64 --case_id 1
```

For a full run, set `model_path`, `save_dir`, `max_capacity_prompts` and `--case_id` in [eval_longbench.sh](eval_longbench.sh) to match the generation script, then run `bash eval_longbench.sh`. Llama and Mistral use `results/long_bench`. Qwen uses `results/long_bench_qwen2` and needs `--use_chat_format` during generation.

Omit `--dataset` to run all tasks. Use `--max_num_examples N` with `--sample_method topk` for the first N examples or `--sample_method random --seed 42` for a random subset. Keep `--eval_batch_size 1`. To override the per-task generation limit, pass `--max_new_tokens N`. Each evaluation writes `results.csv` under `<save_dir>/<lowercase_model_name>_<budget>/`. Save a copy before evaluating another case at the same budget.



## Needle-in-a-Haystack

Check that `data/PaulGrahamEssays/` contains nonempty `.txt` files before launching. The context reader keeps looping until it has enough text.

```bash
bash run_neddle.sh
mkdir -p results_needle/img
python3 scripts/scripts_needle/visualize.py
```

In [run_neddle.sh](run_neddle.sh), change `--s_len`, `--e_len` and `--step` to select context lengths. The supplied values `1000`, `8001` and `100` test 1,000 through 8,000 tokens. Set `document_depth_percent_intervals` in [run_needle_in_haystack.py](run_needle_in_haystack.py) to change the number of depths (10 by default). Use a new `TAG` for a new run. Set `FOLDER_PATH` in the visualization script to the matching `results_needle/results/<model_version>/` directory, including the trailing slash.


