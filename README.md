# CoCoKV

Run the commands below from the directory containing `run_longbench.py`. Edit the arguments in the corresponding shell script to change an experiment.

## Setup

Use Python 3.10 with an NVIDIA GPU. The commands below use the CUDA 12.1 build of PyTorch.

```bash
python3 -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python3 -m pip install -r requirements.txt
python3 -m pip install flash-attn==2.8.3 --no-build-isolation
```

Place [LongBench](https://github.com/Zefan-Cai/PyramidKV/tree/ffac1607dadba931c909aa6ec423d12d84623be8/data/LongBench) JSONL files in `data/LongBench/` and [Paul Graham essays](https://github.com/Zefan-Cai/PyramidKV/tree/ffac1607dadba931c909aa6ec423d12d84623be8/data/PaulGrahamEssays) in `data/PaulGrahamEssays/`. The single-task example below needs only `data/LongBench/qasper.jsonl`. If you already have the datasets in `../data/`, copy them with these commands.

```bash
mkdir -p data/LongBench data/PaulGrahamEssays
for task in narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique gov_report qmsum \
            multi_news trec triviaqa samsum passage_count passage_retrieval_en lcc repobench-p
do
    cp "../data/LongBench/$task.jsonl" data/LongBench/
done
cp ../data/PaulGrahamEssays/*.txt data/PaulGrahamEssays/
```

Set `CUDA_VISIBLE_DEVICES` at the top of each script. The scripts use Hugging Face model IDs. For local checkpoints, edit `model_path` in the LongBench scripts or `model_name` in `run_neddle.sh`. Keep `Llama-3`, `Mistral` or `Qwen` in the path so the runner selects the correct model settings.

## LongBench

```bash
bash run_longbench_1.sh           # Llama-3-8B-Instruct
bash run_longbench_mistral.sh     # Mistral-7B-Instruct-v0.2
bash run_longbench_qwen2.sh       # Qwen2.5-7B-Instruct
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

## Changing CoCoKV parameters

| Parameter | Main run | Where to edit |
| --- | ---: | --- |
| Cache budget | 64 | LongBench uses `max_capacity_prompts` and `--max_capacity_prompts`. NIAH uses `MAX_CAPACITY_PROMPT` and `--max_capacity_prompt`. The budget includes the observation window. |
| Consensus ratio α | 0.4 | Set `--consensus_ratio`. Sweep from 0.1 to 0.6 in steps of 0.1. Use `0` to disable consensus. |
| Oversampling factor γ | 3 | Set `--oversample_factor`. Sweep from 2 to 4 in steps of 0.5 on LongBench. NIAH takes an integer. |
| Completeness weight λ | 0.5 | Set `--diversity_weight`. Sweep from 0.3 to 0.7 in steps of 0.1. Use `0` to disable completeness. |
| Observation window | 8 | Edit `this_window_size` in `init_cocokv` in [pyramidkv/pyramidkv_utils.py](pyramidkv/pyramidkv_utils.py). Keep it smaller than the budget. |
| Pooling | Max, width 7 | Edit `this_pooling` and `this_kernel_size` in the same function. |
| Span | 1 | Keep `--span_k 1` for the paper experiments. |

When calling Python directly, pass all three parameters α, γ and λ and set `--span_k 1`. The scripts retain `--value_norm 0` for compatibility. CoCoKV ignores this flag.

For the ablation without either component, set both `--consensus_ratio 0` and `--diversity_weight 0`. Change `--case_id` for each LongBench setting at the same budget to avoid overwriting `CoCoKV<case_id>.json`.

- `bash run_longbench.sh` runs the Llama variant with α = 0.3 and case ID 2.
- `bash run_longbench_mistral_1.sh` and `bash run_longbench_qwen2_1.sh` run γ = 2 and 2.5 with case IDs 2 and 3.
- For the Llama budget sweep, run `bash scripts/scripts_longBench/eval_methods.sh 0 CoCoKV 64 flash_attention_2 ./ meta-llama/Meta-Llama-3-8B-Instruct`. Edit the budget list in the script. It writes to `results_long_bench/` with case ID 0.

The original `my_plot*.py` scripts read the arrays at the top of each file. Replace those arrays with your own measurements before plotting.
