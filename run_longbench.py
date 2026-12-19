import os
import json
import random
import argparse

import numpy as np
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import datetime


datasets = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", \
            "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum", \
            "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]


dataset2maxlen = {
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "gov_report": 512,
    "qmsum": 512,
    "multi_news": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "passage_count": 32,
    "passage_retrieval_en": 32,
    "lcc": 64,
    "repobench-p": 64
}


# 正常prompt
model2prompt = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question as concisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story as concisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n"
}


qwen_answer_only_instruction = (
    "You are a strict answer-only system. Return only the final answer requested by the task. "
    "Do not write labels such as Explanation or Note. Do not provide reasoning, justification, caveats, or extra text. "
    "Stop immediately after the answer."
)
qwen_answer_only_suffix = (
    "\n\nFor this Qwen model, output only the final answer. "
    "Do not explain. Do not write Explanation or Note. Stop immediately after the answer.\n"
)
qwen_model2prompt = {
    name: qwen_answer_only_instruction + "\n\n" + prompt + qwen_answer_only_suffix
    for name, prompt in model2prompt.items()
}
qwen_model2prompt.update({
    "lcc": "Complete the code below. Return only the exact next line of code. Do not explain, do not use Markdown, and do not include any reasoning.\n\n{context}\nNext line of code:",
    "repobench-p": "Complete the code below. Return only the exact code completion. Do not explain, do not use Markdown, and do not include any reasoning.\n\n{context}{input}\nNext line of code:",
})


model2maxlen = {
    "llama3": 7950,
    "llama-3": 7950,
    "mistral": 31500,
    "qwen": 32768
}


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def build_qwen_chat_prompt(tokenizer, prompt):
        messages = [
            {
                "role": "system",
                "content": qwen_answer_only_instruction,
            },
            {"role": "user", "content": prompt},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main(args):


    print("Loading data...")

    test_data = []

    prompts = []
    inputs = []
    contexts = []
    answerss = []
    lengths = []
    datasets = []
    languages = []
    all_classess = []
    _ids = []

    input_max_len = 0

    model_path = args.model_path.lower()


    for key in model2maxlen:
        if key in model_path:
            model_max_len = model2maxlen[key]


    output_max_len = args.max_new_tokens if args.max_new_tokens is not None else dataset2maxlen[args.dataset]
    input_model_max_len = max(1, model_max_len - output_max_len)

    # 增加一个prompt属性，并记录样本长度
    with open(args.data_file) as fp:
        for line in fp:
            example = json.loads(line)

            length = example["length"]
            if length > input_max_len: input_max_len = length

            if "qwen" in args.model_path.lower():
                template = qwen_model2prompt[args.dataset]
            else:
                template = model2prompt[args.dataset]
            prompt = template.format(**example)

            if "qwen" in args.model_path.lower() and args.use_chat_format:
                prompt = build_qwen_chat_prompt(tokenizer, prompt)

            example["prompt"] = prompt

            test_data.append(example)

    print(f"Max Length is {input_max_len}")

    if args.max_num_examples and len(test_data) > args.max_num_examples:
        if args.sample_method == "random":
            test_data = random.sample(test_data, args.max_num_examples)
        elif args.sample_method == "topk":
            test_data = test_data[:args.max_num_examples]


    for example in test_data:

        prompts.append(example["prompt"])
        inputs.append(example["input"])
        contexts.append(example["context"])
        answerss.append(example["answers"])
        lengths.append(example["length"])
        datasets.append(example["dataset"])
        languages.append(example["language"])
        all_classess.append(example["all_classes"])
        _ids.append(example["_id"])

    print("Finish loading model and tokenizer")

    model_name = model_path.split("/")[-1]

    os.makedirs(os.path.join(args.save_dir, f"{model_name}_{args.max_capacity_prompts}", args.dataset), exist_ok=True)

    fout = open(os.path.join(args.save_dir, f"{model_name}_{args.max_capacity_prompts}", args.dataset, f"{args.method}{args.case_id}.json"), "w")


    for i in tqdm(range(0, len(prompts), args.eval_batch_size)):

        batch_prompts = prompts[i:i+args.eval_batch_size]
        batch_inputs = inputs[i:i+args.eval_batch_size]
        batch_contexts = contexts[i:i+args.eval_batch_size]
        batch_answerss = answerss[i:i+args.eval_batch_size]
        batch_lengths = lengths[i:i+args.eval_batch_size]

        batch_datasets = datasets[i:i+args.eval_batch_size]
        batch_languages = languages[i:i+args.eval_batch_size]
        batch_all_classess = all_classess[i:i+args.eval_batch_size]
        batch__ids = _ids[i:i+args.eval_batch_size]

        tokenized_prompts = tokenizer(batch_prompts, padding="longest", return_tensors="pt", add_special_tokens=True).to('cuda')
        batch_input_ids = tokenized_prompts.input_ids
        attention_mask = tokenized_prompts.attention_mask

        if len(batch_input_ids[0]) > input_model_max_len:
            half = int(input_model_max_len / 2)
            batch_input_ids = torch.cat(
                [batch_input_ids[:, :half], batch_input_ids[:, -half:]],
                dim=1,
            )
            attention_mask = torch.cat(
                [attention_mask[:, :half], attention_mask[:, -half:]],
                dim=1,
            )
            tokenized_prompts["input_ids"] = batch_input_ids
            tokenized_prompts["attention_mask"] = attention_mask

        if args.max_capacity_prompts != -1:
            max_capacity_prompts = args.max_capacity_prompts
        elif args.max_capacity_prompts_ratio != -1:
            max_capacity_prompts = round(batch_input_ids.shape[1] * args.max_capacity_prompts_ratio)


        if args.method.lower() == "cocokv":
            window_sizes = 8
            kernel_sizes = 7
            pooling = "maxpool"

            layers = len(model.model.layers)
            # check if window_sizes is a list
            if not isinstance(window_sizes, list):
                window_sizes = [window_sizes] * layers
            if not isinstance(max_capacity_prompts, list):
                max_capacity_prompts = [max_capacity_prompts] * layers
            if not isinstance(kernel_sizes, list):
                kernel_sizes = [kernel_sizes] * layers
            for k in range(layers):
                model.model.layers[k].self_attn.config.window_size = window_sizes[k]
                model.model.layers[k].self_attn.config.max_capacity_prompt = max_capacity_prompts[k]
                model.model.layers[k].self_attn.config.kernel_size = kernel_sizes[k]
                model.model.layers[k].self_attn.config.pooling = pooling

        generation_inputs = tokenized_prompts

        context_length = batch_input_ids.shape[-1]
        output = model.generate(
            **generation_inputs,
            output_attentions = args.output_attentions,
            max_new_tokens=output_max_len,
            num_beams=1,
            do_sample=False,
            temperature=0.3,
            min_length=context_length+1,
            eos_token_id=[tokenizer.eos_token_id]
        )

        batch_outputs =tokenizer.batch_decode([output[0][context_length:]], skip_special_tokens=True)


        batch_generations = batch_outputs

        torch.cuda.empty_cache()


        for j in range(args.eval_batch_size):

            example = {}

            example["prompt"] = batch_prompts[j]
            example["input"] = batch_inputs[j]
            example["context"] = batch_contexts[j]
            example["answers"] = batch_answerss[j]
            example["pred"] = batch_generations[j]
            example["length"] = batch_lengths[j]

            example["dataset"] = batch_datasets[j]
            example["language"] = batch_languages[j]
            example["all_classes"] = batch_all_classess[j]
            example["_id"] = batch__ids[j]

            fout.write(json.dumps(example) + "\n")


if __name__ == "__main__":


    start_time = datetime.datetime.now()
    print("开始时间:", start_time.strftime("%Y-%m-%d %H:%M:%S"))

    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42, help="")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--save_dir", type=str, default="")

    parser.add_argument("--model_name", type=str, default=None, help="if specified, we will load the model to generate the predictions.")
    parser.add_argument("--model_path", type=str, default=None, help="if specified, we will load the model to generate the predictions.")
    parser.add_argument("--use_fast_tokenizer", type=bool, default=True, help="")
    parser.add_argument("--output_attentions", type=bool, default=False, help="")

    parser.add_argument("--max_num_examples", type=int, default=None, help="maximum number of examples to evaluate per task.")
    parser.add_argument("--sample_method", type=str, default="topk", choices=["random", "topk"], help="how to sample the examples.")

    parser.add_argument("--max_new_tokens", type=int, default=None, help="")

    parser.add_argument("--eval_batch_size", type=int, default=1, help="batch size for evaluation.")

    parser.add_argument("--use_cache", type=bool, default=True, help="")
    parser.add_argument("--attn_implementation", type=str,  default="flash_attention_2", choices=["flash_attention_2"])
    parser.add_argument("--method", type=str,  default="CoCoKV", choices=["CoCoKV", "cocokv"])
    parser.add_argument("--max_capacity_prompts", type=int, default=512, help="")
    parser.add_argument("--max_capacity_prompts_ratio", type=float, default=-1, help="")

    parser.add_argument(
        "--use_chat_format",
        action="store_true",
        help="If given, we will use the chat format for the prompts."
    )
    parser.add_argument("--diversity_weight", type=float, default=None, help="diversity weight for CoCoKV (overrides default)")
    parser.add_argument("--oversample_factor", type=float, default=None, help="oversample factor for CoCoKV (overrides default)")
    parser.add_argument("--consensus_ratio", type=float, default=None, help="consensus ratio for CoCoKV (overrides default)")
    parser.add_argument("--value_norm", type=int, default=0, help="unused by CoCoKV")
    parser.add_argument("--span_k", type=int, default=1, help="span size")
    parser.add_argument("--case_id", type=str, default="0", help="case id used to name the output file (e.g. 5,6,7,8)")

    args = parser.parse_args()

    if args.dataset:
        if args.dataset not in datasets:
            parser.error(f"Unsupported dataset: {args.dataset}")
        datasets = [args.dataset]
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("max_new_tokens must be positive")

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=args.use_fast_tokenizer,
        padding_side="left"
    )


    from pyramidkv.monkeypatch import replace_llama, replace_mistral, replace_qwen2
    if "qwen" in args.model_path.lower():
        replace_qwen2(args.method.lower())
    else:
        replace_llama(args.method.lower())
        replace_mistral(args.method.lower())

    model_dtype = "auto" if "qwen" in args.model_path.lower() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
        device_map="auto",
        use_cache=args.use_cache,
        attn_implementation=args.attn_implementation
    )
    if "qwen" in args.model_path.lower():
        first_attn = model.model.layers[0].self_attn
        first_forward = getattr(first_attn.forward, "__func__", first_attn.forward)
        print(f"Qwen2 runtime attention: {first_attn.__class__.__name__}.forward -> {getattr(first_forward, '__qualname__', first_forward)}")
        first_forward_name = getattr(first_forward, "__qualname__", "")
        patched_qwen2_forward = (
            "qwen2_attn_forward" in first_forward_name
        )
        if not patched_qwen2_forward:
            raise RuntimeError(
                f"Qwen2 KV compression was not patched into the runtime attention class: "
                f"{first_attn.__class__.__name__}.forward -> {first_forward_name}"
            )

    if args.diversity_weight is not None:
        model.config.diversity_weight = args.diversity_weight
    if args.oversample_factor is not None:
        model.config.oversample_factor = args.oversample_factor

    if args.consensus_ratio is not None:
        model.config.consensus_ratio = args.consensus_ratio

    if args.value_norm is not None:
        model.config.value_norm = args.value_norm
    if args.span_k is not None:
        model.config.span_k = args.span_k


    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id


    model.eval()

    save_dir = args.save_dir


    max_capacity_prompts = args.max_capacity_prompts

    for idx, dataset in enumerate(datasets):

        print(f"Working on max_capacity_prompts {args.max_capacity_prompts} dataset {dataset} - {idx + 1}/{len(datasets)}")

        args.dataset = dataset

        args.data_file = f"data/LongBench/{args.dataset}.jsonl"

        main(args)


    end_time = datetime.datetime.now()
    print("结束时间:", end_time.strftime("%Y-%m-%d %H:%M:%S"))
    run_time = end_time - start_time
    print("运行时长:", run_time)
    total_seconds = int(run_time.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    print(f"本次任务运行时间：{hours}小时{minutes}分钟{seconds}秒")
