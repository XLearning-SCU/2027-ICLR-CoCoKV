import os
import json
import argparse

from metrics import (
    qa_f1_score,
    rouge_score,
    classification_score,
    retrieval_score,
    count_score,
    code_sim_score,
)

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None, help="if specified, we will load the model to generate the predictions.")
    parser.add_argument("--max_capacity_prompts", type=int, default=512, help="")
    parser.add_argument('--method', '--methods', dest='methods', nargs='+', default=['CoCoKV'], choices=['CoCoKV', 'cocokv'])
    parser.add_argument('--case_id', type=str, default='0', help="prediction filename suffix")
    parser.add_argument('--dataset', choices=sorted(dataset2metric), default=None, help="evaluate one task; default: all LongBench tasks")
    return parser.parse_args(args)

def scorer(dataset, predictions, answers, all_classes):
    total_score = 0.
    for (prediction, ground_truths) in zip(predictions, answers):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum"]:
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        total_score += score
    return round(100 * total_score / len(predictions), 2)

if __name__ == '__main__':
    args = parse_args()

    dataset_list = [
        "narrativeqa",
        "qasper",
        "multifieldqa_en",
        "hotpotqa",
        "2wikimqa",
        "musique",
        "gov_report",
        "qmsum",
        "multi_news",
        "trec",
        "triviaqa",
        "samsum",
        "passage_count",
        "passage_retrieval_en",
        "lcc",
        "repobench-p"
    ]

    results_list = [["dataset"]] + [[method] for method in args.methods]
    if args.dataset:
        dataset_list = [args.dataset]

    model_path = args.model_path
    model_path = model_path.lower()
    model_name = model_path.split("/")[-1]
    args.results_dir = os.path.join(args.results_dir, f"{model_name}_{args.max_capacity_prompts}")

    for dataset in dataset_list:

        results_list[0].append(dataset)

        for idx, method in enumerate(args.methods):
            try:
                args.method = method
                args.dataset = dataset
                args.eval_file = os.path.join(args.results_dir,dataset,f"{method}{args.case_id}.json")
                print(args.eval_file)

                scores = dict()
                predictions, answers = [], []
                with open(args.eval_file, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            data = json.loads(line)
                            predictions.append(data["pred"])
                            answers.append(data["answers"])
                            all_classes = data["all_classes"]
                        except:
                            print("error")
                score = scorer(args.dataset, predictions, answers, all_classes)
                scores[args.dataset] = score
                output_dir = os.path.dirname(args.eval_file)

                results_list[idx+1].append(score)

                with open(os.path.join(output_dir, "metrics.json"), "w") as f:
                    json.dump(scores, f, ensure_ascii=False, indent=4)

                print(f"dataset {args.dataset} method {args.method} scores {scores}")
            except:

                results_list[idx+1].append(-1)

                print(f"dataset {args.dataset} method {args.method} scores {None}")

    import csv

    with open(os.path.join(args.results_dir,f"results.csv"), 'w') as fp:
        writer = csv.writer(fp)
        writer.writerows(results_list)
