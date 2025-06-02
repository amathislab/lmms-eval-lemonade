import os
from datasets import load_dataset
from datetime import datetime
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict
from PIL import Image
import numpy as np
import lmms_eval.tasks._task_utils.file_utils as file_utils
from lmms_eval.utils import load_yaml_config

# CONFIG_PATH = "./parameter_config.yaml"
# config = load_yaml_config(CONFIG_PATH)
# MAX_NUM_FRAMES = config.get("max_num_frames")
MAX_NUM_FRAMES = 8

def load_video(video_file, start_frame, end_frame, max_num_frames=MAX_NUM_FRAMES):

    cap = cv2.VideoCapture(video_file)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Clamp frame bounds
    start_frame = max(0, start_frame)
    end_frame = min(end_frame, total_frames - 1)
    total_valid_frames = end_frame - start_frame + 1
    num_frames = min(max_num_frames, total_valid_frames)

    # Compute evenly spaced frame indices
    step = total_valid_frames / num_frames
    frame_indices = [int(start_frame + i * step) for i in range(num_frames)]

    frames = []
    for target_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        success, frame = cap.read()
        if not success:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb).convert("RGB")
        frames.append(pil_img)

    cap.release()
    return frames


def parse_options(options):
    # Define the option letters based on the number of options
    option_letters = [chr(ord("A") + i) for i in range(len(options))]

    # Check if the options are already appended with letters
    if all(option.startswith(f"{letter}.") for option, letter in zip(options, option_letters)):
        return "\n".join(options)

    # Otherwise, append option letters
    choices_str = "\n".join([f"{option_letter}. {option}" for option_letter, option in zip(option_letters, options)])
    return choices_str


def lemonade_doc_to_visual(doc):
    cache_dir = "./lemonade_cache"
    videos_dir = os.path.join(cache_dir, "videos")
    if not os.path.exists(videos_dir):
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")

    video_filename = doc["Clip"] + "_hololens.mp4"

    video_path = os.path.join(
        videos_dir,
        video_filename
    )

    if os.path.exists(video_path):
        start = int(doc["Start"])
        end = int(doc["End"])
        frames = load_video(video_path, start, end, max_num_frames=MAX_NUM_FRAMES)
    else:
        raise FileNotFoundError(f"Video file not found: {video_path}")

    return frames
    

def lemonade_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
        
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    
    question = "Question: " + doc["Question"]
    parsed_options = parse_options(eval(doc["Answers"]))
    choices = "Choices:\n" + parsed_options

    return f"{pre_prompt}{question}\n{choices}{post_prompt}"


def get_multi_choice_info(options):
    """
    Given the list of options for multiple choice question
    Return the index2ans and all_choices
    """
    assert isinstance(options, list), f"Expected list of options, got {type(options)}: {options}"

    start_chr = "A"
    all_choices = []
    index2ans = {}
    for i, option in enumerate(options):
        index2ans[chr(ord(start_chr) + i)] = option
        all_choices.append(chr(ord(start_chr) + i))

    return index2ans, all_choices


def parse_multi_choice_response(response, all_choices, index2ans):
    """
    Parse the prediction from the generated response.
    Return the predicted index e.g., A, B, C, D.
    """
    if response == "API Error":
        return "API Error"

    if response == "":
        return "Empty Response"

    # Step 1: Clean up punctuation from the response
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "  # Add space to avoid partial match
    # print(response)

    index_ans = True
    ans_with_brack = False
    ans_with_period = False
    ans_with_colon = False
    candidates = []

    # Step 2: If no candidates, look for choices with a period after (A. B. C. D.)
    for choice in all_choices:  # e.g., A. B. C. D.
        if f"{choice}." in response:
            candidates.append(choice)
            ans_with_period = True
    # Step 2.1: If no candidates, look for choices with a colon after (A: B: C: D:)
    for choice in all_choices:  # e.g., A: B: C: D:
        if f"{choice}:" in response:
            candidates.append(choice)
            ans_with_colon = True
    # Step 3: Look for choices with parentheses e.g., (A) (B) (C) (D)
    if len(candidates) == 0:
        for choice in all_choices:  # e.g., (A) (B) (C) (D)
            if f"({choice})" in response:
                candidates.append(choice)
                ans_with_brack = True
    # Step 4: If no candidates, look for choices with a space after (A B C D)
    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A B C D
            if f"{choice} " in response:
                candidates.append(choice)

    # Step 5: If no candidates and response has more than 5 tokens, try parsing based on content
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False  # It's content answer, not an index

    # Step 6: If still no candidates, set default to "A"
    if len(candidates) == 0:
        pred_index = "A"

    # Step 7: If multiple candidates found, use the one appearing last
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_period:
                for can in candidates:
                    index = response.rfind(f"{can}.")
                    start_indexes.append(index)
            elif ans_with_colon:
                for can in candidates:
                    index = response.rfind(f"{can}:")
                    start_indexes.append(index)
            elif ans_with_brack:
                for can in candidates:
                    index = response.rfind(f"({can})")
                    start_indexes.append(index)
            else:
                for can in candidates:
                    index = response.rfind(f" {can} ")
                    start_indexes.append(index)
        else:
            for can in candidates:
                index = response.lower().rfind(index2ans[can].lower())
                start_indexes.append(index)
        # Get the last one (max index)
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        # If only one candidate, use it
        pred_index = candidates[0]

    return pred_index


def lemonade_process_results(doc, results):
    pred = results[0]

    index2ans, all_choices = get_multi_choice_info(eval(doc["Answers"]))
    parsed_pred = parse_multi_choice_response(pred, all_choices, index2ans)

    acc = {"QID": doc["QID"], "category": doc["Category"], "subcategory": doc["Subcategory"], "difficulty": doc["Difficulty"], "answer": doc["Correct Answer"], "parsed_pred": parsed_pred, "original_pred": pred}
    return {"acc": acc}


def lemonade_aggregate_results(results):
    def compute_accuracy(grouped_results):
        acc_dict = {}
        for key, samples in grouped_results.items():
            correct = sum([r["parsed_pred"] == r["answer"] for r in samples])
            total = len(samples)
            acc = round(correct / total, 5) if total > 0 else 0.0
            stderr = round(np.sqrt(acc * (1 - acc) / total), 5) if total > 0 else 0.0
            acc_dict[key] = {
                "num": total,
                "acc": acc,
                "acc_stderr": stderr,
            }
        return acc_dict

    # Group results by category, subcategory, and difficulty
    qid_results = defaultdict(list)
    category_results = defaultdict(list)
    subcategory_results = defaultdict(list)
    difficulty_results = defaultdict(list)

    valid_results = [r for r in results if r["parsed_pred"] != "API Error"]

    for r in valid_results:
        qid_results[r["QID"]].append(r)
        category_results[r["category"]].append(r)
        subcategory_results[r["subcategory"]].append(r)
        difficulty_results[r["difficulty"]].append(r)

    # Compute accuracy
    qid_acc = compute_accuracy(qid_results)
    category_acc = compute_accuracy(category_results)
    subcategory_acc = compute_accuracy(subcategory_results)
    difficulty_acc = compute_accuracy(difficulty_results)

    # Overall accuracy
    total_correct = sum([r["parsed_pred"] == r["answer"] for r in valid_results])
    total = len(valid_results)
    overall_acc = round(total_correct / total, 5) if total > 0 else 0.0
    overall_stderr = round(np.sqrt(overall_acc * (1 - overall_acc) / total), 5) if total > 0 else 0.0

    # Print results
    print("\nResults:")

    print("\nAccuracy per QID:")
    for k, v in qid_acc.items():
        print(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)")

    print("\nAccuracy per Category:")
    for k, v in category_acc.items():
        print(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)")

    print("\nAccuracy per Subcategory:")
    for k, v in subcategory_acc.items():
        print(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)")

    print("\nAccuracy per Difficulty:")
    for k, v in difficulty_acc.items():
        print(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)")

    print(f"\nOverall Accuracy: {overall_acc} ± {overall_stderr} ({total} examples)")

    # Log to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = "/scratch/tashkovs/lemonade-output/logs/txt"
    output_path = os.path.join(output_folder, f"{timestamp}_category_results.txt")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "a") as f:
        f.write("-" * 40 + "\n")

        f.write("Accuracy per QID:\n")
        for k, v in qid_acc.items():
            f.write(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)\n")

        f.write("\nAccuracy per Category:\n")
        for k, v in category_acc.items():
            f.write(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)\n")

        f.write("\nAccuracy per Subcategory:\n")
        for k, v in subcategory_acc.items():
            f.write(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)\n")

        f.write("\nAccuracy per Difficulty:\n")
        for k, v in difficulty_acc.items():
            f.write(f"  {k}: {v['acc']} ± {v['acc_stderr']} ({v['num']} examples)\n")

        f.write(f"\nOverall Accuracy: {overall_acc} ± {overall_stderr} ({total} examples)\n")

        f.write("-" * 40 + "\n")

    print(f"Results logged to {output_path}")
        
    return overall_acc

