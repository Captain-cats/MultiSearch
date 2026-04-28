import argparse
import json
import logging
import os
import pickle
import random
import requests
import yaml
from typing import Any, Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_api_config(config_path: str) -> dict[str, Any]:
    """Load API configuration from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config.get("api", {})


def get_jina_embeddings(
    texts: list[str], task: str, jina_config: dict[str, str]
) -> np.ndarray:
    """Get embeddings from Jina AI API."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {jina_config['api_key']}",
    }
    input_data = [{"text": text} for text in texts]
    data = {
        "model": jina_config["embeddings_model"],
        "task": task,
        "input": input_data,
    }
    try:
        response = requests.post(
            jina_config["embeddings_url"], headers=headers, json=data
        )
        response = response.json()
        embeddings = [item["embedding"] for item in response["data"]]
        return np.array(embeddings)
    except Exception as e:
        logger.error(f"Failed to get Jina embeddings: {e}")
        return np.array([])


def load_prompt_template(template_path: str) -> str:
    """Load prompt template from file."""
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


def create_chat_prompt(
    task: str,
    prompt_template: str,
    tools: Optional[list[dict[str, str]]] = None,
    content: Optional[str] = None,
) -> list[dict[str, str]]:
    """
    Create prompt in HuggingFace chat template format.
    """
    prompt_text = prompt_template.replace("{task}", task)

    if tools:
        tools_str = json.dumps(
            [
                {"name": tool["name"], "description": tool["description"]}
                for tool in tools
            ],
            indent=2,
            ensure_ascii=False,
        )
        prompt_text = prompt_text.replace("{tools}", tools_str)

    if content:
        prompt_text = prompt_text.replace("{content}", content)

    return [{"role": "user", "content": prompt_text}]


def get_distractors(
    reference_apis: list[str],
    all_apis: list[dict[str, str]],
    api_embeddings: np.ndarray,
    top_k: int = 10,
) -> list[dict[str, str]]:
    ref_indices = [i for i, api in enumerate(all_apis) if api["name"] in reference_apis]
    ref_emb = np.mean(api_embeddings[ref_indices], axis=0)
    sims = np.dot(api_embeddings, ref_emb) / (
        np.linalg.norm(api_embeddings, axis=1) * np.linalg.norm(ref_emb)
    )
    sorted_indices = np.argsort(sims)[::-1]

    selected_indices = []
    for idx in sorted_indices:
        if len(selected_indices) >= (top_k - len(reference_apis)):
            break
        if all_apis[idx]["name"] not in reference_apis:
            selected_indices.append(idx)

    final_tools = [all_apis[i] for i in ref_indices] + [
        all_apis[i] for i in selected_indices
    ]
    random.shuffle(final_tools)
    return final_tools


def prepare_verl_dataset(
    train_data_path: str,
    search_api_path: str,
    cache_urls_path: str,
    embeddings_path: str,
    output_dir: str,
    prompt_dir: str,
    config_path: str,
):
    """
    Prepare complete VERL dataset in Parquet format.
    """
    logger.info("Loading data...")

    with open(train_data_path, "r", encoding="utf-8") as f:
        train_val_tasks = json.load(f)

    random.seed(42)
    random.shuffle(train_val_tasks)
    split_index = int(len(train_val_tasks) * 8 / 9)
    train_tasks = train_val_tasks[:split_index]
    val_tasks = train_val_tasks[split_index:]
    logger.info(f"Data split: Train {len(train_tasks)}, Val {len(val_tasks)}")

    with open(search_api_path, "r", encoding="utf-8") as f:
        search_apis = json.load(f)

    # Load embeddings
    api_embeddings = None
    if os.path.exists(embeddings_path):
        with open(embeddings_path, "rb") as f:
            api_embeddings = pickle.load(f)
        logger.info(f"Loaded API embeddings from {embeddings_path}")

    if api_embeddings is None:
        logger.info("Generating API embeddings...")
        api_config = load_api_config(config_path)
        jina_config = api_config.get("jina", {})

        if not jina_config:
            raise ValueError("Jina configuration not found in API config")

        api_descriptions = [
            api.get("name", "") + "\n" + api.get("description", "")
            for api in search_apis
        ]

        api_embeddings = get_jina_embeddings(
            api_descriptions, task="retrieval.passage", jina_config=jina_config
        )

        if api_embeddings.size == 0:
            raise RuntimeError("Failed to generate API embeddings")
        with open(embeddings_path, "wb") as f:
            pickle.dump(api_embeddings, f)
        logger.info(f"Saved API embeddings to {embeddings_path}")

    # Load cache urls
    cache_urls = {}
    with open(cache_urls_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            cache_urls[item["url"]] = item["content"]
    logger.info(f"Loaded {len(cache_urls)} cached URLs")

    # Load templates
    desc_template = load_prompt_template(
        os.path.join(prompt_dir, "generate_description.txt")
    )

    select_template = load_prompt_template(
        os.path.join(prompt_dir, "select_interface.txt")
    )

    final_template = load_prompt_template(os.path.join(prompt_dir, "final_answer.txt"))

    def process_tasks(tasks, data_source_prefix):
        samples = []
        for task_data in tasks:
            task = task_data["task"]
            reference_apis = task_data["reference_apis"]
            reference_urls = task_data["reference_urls"]
            reference_answer = task_data["reference_answer"]
            id = task_data["id"]

            # === Type 1: Tool Description ===
            prompt_type1 = create_chat_prompt(task=task, prompt_template=desc_template)
            data = {
                "data_source": f"{data_source_prefix}_type1",
                "prompt": prompt_type1,
                "ability": "tool_description",
                "reward_model": {"style": "model", "ground_truth": ""},
                "extra_info": {
                    "id": id,
                    "task": task,
                    "reference_apis": reference_apis,
                },
            }
            samples.append(data)

            # === Type 2: Interface Selection ===
            tools_subset = get_distractors(
                reference_apis, search_apis, api_embeddings, top_k=10
            )
            prompt_type2 = create_chat_prompt(
                task=task, prompt_template=select_template, tools=tools_subset
            )
            data = {
                "data_source": f"{data_source_prefix}_type2",
                "prompt": prompt_type2,
                "ability": "interface_selection",
                "reward_model": {"style": "model", "ground_truth": ""},
                "extra_info": {
                    "id": id,
                    "task": task,
                    "reference_apis": reference_apis,
                    "reference_answer": reference_answer,
                },
            }
            samples.append(data)

            # === Type 3: Final Answer ===
            reference_contents = []
            total_len = 0
            MAX_TOTAL_LEN = 10240  # Limit total length
            MAX_PAGE_LEN = 1024  # Limit per page
            for index, url in enumerate(reference_urls, 1):
                if url not in cache_urls:
                    continue
                page_content = cache_urls[url][:MAX_PAGE_LEN]
                if page_content.strip() == "":
                    continue
                reference_contents.append(page_content)
                total_len += len(page_content)
                if total_len > MAX_TOTAL_LEN:
                    break

            combined_content = ""
            for index, contents in enumerate(reference_contents, 1):
                combined_content += f"\nPage Content {index}:\n{contents}\n"
            combined_content = combined_content[:MAX_TOTAL_LEN]

            prompt_type3 = create_chat_prompt(
                task=task, prompt_template=final_template, content=combined_content
            )
            data = {
                "data_source": f"{data_source_prefix}_type3",
                "prompt": prompt_type3,
                "ability": "final_answer",
                "reward_model": {
                    "style": "model",
                    "ground_truth": "",
                },
                "extra_info": {
                    "id": id,
                    "task": task,
                    "reference_answer": reference_answer,
                },
            }
            samples.append(data)

        return samples

    logger.info("Processing training tasks...")
    train_samples = process_tasks(train_tasks, "train")

    average = []
    for sample in train_samples:
        average.append(len(sample["prompt"][0]["content"]))
    print("Average prompt length:", sum(average) / len(average))
    print("Max prompt length:", max(average))

    logger.info("Processing validation tasks...")
    val_samples = process_tasks(val_tasks, "valid")

    average = []
    for sample in val_samples:
        average.append(len(sample["prompt"][0]["content"]))
    print("Average prompt length:", sum(average) / len(average))
    print("Max prompt length:", max(average))

    os.makedirs(output_dir, exist_ok=True)
    train_output = os.path.join(output_dir, "train.parquet")
    val_output = os.path.join(output_dir, "test.parquet")

    pd.DataFrame(train_samples).to_parquet(train_output)
    pd.DataFrame(val_samples).to_parquet(val_output)
    logger.info(f"Saved datasets to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_data_path", default="../SearchAPI/data/train_data.json"
    )
    parser.add_argument(
        "--search_api_path", default="../SearchAPI/data/search_api.json"
    )
    parser.add_argument(
        "--cache_urls_path", default="../SearchAPI/data/cache_urls.jsonl"
    )
    parser.add_argument(
        "--embeddings_path", default="../SearchAPI/data/search_api_embeddings.pkl"
    )
    parser.add_argument("--output_dir", default="./data")
    parser.add_argument("--prompt_dir", default="./prompts")
    parser.add_argument("--config_path", default="../SearchAPI/config.yaml")

    args = parser.parse_args()

    prepare_verl_dataset(
        args.train_data_path,
        args.search_api_path,
        args.cache_urls_path,
        args.embeddings_path,
        args.output_dir,
        args.prompt_dir,
        args.config_path,
    )


if __name__ == "__main__":
    main()
