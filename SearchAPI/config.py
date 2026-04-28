"""Configuration loader for the evaluation system."""

import os
import yaml
from dataclasses import dataclass
from typing import Any


@dataclass
class APIConfig:
    """API keys and endpoints configuration."""

    jina_api_key: str
    jina_embeddings_url: str
    jina_reader_url: str
    jina_embeddings_model: str
    serper_api_key: str
    serper_url: str


@dataclass
class EvaluationConfig:
    """Evaluation settings configuration."""

    # Data paths
    single_task_path: str
    multi_task_path: str
    train_data_path: str
    test_data_path: str
    search_api_path: str
    embeddings_path: str
    cache_urls_path: str

    # Prompt template paths
    prompt_generate_description: str
    prompt_select_interface: str
    prompt_summarize_content: str
    prompt_evaluation: str

    # Model settings
    evaluation_model: str
    judge_model: str
    summarize_model: str

    # Evaluation parameters
    train_ratio: float
    random_seed: int
    max_rounds: int
    concurrent_tasks: int

    # Search parameters
    top_k_tools: int
    top_k_search_results: int
    summary_threshold: int

    # Logging
    log_dir: str
    results_dir: str

    def get_result_path(self, model: str, suffix: str = "") -> str:
        """Get the result file path for a specific model.

        Args:
            model: Model name/path
            suffix: Optional suffix to add to filename (e.g., "_rounds5", "_ablation")
        """
        model_name = model[model.rfind("/") + 1 :]
        return f"{self.results_dir}/{model_name}{suffix}.json"

    def get_result_path_with_rounds(self, model: str) -> str:
        """Get the result file path including max_rounds in the filename."""
        model_name = model[model.rfind("/") + 1 :]
        return f"{self.results_dir}/{model_name}_rounds{self.max_rounds}.json"


def load_config(config_path: str = "config.yaml") -> tuple[APIConfig, EvaluationConfig]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        Tuple of (APIConfig, EvaluationConfig)
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Build API config
    api_config = APIConfig(
        jina_api_key=config["api"]["jina"]["api_key"],
        jina_embeddings_url=config["api"]["jina"]["embeddings_url"],
        jina_reader_url=config["api"]["jina"]["reader_url"],
        jina_embeddings_model=config["api"]["jina"]["embeddings_model"],
        serper_api_key=config["api"]["serper"]["api_key"],
        serper_url=config["api"]["serper"]["url"],
    )

    # Build evaluation config
    eval_config = EvaluationConfig(
        single_task_path=config["data"]["single_task_path"],
        multi_task_path=config["data"]["multi_task_path"],
        train_data_path=config["data"]["train_data_path"],
        test_data_path=config["data"]["test_data_path"],
        search_api_path=config["data"]["search_api_path"],
        embeddings_path=config["data"]["embeddings_path"],
        cache_urls_path=config["data"]["cache_urls_path"],
        prompt_generate_description=config["prompts"]["generate_description"],
        prompt_select_interface=config["prompts"]["select_interface"],
        prompt_summarize_content=config["prompts"]["summarize_content"],
        prompt_evaluation=config["prompts"]["evaluation"],
        evaluation_model=config["models"]["evaluation_model"],
        judge_model=config["models"]["judge_model"],
        summarize_model=config["models"]["summarize_model"],
        train_ratio=config["evaluation"]["train_ratio"],
        random_seed=config["evaluation"]["random_seed"],
        max_rounds=config["evaluation"]["max_rounds"],
        concurrent_tasks=config["evaluation"]["concurrent_tasks"],
        top_k_tools=config["search"]["top_k_tools"],
        top_k_search_results=config["search"]["top_k_search_results"],
        summary_threshold=config["search"]["summary_threshold"],
        log_dir=config["logging"]["log_dir"],
        results_dir=config["logging"]["results_dir"],
    )

    return api_config, eval_config


# Global configuration instances
api_config, eval_config = load_config()
