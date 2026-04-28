set -x

export SERPER_API_KEY=""
export JINA_API_KEY=""
export PYTHONPATH=$PYTHONPATH:./verl
export HYDRA_FULL_ERROR=1
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

CONFIG_DIR="$PWD"
CONFIG_NAME="config-14b"
python -m verl.trainer.main_ppo \
  --config-path "$CONFIG_DIR" \
  --config-name "$CONFIG_NAME" \
