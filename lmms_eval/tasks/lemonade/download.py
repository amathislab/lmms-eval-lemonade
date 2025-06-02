from huggingface_hub import snapshot_download 
from huggingface_hub import login
import os

login(os.getenv("HUGGINGFACE_TOKEN"))
local_dir = "./lemonade_cache" # /lmms-eval/lmms_eval/tasks/lemonade/lemonade_cache
#snapshot_download(repo_id="t-matea/lemonade", local_dir=local_dir, repo_type="dataset")
snapshot_download(repo_id="amathislab/LEMONADE", local_dir=local_dir, repo_type="dataset")