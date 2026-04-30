#!/bin/bash
#SBATCH --job-name=merge-sft-lora
#SBATCH --account=aip-plbacon
#SBATCH --output=logs/merge-sft-lora-%j.out
#SBATCH --error=logs/merge-sft-lora-%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1

set -e
mkdir -p logs

export HF_HOME=$SCRATCH/hf_cache
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source .venv/bin/activate

python3 << 'PYEOF'
import os, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sft_lora = '/project/aip-plbacon/doseok/ckpts/mcp_adv_sft_32k'
out = os.path.join(os.environ['SCRATCH'], 'ckpts/mcp_adv_sft_32k_merged')

print(f'SFT LoRA:  {sft_lora}', flush=True)
print(f'Output:    {out}', flush=True)
os.makedirs(out, exist_ok=True)

cfg = json.load(open(f'{sft_lora}/adapter_config.json'))
base = cfg['base_model_name_or_path']
print(f'Base model: {base}', flush=True)

print('Loading base model (bfloat16, CPU)...', flush=True)
model = AutoModelForCausalLM.from_pretrained(
    base, torch_dtype=torch.bfloat16, device_map='cpu', trust_remote_code=True
)
print('Applying LoRA adapter...', flush=True)
model = PeftModel.from_pretrained(model, sft_lora, torch_dtype=torch.bfloat16)

print('Merging and unloading LoRA weights...', flush=True)
model = model.merge_and_unload()

print(f'Saving merged model to {out}...', flush=True)
model.save_pretrained(out, safe_serialization=True, max_shard_size='5GB')

tokenizer = AutoTokenizer.from_pretrained(sft_lora, trust_remote_code=True)
tokenizer.save_pretrained(out)
print('Done! Merged model saved to:', out, flush=True)
PYEOF
