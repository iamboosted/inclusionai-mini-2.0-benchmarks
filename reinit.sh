#!/bin/bash
export HF_HOME=/workspace/hf_cache
export HF_HUB_CACHE=/workspace/hf_cache/hub
export HF_ALLOW_CODE_EVAL=1

pip install transformers==4.57.0 hf_transfer -q
cd /workspace/lm-evaluation-harness && pip install -e ".[math]" -q

# Re-apply bailing_moe_v2 patch to vLLM
VLLM_PATH=$(python -c "import vllm; print(vllm.__path__[0])")
cd $VLLM_PATH/..
git apply /workspace/bailing_moe_v2.patch 2>/dev/null || echo "Patch already applied or N/A"

echo "Ready. transformers=$(python -c 'import transformers;print(transformers.__version__)') vllm=$(python -c 'import vllm;print(vllm.__version__)')"
