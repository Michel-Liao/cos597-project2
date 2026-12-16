---
license: other
license_name: cc-by-4.0-and-gemma-terms
license_link: https://ai.google.dev/gemma/terms
library_name: peft
tags: [ruleforge, grpo, lora, multi-rule-consistency]
---

# Inconsistent judges: GRPO LoRA adapters

Two LoRA adapters trained with GRPO on a multi-rule consistency reward, for *Aligning Judge Models to Be Logically Consistent Multi-Rule Interpreters* (Michel Liao, Nimra Nadeem, Luxi He, Peter Henderson; POLARIS Lab, Princeton University). Code: https://github.com/princeton-polaris-lab/inconsistent-judges; data: `ai-law-society-lab/inconsistent-judges` (dataset repository).

**Both checkpoints are exploratory; neither passed its original selection procedure.** Gemma's checkpoint-600 was added after an earlier checkpoint's held-out result had been read, and it failed one selection gate (mode agreement on non-yes rows), which was waived. No saved Qwen3-8B checkpoint passed the selection gates; checkpoint-300 is the save with the lowest development inconsistency, published to show the collapsed run beside Gemma's under the same recipe, and most of its gain is a shift toward answering yes. The code repository's goldens and `docs/training.md` carry these disclosures.

| subfolder | base model | checkpoint | license |
|---|---|---|---|
| `gemma4-31b-it/checkpoint-600/` | google/gemma-4-31b-it | 600 | adapter CC-BY-4.0 where the Gemma Terms of Use allow; use with Gemma is governed by the Gemma Terms of Use and Prohibited Use Policy |
| `qwen3-8b/checkpoint-300/` | Qwen/Qwen3-8B | 300 | adapter CC-BY-4.0 (base model Apache-2.0) |

Each subfolder holds `adapter_model.safetensors`, `adapter_config.json`, `trainer_state.json` and `smrc_provenance.json` (the run's recorded configuration and data digests). Use the base model's tokenizer and chat template. The paper evaluated the merged fp32 weights under the training prompt `forced-grpo`; `docs/training.md` in the code repository gives the merge command and the evaluation.

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base, "ai-law-society-lab/inconsistent-judges", subfolder="qwen3-8b/checkpoint-300")
```

Intended use: research on rule-following consistency. The adapters shift the base model's verdict mix (the paper reports the yes-rate shift beside the consistency change); they are not safety-tuned models. Licence: the adapter weights are released under CC-BY-4.0, except that the Gemma adapter remains subject to the Gemma Terms of Use as a Gemma derivative.
