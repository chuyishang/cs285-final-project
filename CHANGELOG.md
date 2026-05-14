# Changelog

## 2026-05-01

- Added `train_qwen3_sft.py` as the main text-only Qwen3 TRL SFT training script.
- Removed the Qwen3-VL training path from the new main script: no image loading, smart resizing, resolution prompt patching, `AutoProcessor`, or `Qwen3VLForConditionalGeneration`.
- Switched to `AutoModelForCausalLM` and `AutoTokenizer` for non-VL Qwen3 models.
- Enabled TRL-native assistant-only loss with `SFTConfig(assistant_only_loss=True)`, avoiding manual `-100` label masking.
- Kept LoRA and full fine-tuning modes, with optional merged full-model checkpoint export for LoRA saves.
