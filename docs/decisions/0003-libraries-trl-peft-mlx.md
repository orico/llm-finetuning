# 0003 — Libraries: TRL + PEFT main, MLX-LM for QLoRA

Date: 2026-12-12. Status: accepted.

**Decision.** Training signals come from Hugging Face TRL; weights methods from PEFT; QLoRA from Apple's MLX-LM. Our own code wraps them behind `Trainer`, `Signal` and `WeightsMethod` interfaces.

**Why.** TRL covers every signal (supervised, DPO, KTO, GRPO; ORPO in `trl.experimental`) and runs on the Mac GPU through PyTorch MPS. PEFT covers LoRA, DoRA, IA3 and prompt tuning. PEFT's 4-bit path needs bitsandbytes, which calls NVIDIA-only functions, so QLoRA goes through MLX-LM, which supports this model (`gemma3_text`).

**Why not write our own.** The method itself is short (LoRA ~50 lines, DPO loss ~15), but the training loop and the fiddly parts (chat format, loss masking, padding, memory) are where home-made code silently goes wrong. Our own LoRA and DPO are an optional check against the library (suggestion S6).

**Not used.** Unsloth, Axolotl, torchtune (NVIDIA-focused); OpenRLHF, verl, DeepSpeed, FSDP (many-GPU); LLaMA-Factory (hides internals); LangChain and LlamaIndex (build apps, do not train); hosted fine-tuning services (cost, data leaves the Mac).

**Risk.** ORPO is experimental in TRL and may change; TRL's version is pinned in `uv.lock`.
