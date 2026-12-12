# 0001 — Model: Gemma 3 270M, fallback Qwen3-0.6B

Date: 2026-12-12. Status: accepted.

**Decision.** All main runs use `google/gemma-3-270m-it` at revision `ac82b4e820`.

**Why.** It is Google's smallest model (Gemma 4's smallest, E2B, is about 2 billion weights), so runs take minutes on this Mac; Google built it for fine-tuning to a narrow task; it is weak untrained, so gains are visible.

**Alternatives.**

| Option | Why not first |
|---|---|
| `unsloth/gemma-3-270m-it` (ungated copy) | Its files cannot be checked against Google's |
| `Qwen/Qwen2.5-0.5B-Instruct` | Older than Qwen3-0.6B |
| `Qwen/Qwen3.5-0.8B` | An image-and-text model, which complicates every weights method |

**Fallback.** If neither LoRA nor full fine-tuning beats zero-shot by more than 5 points on 1,000 test messages, switch to `Qwen/Qwen3-0.6B` (text-only, not gated, "thinking" mode switched off).
