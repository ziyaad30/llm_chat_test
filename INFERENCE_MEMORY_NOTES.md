# Inference memory-management notes

Read `TODO.md` and `dev_notes.md` before changing implementation.

## Periodic working-set trimming

The established Sulphur 2 inference setting is a **7-block working-set trim interval** across the 48-block transformer.

With all 48 blocks executed in order, the periodic trim boundaries are:

- After block 7
- After block 14
- After block 21
- After block 28
- After block 35
- After block 42

The implementation counts completed blocks from 1, so these are the seventh, fourteenth, twenty-first, twenty-eighth, thirty-fifth and forty-second completed blocks. A final cleanup/trim may also run after the last selected block; it is not an additional periodic interval.

The default interval was 7. Configuration-level and constructor-level overrides were also exercised successfully with intervals 3 and 5. Keep the interval configurable; use 7 as the default unless a measured workload justifies another value.

This is an **inference memory-management behavior**, not a training schedule and not a reason to call `torch.cuda.empty_cache()` after every projection or training block. The inference implementation trims the process working set periodically after completed streamed blocks, while CUDA allocation cleanup is handled separately.

The trainer should preserve its own measured activation-checkpoint/recompute and memory policy rather than blindly importing inference cleanup behavior.
