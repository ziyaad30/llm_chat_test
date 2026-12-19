"""Activation-checkpointed video block execution. Read TODO.md and dev_notes.md."""
from __future__ import annotations

from torch.utils.checkpoint import checkpoint


def checkpoint_video_block(block, video_hidden, text_context,
                           timestep_modulation, position_bounds):
    """Recompute a video block during backward instead of retaining its internal activations.

    The GGUF base remains mmap-backed and projection weights are materialized by the
    existing custom autograd operation only for each projection's forward/backward.
    This function checkpoints activations; it does not yet implement block-object
    eviction/reconstruction or multi-block reverse-order scheduling.
    """
    return checkpoint(
        block,
        video_hidden,
        text_context,
        timestep_modulation,
        position_bounds,
        use_reentrant=False,
        preserve_rng_state=False,
    )
