"""CTC Decoder: linear projection to vocabulary and greedy CTC decoding."""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class CTCDecoder(nn.Module):
    """Projects encoder states to vocabulary log-probabilities and decodes greedily."""

    def __init__(
        self,
        d_model: int = 256,
        vocab_size: int = 29,
        blank_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.blank_id = blank_id
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, encoder_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoder_out: (B, T, d_model)

        Returns:
            log_probs: (B, T, vocab_size)
        """
        logits = self.proj(encoder_out)
        return F.log_softmax(logits, dim=-1)

    def greedy_decode(
        self,
        log_probs: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        vocab: Optional[Sequence[str]] = None,
    ) -> List[List[int]] | List[str]:
        """
        Greedy CTC decoding: argmax -> collapse consecutive repeats -> remove blank_id.

        Args:
            log_probs: (B, T, vocab_size)
            lengths: optional (B,) valid frame lengths
            vocab: optional token list; if provided, returns decoded strings

        Returns:
            List of token ID lists, or list of decoded strings if `vocab` is given.
        """
        predictions = log_probs.argmax(dim=-1)  # (B, T)
        batch_size, max_t = predictions.shape
        results: List[List[int]] = []

        for b in range(batch_size):
            valid_t = int(lengths[b].item()) if lengths is not None else max_t
            seq = predictions[b, :valid_t].tolist()
            collapsed: List[int] = []
            prev = None
            for tok in seq:
                if tok != prev:
                    if tok != self.blank_id:
                        collapsed.append(tok)
                    prev = tok
            results.append(collapsed)

        if vocab is not None:
            return ["".join(vocab[i] for i in ids) for ids in results]
        return results
