from __future__ import annotations

import torch

from utils.llada import (
    load_llada_model_and_tokenizer as _unified_load,
    prepare_attention_mask_for_model,
)


def load_llada_model_and_tokenizer(
    cfg_model, device, logger=None, local_files_only=False
):
    """Thin wrapper that keeps the original 3-tuple return signature."""
    return _unified_load(
        cfg_model,
        device,
        logger=logger,
        local_files_only=local_files_only,
        freeze_params=True,
        inject_flash_attention=True,
        return_hidden_size=True,
    )


class LLaDABackboneFeatureExtractor:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def _get_last_hidden_states(
        self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Run frozen backbone and return last-layer hidden states [B, L, H]."""
        attention_mask = prepare_attention_mask_for_model(self.model, attention_mask)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            return outputs.hidden_states[-1]
        if (
            hasattr(outputs, "last_hidden_state")
            and outputs.last_hidden_state is not None
        ):
            return outputs.last_hidden_state
        raise AttributeError(
            f"Model output type {type(outputs).__name__} has neither "
            "'hidden_states' nor 'last_hidden_state'."
        )

    @torch.no_grad()
    def extract_hidden_states(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return last-layer hidden states [B, L, H] without pooling.

        Used by cached training where mask-aware mean pooling is applied
        outside the backbone.
        """
        return self._get_last_hidden_states(
            input_ids=input_ids, attention_mask=attention_mask
        )
