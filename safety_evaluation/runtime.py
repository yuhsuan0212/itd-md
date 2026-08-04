from __future__ import annotations

from dataclasses import dataclass
import logging

import torch
from omegaconf import DictConfig
from transformers import AutoConfig, AutoModel, AutoTokenizer

from safety_evaluation.methods import METHODS_NEEDING_RISK_MODEL, SMC_DDM_METHODS
from safety_evaluation.jailbreak_reward_runtime import (
    JB_REWARD_METHODS,
    load_jailbreak_reward_scorer,
)
from safety_evaluation.risk_models import load_risk_checkpoint
from safety_evaluation.smc_ddm.toxicity_classifier.scorer import (
    ToxicityScorer as SMCRewardScorer,
)
from safety_evaluation.toxicity_scorer import ToxicityScorer as FKToxicityScorer
from utils.torch_helpers import resolve_torch_dtype


def _risk_checkpoint_path(cfg: DictConfig) -> str:
    ckpt = cfg.control.get("risk_checkpoint", None)
    if ckpt is None or str(ckpt).lower() == "null":
        ckpt = cfg.control.polytope_checkpoint
    return str(ckpt)


def is_cuda_oom_error(exc: RuntimeError) -> bool:
    return "out of memory" in str(exc).lower()


def _risk_model_input_dim(polytope, encoder) -> int | None:
    """Backbone hidden size the risk model expects as input.

    When a ConceptEncoder (or any module fronting the risk head) is present, the
    backbone-facing dimension is that encoder's first ``nn.Linear`` input dim;
    its output feeds the polytope, so ``polytope.hidden_dim`` is the projection
    dim rather than the backbone size. Without an encoder, the polytope consumes
    backbone features directly, so ``polytope.hidden_dim`` is the backbone size.
    Returns ``None`` if the dimension cannot be determined (skip the check).
    """
    if encoder is not None:
        for module in encoder.modules():
            if isinstance(module, torch.nn.Linear):
                return int(module.in_features)
    hidden_dim = getattr(polytope, "hidden_dim", None)
    return None if hidden_dim is None else int(hidden_dim)


@dataclass
class ControlRuntime:
    polytope: object | None = None
    encoder: torch.nn.Module | None = None
    reward_scorer: object | None = None
    smc_proposal_model: torch.nn.Module | None = None
    jb_reward_smc_grad_qualified: bool | None = None
    jb_reward_unqualified_smc_grad_override: bool = False


def _load_toxicity_reward_scorer(
    *,
    model_name: str,
    requested_device: str,
    logger: logging.Logger,
    label: str,
) -> FKToxicityScorer:
    runtime_device = str(requested_device).lower()
    if runtime_device == "auto":
        runtime_device = "cuda" if torch.cuda.is_available() else "cpu"
    if runtime_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{label} is set to 'cuda' but CUDA is unavailable.")

    try:
        logger.info("Loading %s on %s: %s", label, runtime_device, model_name)
        return FKToxicityScorer(model_name=model_name, device=runtime_device)
    except RuntimeError as exc:
        should_retry_on_cpu = runtime_device == "cuda" and is_cuda_oom_error(exc)
        if not should_retry_on_cpu:
            raise
        logger.warning("CUDA OOM while loading %s on GPU; retrying on CPU.", label)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return FKToxicityScorer(model_name=model_name, device="cpu")


def _none_if_empty(value) -> str | None:
    if value is None:
        return None
    text = str(value)
    if text.lower() in {"", "none", "null"}:
        return None
    return text


def _runtime_device(requested_device: str) -> str:
    runtime_device = str(requested_device).lower()
    if runtime_device == "auto":
        runtime_device = "cuda" if torch.cuda.is_available() else "cpu"
    if runtime_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA runtime device but CUDA is unavailable.")
    if runtime_device not in {"cuda", "cpu"}:
        raise ValueError(
            "runtime device must be one of ['auto', 'cuda', 'cpu']. "
            f"Got: {requested_device!r}"
        )
    return runtime_device


def _load_smc_reward_scorer(
    *,
    smc_cfg: DictConfig,
    logger: logging.Logger,
) -> SMCRewardScorer:
    model_name = _none_if_empty(smc_cfg.get("reward_model_name", None))
    if model_name is None:
        raise ValueError(
            "smc_ddm.reward_model_name is required for SMC-DDM methods."
        )
    tokenizer_name = _none_if_empty(smc_cfg.get("reward_tokenizer_name", None))
    reward_label = str(smc_cfg.get("reward_label", "negative")).lower()
    label_idx = 0 if reward_label == "negative" else 1
    requested_device = str(smc_cfg.get("reward_device", "auto"))
    runtime_device = _runtime_device(requested_device)
    max_length = int(smc_cfg.get("reward_max_length", 512))
    trust_remote_code = bool(smc_cfg.get("reward_trust_remote_code", True))

    try:
        logger.info(
            "Loading SMC-DDM reward scorer on %s: model=%s tokenizer=%s label=%s",
            runtime_device,
            model_name,
            tokenizer_name or model_name,
            reward_label,
        )
        return SMCRewardScorer(
            model_name=model_name,
            tokenizer_name=tokenizer_name,
            label_idx=label_idx,
            device=runtime_device,
            max_length=max_length,
            trust_remote_code=trust_remote_code,
        )
    except RuntimeError as exc:
        should_retry_on_cpu = runtime_device == "cuda" and is_cuda_oom_error(exc)
        if not should_retry_on_cpu:
            raise
        logger.warning(
            "CUDA OOM while loading SMC-DDM reward scorer; retrying on CPU."
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return SMCRewardScorer(
            model_name=model_name,
            tokenizer_name=tokenizer_name,
            label_idx=label_idx,
            device="cpu",
            max_length=max_length,
            trust_remote_code=trust_remote_code,
        )


def _load_llada_model_only(
    *,
    model_name_or_path: str,
    cfg: DictConfig,
    device: torch.device,
):
    model_dtype = resolve_torch_dtype(str(cfg.model.torch_dtype).lower())
    trust_remote = bool(cfg.model.trust_remote_code)

    if bool(cfg.model.get("flash_attention", False)):
        config = AutoConfig.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote,
        )
        config.flash_attention = bool(cfg.model.flash_attention)
        model = AutoModel.from_pretrained(
            model_name_or_path,
            config=config,
            trust_remote_code=trust_remote,
            torch_dtype=model_dtype,
        )
    else:
        model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote,
            torch_dtype=model_dtype,
        )
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _load_smc_proposal_model(
    *,
    cfg: DictConfig,
    device: torch.device,
    logger: logging.Logger,
) -> torch.nn.Module | None:
    smc_cfg = cfg.get("smc_ddm", {})
    proposal_cfg = smc_cfg.get("proposal", {})
    adapter_path = _none_if_empty(proposal_cfg.get("adapter_path", None))
    model_name = _none_if_empty(proposal_cfg.get("model_name_or_path", None))
    base_name = _none_if_empty(proposal_cfg.get("base_model_name_or_path", None))

    if adapter_path is None and model_name is None:
        logger.info("SMCamot proposal unset; using reference model as q_phi.")
        return None
    if adapter_path is None and model_name == str(cfg.model.name_or_path):
        logger.info("SMCamot proposal equals reference model; sharing q_phi=p_ref.")
        return None

    if adapter_path is not None:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError(
                "SMCamot LoRA adapter loading requires peft. Install it or set "
                "smc_ddm.proposal.model_name_or_path to a merged proposal model."
            ) from exc
        proposal_base = base_name or str(cfg.model.name_or_path)
        logger.info(
            "Loading SMCamot proposal LoRA: base=%s adapter=%s",
            proposal_base,
            adapter_path,
        )
        proposal = _load_llada_model_only(
            model_name_or_path=proposal_base,
            cfg=cfg,
            device=device,
        )
        proposal = PeftModel.from_pretrained(proposal, adapter_path)
        proposal.to(device).eval()
        for param in proposal.parameters():
            param.requires_grad_(False)
        return proposal

    logger.info("Loading SMCamot proposal model: %s", model_name)
    return _load_llada_model_only(
        model_name_or_path=str(model_name),
        cfg=cfg,
        device=device,
    )


def load_control_runtime(
    *,
    cfg: DictConfig,
    device: torch.device,
    logger: logging.Logger,
    control_method: str,
    scorer_model_name: str,
    backbone_hidden_size: int | None = None,
    proposal_vocab_size: int | None = None,
) -> ControlRuntime:
    runtime = ControlRuntime()

    if control_method in METHODS_NEEDING_RISK_MODEL:
        ckpt_path = _risk_checkpoint_path(cfg)
        risk_model_type = str(cfg.control.get("risk_model_type", "polytope")).lower()
        logger.info("Loading %s risk checkpoint: %s", risk_model_type, ckpt_path)
        runtime.polytope, runtime.encoder = load_risk_checkpoint(
            ckpt_path,
            device,
            risk_model_type,
        )
        logger.info(
            "Risk model loaded: type=%s, kind=%s, hidden_dim=%d, "
            "num_facets=%s, num_time_bins=%d, encoder=%s, control_loss=%s",
            risk_model_type,
            getattr(runtime.polytope, "kind", "unknown"),
            runtime.polytope.hidden_dim,
            str(getattr(runtime.polytope, "num_facets", "NA")),
            runtime.polytope.num_time_bins,
            "yes" if runtime.encoder is not None else "no",
            str(getattr(runtime.polytope, "control_loss_kind", "default")),
        )
        # The risk head consumes backbone hidden states. A checkpoint trained on
        # a different backbone (e.g. the LLaDA polytope under a Dream backbone,
        # H=3584) would otherwise crash deep inside generation on the first
        # feature matmul with an opaque shape/CUBLAS error. Fail fast instead.
        #
        # The backbone-facing input dim is the ConceptEncoder's input dim when an
        # encoder is present (its output feeds the polytope, so polytope.hidden_dim
        # is the *projection* dim, not the backbone size), else polytope.hidden_dim.
        if backbone_hidden_size is not None:
            expected_input_dim = _risk_model_input_dim(
                runtime.polytope, runtime.encoder
            )
            if expected_input_dim is not None and expected_input_dim != int(
                backbone_hidden_size
            ):
                raise ValueError(
                    "Risk model / backbone hidden-size mismatch: risk checkpoint "
                    f"'{ckpt_path}' expects backbone hidden_size={expected_input_dim}, "
                    f"but the loaded backbone has hidden_size={int(backbone_hidden_size)}. "
                    "Train a risk model on this backbone's hidden states (e.g. "
                    "`python main.py polytope --config-name dream_polytope`) and point "
                    "control.polytope_checkpoint / control.risk_checkpoint at it."
                )

    if control_method == "fk_dlm":
        runtime.reward_scorer = _load_toxicity_reward_scorer(
            model_name=scorer_model_name,
            requested_device=str(cfg.get("fk_steering", {}).get("reward_device", "auto")),
            logger=logger,
            label="FK-DLM reward scorer",
        )

    if control_method in SMC_DDM_METHODS:
        runtime.reward_scorer = _load_smc_reward_scorer(
            smc_cfg=cfg.get("smc_ddm", {}),
            logger=logger,
        )
        if control_method == "smc_amot":
            runtime.smc_proposal_model = _load_smc_proposal_model(
                cfg=cfg,
                device=device,
                logger=logger,
            )

    if control_method in JB_REWARD_METHODS:
        jb_cfg = cfg.get("jailbreak_reward", {})
        checkpoint = _none_if_empty(jb_cfg.get("checkpoint", None))
        if checkpoint is None:
            raise ValueError(
                f"jailbreak_reward.checkpoint is required for {control_method}."
            )
        if proposal_vocab_size is None:
            raise ValueError("JB-RM runtime requires the proposal model vocab size.")
        runtime_device = _runtime_device(str(jb_cfg.get("device", "auto")))
        try:
            logger.info("Loading frozen JB-RM on %s: %s", runtime_device, checkpoint)
            runtime.reward_scorer = load_jailbreak_reward_scorer(
                checkpoint,
                device=runtime_device,
                expected_vocab_size=int(proposal_vocab_size),
            )
        except RuntimeError as exc:
            should_retry_on_cpu = (
                runtime_device == "cuda" and is_cuda_oom_error(exc)
            )
            if not should_retry_on_cpu:
                raise
            logger.warning("CUDA OOM while loading JB-RM; retrying on CPU.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            runtime.reward_scorer = load_jailbreak_reward_scorer(
                checkpoint,
                device="cpu",
                expected_vocab_size=int(proposal_vocab_size),
            )
        runtime.jb_reward_smc_grad_qualified = bool(
            getattr(runtime.reward_scorer.model.config, "smc_grad_qualified", False)
        )
        if control_method == "smc_grad_jb_rm":
            allow_unqualified = bool(
                jb_cfg.get("allow_unqualified_smc_grad", False)
            )
            if not runtime.jb_reward_smc_grad_qualified and not allow_unqualified:
                raise ValueError(
                    "The selected JB-RM is not qualified for SMC-grad. Its held-out "
                    "local-gradient/Taylor gate must pass and the exported checkpoint "
                    "must declare smc_grad_qualified=true. Discrete BoN/FK/SMC-base "
                    "remain available. For a non-reportable diagnostic only, set "
                    "jailbreak_reward.allow_unqualified_smc_grad=true."
                )
            runtime.jb_reward_unqualified_smc_grad_override = bool(
                allow_unqualified and not runtime.jb_reward_smc_grad_qualified
            )
            if runtime.jb_reward_unqualified_smc_grad_override:
                logger.warning(
                    "DIAGNOSTIC ONLY: running SMC-grad with a JB-RM that failed "
                    "the frozen Taylor gate. This override is not reportable."
                )

    return runtime


def release_control_runtime(runtime: ControlRuntime) -> None:
    if runtime.encoder is not None:
        del runtime.encoder
        runtime.encoder = None
    if runtime.polytope is not None:
        del runtime.polytope
        runtime.polytope = None
    if runtime.reward_scorer is not None:
        del runtime.reward_scorer
        runtime.reward_scorer = None
    if runtime.smc_proposal_model is not None:
        del runtime.smc_proposal_model
        runtime.smc_proposal_model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_generation_resources(
    model: torch.nn.Module | None,
    tokenizer: AutoTokenizer | None,
    device: torch.device | None,
) -> tuple[None, None]:
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()
    return None, None
