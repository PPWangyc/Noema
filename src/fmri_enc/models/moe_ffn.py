"""Token-routed mixture-of-experts FFN for the shared Transformer (opt-in).

``model.moe`` replaces the feed-forward block of every shared encoder and
decoder layer with one always-on shared expert plus ``num_experts`` routed
experts, of which a learned router picks ``top_k`` per token. Attention,
LayerNorms, embeddings and heads are unchanged, and no expert is assigned to a
task or modality: the router sees only the token's hidden state.

Design choices follow the Olmo-core 3 MoE report (AI2, 2026):

* Merge rule ``y = shared(x) + sum_k K * p_k * expert_k(x)`` with the selected
  probabilities renormalized to sum to one (Sec. 21). Expert blocks are
  initialized as a partition of a dense FFN of the active width
  ``shared_hidden + top_k * expert_hidden``, so with uniform routing the layer
  starts at the dense FFN's forward/backward scale.
* Auxiliary-loss-free balancing (Sec. 10.6): a persistent selection-only bias
  nudges future top-k choices toward under-used experts. It enters no loss and
  no gradient, so it cannot trade task loss for balance (Token Gerrymandering,
  Sec. 10.7), which matters here because task losses differ by ~100x in
  gradient scale. Counts are pooled over ``bias_update_every`` optimizer steps,
  i.e. across tasks and subjects, so one-task batches may route unevenly
  (balance scope, Sec. 10.5).
* The router runs in float32 under autocast; experts use the ambient dtype.
* Dropless: every selected route is computed, so evaluation predictions do not
  depend on the other rows of a batch.
"""

import copy
import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn


MOE_VERSION = 1
_MOE_KEYS = {"version", "num_experts", "top_k", "expert_hidden", "shared_hidden",
             "bias_update_rate", "bias_update_every"}


def resolve_moe_options(options):
    """Validate ``model.moe`` and return a plain dict, or ``None`` when off."""
    if options is None:
        return None
    if not isinstance(options, Mapping) or set(options) != _MOE_KEYS:
        raise ValueError("model.moe must contain exactly " + ", ".join(sorted(_MOE_KEYS)))
    if type(options["version"]) is not int or options["version"] != MOE_VERSION:
        raise ValueError(f"model.moe.version must be {MOE_VERSION}")
    resolved = {"version": MOE_VERSION}
    for key in ("num_experts", "top_k", "expert_hidden", "shared_hidden", "bias_update_every"):
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "shared_hidden" else 1):
            raise ValueError(f"model.moe.{key} must be a "
                             + ("nonnegative" if key == "shared_hidden" else "positive") + " integer")
        resolved[key] = int(value)
    if resolved["top_k"] > resolved["num_experts"]:
        raise ValueError("model.moe.top_k cannot exceed num_experts")
    rate = options["bias_update_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0:
        raise ValueError("model.moe.bias_update_rate must be a finite nonnegative number")
    resolved["bias_update_rate"] = float(rate)
    return resolved


class _ExpertMLP(nn.Module):
    """``fc2(dropout(gelu(fc1(x))))``, one block of a partitioned dense FFN."""

    def __init__(self, hidden, width, active_width, dropout, zero_output_bias):
        super().__init__()
        self.fc1 = nn.Linear(hidden, width)
        self.fc2 = nn.Linear(width, hidden)
        # fc1 keeps nn.Linear's default fan-in bound (= the dense linear1's).
        # fc2 uses the dense linear2's bound, whose fan-in is the whole active
        # width, so summed blocks reproduce the dense output scale.
        bound = 1.0 / math.sqrt(active_width)
        nn.init.uniform_(self.fc2.weight, -bound, bound)
        if zero_output_bias:
            nn.init.zeros_(self.fc2.bias)
        else:
            nn.init.uniform_(self.fc2.bias, -bound, bound)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class MoEFeedForward(nn.Module):
    """Shared expert + top-k routed experts over the last dimension of ``x``."""

    def __init__(self, hidden, num_experts, top_k, expert_hidden, shared_hidden,
                 dropout, bias_update_rate, bias_update_every):
        super().__init__()
        self.num_experts, self.top_k = int(num_experts), int(top_k)
        self.bias_update_rate = float(bias_update_rate)
        self.bias_update_every = int(bias_update_every)
        active = int(shared_hidden) + self.top_k * int(expert_hidden)
        self.router = nn.Linear(hidden, self.num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.shared = (_ExpertMLP(hidden, shared_hidden, active, dropout, zero_output_bias=False)
                       if shared_hidden else None)
        # Routed output biases start at zero so the summed bias at
        # initialization equals one dense linear2 bias.
        self.experts = nn.ModuleList(
            _ExpertMLP(hidden, expert_hidden, active, dropout, zero_output_bias=self.shared is not None)
            for _ in range(self.num_experts))
        # Selection-only bias: saved with the model because it changes which
        # experts evaluation selects; never trained by gradient.
        self.register_buffer("selection_bias", torch.zeros(self.num_experts))
        # Route counts for balancing (pooled window) and per-tag reporting.
        self.register_buffer("_step_counts", torch.zeros(self.num_experts, dtype=torch.long),
                             persistent=False)
        self.register_buffer("_window_counts", torch.zeros(self.num_experts, dtype=torch.long),
                             persistent=False)
        self._steps = 0
        self._tag_counts = {}

    def route(self, flat):
        """Return ``(indices (N,K), coefficients (N,K) summing to K, probs (N,E))``."""
        with torch.autocast(device_type=flat.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
        probs = logits.softmax(dim=-1)
        indices = (probs + self.selection_bias).topk(self.top_k, dim=-1).indices
        selected = probs.gather(-1, indices)
        coefficients = self.top_k * selected / selected.sum(dim=-1, keepdim=True)
        return indices, coefficients, probs

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])                          # (N, H)
        indices, coefficients, _ = self.route(flat)
        out = (self.shared(flat).float() if self.shared is not None
               else flat.new_zeros(flat.shape, dtype=torch.float32))
        for expert_id, expert in enumerate(self.experts):
            rows, slots = (indices == expert_id).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            contribution = expert(flat[rows]).float() * coefficients[rows, slots, None]
            out = out.index_add(0, rows, contribution)       # rows are unique per expert
        if self.training:
            with torch.no_grad():
                self._step_counts += torch.bincount(indices.flatten(), minlength=self.num_experts)
        return out.reshape(shape)

    @torch.no_grad()
    def after_optimizer_step(self, tag):
        """Book this step's routes under ``tag`` and update the bias when due."""
        counts = self._step_counts.clone()
        self._step_counts.zero_()
        total = self._tag_counts.get(tag)
        self._tag_counts[tag] = counts if total is None else total + counts
        self._window_counts += counts
        self._steps += 1
        if self._steps % self.bias_update_every == 0:
            if self.bias_update_rate > 0:
                load = self._window_counts.float()
                self.selection_bias += self.bias_update_rate * torch.sign(load.mean() - load)
            self._window_counts.zero_()

    def pop_report(self):
        """Per-tag route counts since the last call (CPU lists) plus the bias."""
        report = {"routes_by_tag": {tag: counts.cpu().tolist()
                                    for tag, counts in sorted(self._tag_counts.items())},
                  "selection_bias": self.selection_bias.cpu().tolist()}
        self._tag_counts = {}
        return report


def routing_summary(routes_by_tag):
    """Load and specialization statistics from ``{tag: [count per expert]}``.

    ``max_over_mean`` and ``entropy_deficit`` (1 - H/log E) describe pooled
    load; ``nmi_tag`` is the normalized mutual information between the chosen
    expert and the tag (0: routing ignores the task, 1: one task per expert).
    """
    tags = sorted(routes_by_tag)
    counts = torch.tensor([routes_by_tag[t] for t in tags], dtype=torch.float64)
    if counts.numel() == 0 or counts.sum() <= 0:
        return {"max_over_mean": None, "entropy_deficit": None, "dead_experts": None,
                "nmi_tag": None}
    joint = counts / counts.sum()
    load = joint.sum(dim=0)
    tag_mass = joint.sum(dim=1)

    def entropy(p):
        p = p[p > 0]
        return float(-(p * p.log()).sum())

    h_expert, h_tag = entropy(load), entropy(tag_mass)
    mutual = h_expert + h_tag - entropy(joint.flatten())
    n_experts = counts.size(1)
    return {"max_over_mean": float(load.max() * n_experts),
            "entropy_deficit": 1.0 - h_expert / math.log(n_experts) if n_experts > 1 else 0.0,
            "dead_experts": int((load == 0).sum()),
            "nmi_tag": (2 * mutual / (h_expert + h_tag)) if h_expert + h_tag > 0 else 0.0}


class _MoEEncoderLayer(nn.TransformerEncoderLayer):
    """Pre-LN encoder layer whose FFN is ``self.moe``.

    ``forward`` is PyTorch 2.5's slow path, so the fused fast path (which reads
    the removed ``linear1``/``linear2``) can never run.
    """

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask, mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask), other_name="src_mask",
            target_type=src.dtype)
        src_mask = F._canonical_mask(
            mask=src_mask, mask_name="src_mask", other_type=None, other_name="",
            target_type=src.dtype, check_other=False)
        x = src
        x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal)
        return x + self._ff_block(self.norm2(x))

    def _ff_block(self, x):
        return self.dropout2(self.moe(x))


class _MoEDecoderLayer(nn.TransformerDecoderLayer):
    """Pre-LN decoder layer whose FFN is ``self.moe`` (no fused path exists)."""

    def _ff_block(self, x):
        return self.dropout3(self.moe(x))


def convert_stack_to_moe(stack, hidden, options):
    """Replace every layer's dense FFN in ``stack`` with a fresh MoE FFN.

    One template is deep-copied into each layer, mirroring how
    ``nn.TransformerEncoder``/``Decoder`` clone their dense layers. Callers run
    this inside a forked RNG so all other parameters keep their initialization.
    """
    layers = list(getattr(stack, "layers", []))
    if not layers:
        raise ValueError("model.moe requires nonempty shared encoder and decoder stacks")
    template = MoEFeedForward(
        hidden, options["num_experts"], options["top_k"], options["expert_hidden"],
        options["shared_hidden"], layers[0].dropout.p,
        options["bias_update_rate"], options["bias_update_every"])
    for layer in layers:
        if not getattr(layer, "norm_first", False):
            raise ValueError("model.moe requires pre-LayerNorm Transformer layers")
        if type(layer) is nn.TransformerEncoderLayer:
            layer.__class__ = _MoEEncoderLayer
        elif type(layer) is nn.TransformerDecoderLayer:
            layer.__class__ = _MoEDecoderLayer
        else:
            raise ValueError(f"model.moe cannot convert {type(layer).__name__}")
        del layer.linear1
        del layer.linear2
        layer.moe = copy.deepcopy(template)
