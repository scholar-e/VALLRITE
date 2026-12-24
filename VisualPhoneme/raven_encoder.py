"""Port of the BRAVEn / USR 2.0 visual speech recognisers (github.com/ahaliassos/raven and usr2, both MIT).

A second lip-reading model family, trained independently of Auto-AVSR on the same kind of 96x96 mouth crops (same crop,
same normalisation): the Auto-AVSR Conv3D/ResNet-18 frontend, a pre-norm transformer with "latest" relative positions and
per-layer scale factors (no convolution modules), and an Auto-AVSR-style attention decoder over 1,049 word pieces.
BRAVEn normalises before its feed-forward blocks with batch norm, USR 2.0 with layer norm; USR 2.0's audio parts are
left out. Sizes are read from the checkpoint. ``load_raven_joint`` returns what ``load_autoavsr_joint`` does.
"""
from pathlib import Path

import torch
from torch import nn

from VisualPhoneme.autoavsr_decoding import AutoAvsrDecoder
from VisualPhoneme.autoavsr_encoder import FeedForward, RelPositionalEncoding, RelPositionMultiHeadedAttention
from VisualPhoneme.model import AutoAvsrVisualFrontend


class RavenLayer(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, batch_norm: bool):
        super().__init__()
        self.self_attn = RelPositionMultiHeadedAttention(width, heads, 0.0)
        self.feed_forward = FeedForward(width, hidden, 0.0)
        self.norm_mha = nn.LayerNorm(width, eps=1e-12)
        self.norm_ff = nn.BatchNorm1d(width) if batch_norm else nn.LayerNorm(width, eps=1e-12)
        self.gamma_mha = nn.Parameter(torch.ones(width))
        self.gamma_ff = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = x + self.gamma_mha * self.self_attn(self.norm_mha(x), positions, valid)
        batch_norm = isinstance(self.norm_ff, nn.BatchNorm1d)
        normed = self.norm_ff(x.transpose(1, 2)).transpose(1, 2) if batch_norm else self.norm_ff(x)
        return x + self.gamma_ff * self.feed_forward(normed)


class RavenEncoder(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, layers: int, batch_norm: bool):
        super().__init__()
        self.frontend = AutoAvsrVisualFrontend()
        self.embed = nn.Sequential(nn.Linear(512, width), RelPositionalEncoding(width))
        self.encoders = nn.ModuleList(RavenLayer(width, heads, hidden, batch_norm) for _ in range(layers))
        self.after_norm = nn.LayerNorm(width, eps=1e-12)
        self.width = width

    def forward(self, video: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        valid = torch.arange(video.shape[1], device=video.device)[None, :] < lengths[:, None]
        x, positions = self.embed[1](self.embed[0](self.frontend(video * valid[:, :, None, None, None])))
        for layer in self.encoders:
            x = layer(x, positions, valid)
        return self.after_norm(x)


class RavenCtc(nn.Module):
    def __init__(self, encoder: RavenEncoder, vocabulary: int):
        super().__init__()
        self.encoder = encoder
        self.ctc_lo = nn.Linear(encoder.width, vocabulary)


def load_raven_joint(checkpoint: Path) -> tuple[RavenCtc, AutoAvsrDecoder]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {key.removeprefix("model.").removeprefix("backbone."): value for key, value in state.items()}
    if "encoder.linear_v.weight" in state:  # USR 2.0: one model for video, audio and both; keep the video parts
        renames = {"encoder.frontend_v.": "encoder.frontend.", "encoder.linear_v.": "encoder.embed.0.",
                   "ctc_v.": "ctc.", "decoder.out_layer_v.": "decoder.output_layer."}
        audio = ("encoder.frontend_a.", "encoder.linear_a", "ctc_a", "decoder.out_layer_a")  # linear_a: linear_av too
        for key in list(state):
            value = state.pop(key)
            if not key.startswith(audio):
                old = next((name for name in renames if key.startswith(name)), "")
                state[renames.get(old, "") + key.removeprefix(old)] = value
    count = lambda name: 1 + max(int(key.split(".")[2]) for key in state if key.startswith(name))
    vocabulary, width = state["ctc.ctc_lo.weight"].shape
    hidden, heads = state["encoder.encoders.0.feed_forward.w_1.weight"].shape[0], state[
        "encoder.encoders.0.self_attn.pos_bias_u"].shape[0]
    model = RavenCtc(RavenEncoder(width, heads, hidden, count("encoder.encoders."),
                                  "encoder.encoders.0.norm_ff.running_mean" in state), vocabulary)
    model.load_state_dict({key.removeprefix("ctc."): value for key, value in state.items()
                           if key.startswith(("encoder.", "ctc."))}, strict=True)
    decoder = AutoAvsrDecoder(vocabulary, width, heads, hidden, count("decoder.decoders."))
    decoder.load_state_dict({key.removeprefix("decoder."): value for key, value in state.items()
                             if key.startswith("decoder.")}, strict=True)
    return model, decoder
