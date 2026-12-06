"""Twin-board network: one shared trunk per bughouse board.

The RISEv3 family stacks both boards' planes as channels of a single 8x8
image, so every convolution mixes board A's squares with board B's, although
squares on different boards have no spatial relationship. Here each board's
37 planes go through the same trunk as their own image, and the boards talk
through explicit exchange steps instead.

The input encoding makes this exact rather than approximate: each board's
block of planes is written from the team's point of view (its own pieces,
pockets, turn and castling first), and swapping the boards is a symmetry of
the game. With shared weights and symmetric exchanges, swapping the two input
blocks swaps pi_a and pi_b and leaves value, WDL and moves-left unchanged, so
the network cannot spend capacity on the two boards separately and every
training position teaches both boards.

Inputs and outputs match the earlier RISEv3 networks, so the engine and the ONNX export
treat it as a drop-in replacement.
"""
import math

import torch
from torch import nn
from torch.nn import BatchNorm2d, Conv2d, Module, Sequential

from hivemind.architectures.builder_util import (
    _BottlekneckResidualBlock,
    _PolicyHead,
    _Stem,
    _ValueHead,
)
from hivemind.constants import (
    NUM_ARRIVALS,
    NUM_BUGHOUSE_CHANNELS_PER_BOARD,
    NUM_CLOCK_CHANNELS_PER_BOARD,
    NUM_CLOCKED_CHANNELS_PER_BOARD,
    NUM_WIDE_CHANNELS_PER_BOARD,
)


def _swap_boards(x, batch_size):
    """Board A rows are x[:batch], board B rows x[batch:]; exchange them."""
    return torch.cat((x[batch_size:], x[:batch_size]), dim=0)


class _BoardExchange(Module):
    """Per-channel scale and shift for each board from both boards' summaries.

    A board's update depends on (its own pooled features, the other board's
    pooled features) through the same weights for both boards, so the step is
    swap-equivariant. Zero-initialised output makes it start as the identity.
    """

    def __init__(self, channels, hidden):
        super().__init__()
        self.message = Sequential(
            nn.Linear(2 * channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * channels),
        )
        nn.init.zeros_(self.message[-1].weight)
        nn.init.zeros_(self.message[-1].bias)

    def forward(self, x, batch_size):
        pooled = x.mean(dim=(2, 3))
        scale, shift = self.message(
            torch.cat((pooled, _swap_boards(pooled, batch_size)), dim=1)
        ).chunk(2, dim=1)
        return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]


class _BoardAttention(Module):
    """Every square of one board attends to every square of the other."""

    def __init__(self, channels, embedding_dim, heads, mlp_ratio=2):
        super().__init__()
        self.to_tokens = Sequential(
            Conv2d(channels, embedding_dim, kernel_size=1, bias=False),
            BatchNorm2d(embedding_dim),
            nn.ReLU(),
        )
        self.position = nn.Parameter(torch.zeros(1, 64, embedding_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.query_norm = nn.LayerNorm(embedding_dim)
        self.memory_norm = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(embedding_dim, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(embedding_dim)
        self.mlp = Sequential(
            nn.Linear(embedding_dim, embedding_dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(embedding_dim * mlp_ratio, embedding_dim),
        )
        self.to_channels = Sequential(
            Conv2d(embedding_dim, channels, kernel_size=1, bias=False),
            BatchNorm2d(channels),
        )
        nn.init.zeros_(self.to_channels[1].weight)

    def forward(self, x, batch_size):
        tokens = self.to_tokens(x).flatten(2).transpose(1, 2) + self.position
        other = _swap_boards(tokens, batch_size)
        memory = self.memory_norm(other)
        attended, _ = self.attention(self.query_norm(tokens), memory, memory, need_weights=False)
        tokens = tokens + attended
        tokens = tokens + self.mlp(self.mlp_norm(tokens))
        update = tokens.transpose(1, 2).reshape(x.shape[0], -1, 8, 8)
        return x + self.to_channels(update)


class _BoardAttentionLite(Module):
    """Cross-board attention without LayerNorms or an MLP.

    Same symmetric square-to-square exchange as _BoardAttention, in far fewer
    (and more fusable) kernels: at batch 8 each kernel costs a few
    microseconds whatever its size, and the full block is about a fifth of
    twin-s's inference time.
    """

    def __init__(self, channels, embedding_dim, heads):
        super().__init__()
        self.to_tokens = Sequential(
            Conv2d(channels, embedding_dim, kernel_size=1, bias=False),
            BatchNorm2d(embedding_dim),
        )
        self.position = nn.Parameter(torch.zeros(1, 64, embedding_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.attention = nn.MultiheadAttention(embedding_dim, heads, batch_first=True)
        self.to_channels = Sequential(
            Conv2d(embedding_dim, channels, kernel_size=1, bias=False),
            BatchNorm2d(channels),
        )
        nn.init.zeros_(self.to_channels[1].weight)

    def forward(self, x, batch_size):
        tokens = self.to_tokens(x).flatten(2).transpose(1, 2) + self.position
        other = _swap_boards(tokens, batch_size)
        attended, _ = self.attention(tokens, other, other, need_weights=False)
        update = attended.transpose(1, 2).reshape(x.shape[0], -1, 8, 8)
        return x + self.to_channels(update)


class _ArrivalsHead(Module):
    """Wave 2b: the pieces landing in each pocket within the next 5 s.

    Each board's pooled features with the other board's give that board's
    (ours P..Q, theirs P..Q) through the same weights, so swapping the boards
    swaps the two halves of the 20 outputs. The last layer starts at zero:
    the head says 0 and changes nothing else until it trains."""

    def __init__(self, channels, hidden=64):
        super().__init__()
        self.body = Sequential(
            nn.Linear(2 * channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, NUM_ARRIVALS // 2),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, batch_size):
        pooled = x.mean(dim=(2, 3))
        per_board = self.body(torch.cat((pooled, _swap_boards(pooled, batch_size)), dim=1))
        return torch.cat((per_board[:batch_size], per_board[batch_size:]), dim=1)


class _ThinkGainHead(Module):
    """Spec v7: the chance, per board, that searching that board's decision
    4x longer changes the move (two logits [A, B]).

    Like the arrivals head, each board's pooled features with the other
    board's give that board's logit through the same weights, so swapping the
    boards swaps the two logits. The last layer's weights start at zero and
    its bias at -ln 2: p = 1/3 on every position, which the time policy reads
    as scale 1.0, so a fresh head changes nothing until it trains.

    `timing` > 0 (variant think_gain_timing, talisman docs/time_strength_runs.md):
    the head also reads both boards' timing values (timing_values) through
    its own first-layer weights `timing_input` (no bias), added to the first
    layer's output before the ReLU. They start at zero, so a spec v7 head
    given them computes exactly what it did (adding 0.0 is exact). timing 0
    is the original head, parameter for parameter."""

    INITIAL_BIAS = -math.log(2.0)

    def __init__(self, channels, hidden=64, timing=0):
        super().__init__()
        self.timing = timing
        self.body = Sequential(
            nn.Linear(2 * channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.constant_(self.body[-1].bias, self.INITIAL_BIAS)
        if timing:
            self.timing_input = nn.Linear(2 * timing, hidden, bias=False)
            nn.init.zeros_(self.timing_input.weight)

    def forward(self, x, batch_size, timing=None):
        pooled = x.mean(dim=(2, 3))
        features = torch.cat((pooled, _swap_boards(pooled, batch_size)), dim=1)
        if not self.timing:
            per_board = self.body(features)
        else:
            hidden = self.body[0](features) + self.timing_input(
                torch.cat((timing, _swap_boards(timing, batch_size)), dim=1))
            per_board = self.body[2](self.body[1](hidden))
        return torch.cat((per_board[:batch_size], per_board[batch_size:]), dim=1)


def timing_values(stacked):
    """Per board row of the stacked input [2B, planes, 8, 8]: the values of
    its constant timing planes, every plane after the 37 board planes (lead
    and speed; on a wide network also the 26 extras of
    hivemind.domain.wide_planes: seat clocks, thinking time, pocket presence,
    recent landings), as [2B, planes - 37]. Those planes are constant over
    the squares, so the mean is the value."""
    return stacked[:, NUM_BUGHOUSE_CHANNELS_PER_BOARD:].mean(dim=(2, 3))


class _WaitHead(Module):
    """talisman docs/time_strength_runs.md: per board, an additive offset to
    the pass logit of that board's policy (two values [A, B]).

    The engine adds the offset to the pass entry (index 0) of pi_a / pi_b
    before its softmax, so it moves P(wait) on that board and leaves the
    ratios between moves as they are. Each board's input is its pooled trunk
    features, the other board's, its own timing values and the other
    board's, through the same weights, so swapping the boards swaps the two
    offsets. It reads the timing planes directly, so it learns with the trunk
    frozen. The last layer starts at zero: a fresh head says 0 everywhere,
    which is no change."""

    def __init__(self, channels, timing, hidden=64):
        super().__init__()
        self.timing = timing
        self.body = Sequential(
            nn.Linear(2 * channels + 2 * timing, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, batch_size, timing):
        pooled = x.mean(dim=(2, 3))
        features = (pooled, _swap_boards(pooled, batch_size))
        if self.timing:
            features += (timing, _swap_boards(timing, batch_size))
        per_board = self.body(torch.cat(features, dim=1))
        return torch.cat((per_board[:batch_size], per_board[batch_size:]), dim=1)


class _DenseResidualBlock(Module):
    """Two dense 3x3 convolutions and a residual (two fused kernels in TensorRT,
    against three for the depthwise bottleneck)."""

    def __init__(self, channels, kernel=3):
        super().__init__()
        self.body = Sequential(
            Conv2d(channels, channels, kernel_size=kernel, padding=kernel // 2, bias=False),
            BatchNorm2d(channels),
            nn.ReLU(),
            Conv2d(channels, channels, kernel_size=kernel, padding=kernel // 2, bias=False),
            BatchNorm2d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.body(x))


class _FinalMaterialHead(Module):
    """Strength plan rank 7 (second half): the game's final material and
    pockets per board, training only. Each board's pooled features with the
    other board's give that board's FINAL_MATERIAL_PER_BOARD values (ours P..Q
    on the board, theirs P..Q on the board, our pocket P..Q, their pocket
    P..Q, in counts / 8) through the same weights, so swapping the boards swaps
    the two halves. The last layer starts at zero."""

    def __init__(self, channels, hidden=64):
        super().__init__()
        self.body = Sequential(
            nn.Linear(2 * channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, FINAL_MATERIAL_PER_BOARD),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, batch_size):
        pooled = x.mean(dim=(2, 3))
        per_board = self.body(torch.cat((pooled, _swap_boards(pooled, batch_size)), dim=1))
        return torch.cat((per_board[:batch_size], per_board[batch_size:]), dim=1)


# The final material head's values per board (hivemind.distill.final_material has the order).
FINAL_MATERIAL_PER_BOARD = 20


class TwinBoardNet(Module):
    """Shared per-board trunk with cross-board exchanges and symmetric heads.

    :param channels: trunk width per board
    :param channels_operating: expanded width inside each bottleneck block
    :param kernels: kernel size of each residual block (its length is the depth)
    :param exchange_every: a board exchange follows every this many blocks
    :param attention_dim: width of the final cross-board attention (0 = none)
    :param mid_attention: also run a cross-board attention halfway through the
        trunk, so later blocks see specific squares of the other board rather
        than only its pooled summaries
    :param value_diff: feed the value head |A - B| next to A + B, so "one
        board critical, one safe" differs from "both slightly worse" (both
        terms are swap-invariant)
    :param block: "bottleneck" (depthwise inverted residual) or "dense" (two
        dense convolutions; channels_operating is unused)
    :param attention_style: "full" (LayerNorms and MLP) or "lite"
    :param planes_per_board: input planes of each board's block: 39 with the
        clock planes, 37 for a network from before them, 65 for wave 2b's wide
        layout (hivemind.domain.wide_planes)
    :param arrivals: add wave 2b's arrivals head; forward then returns it as
        a sixth output
    :param think_gain: add spec v7's think_gain head (two logits [A, B]);
        forward returns it last, after arrivals when both are present
    :param think_gain_timing: the think_gain head also reads the timing
        planes (talisman docs/time_strength_runs.md); off is the spec v7 head
    :param wait_head: add the wait head (two pass-logit offsets [A, B]);
        forward returns it after arrivals and before think_gain, so
        think_gain stays the last output
    :param opp_reply_head: add the opponent-reply auxiliary policy head
        (strength plan rank 7, talisman docs/time_strength_runs.md): per
        board, the policy of the other team's next decision on that board.
        It is training-only: only forward_with_opp_reply returns it, and the
        ONNX export drops it (distill.train.export),
        so the play network and its ms/node are unchanged
    :param final_material_head: add the end-of-game material/pocket
        auxiliary head (strength plan rank 7's other half): per board, the
        pieces on the board and in both pockets at the game's last record.
        Training-only like the opponent-reply head (forward_with_aux)
    """

    def __init__(self, channels=192, channels_operating=384, kernels=(3,) * 10,
                 exchange_every=3, exchange_hidden=128, attention_dim=128,
                 attention_heads=4, channels_policy_head=73, channels_value_head=16,
                 value_fc_size=256, se_every=4, mid_attention=False, value_diff=False,
                 block="bottleneck", attention_style="full",
                 planes_per_board=NUM_CLOCKED_CHANNELS_PER_BOARD, arrivals=False,
                 think_gain=False, think_gain_timing=False, wait_head=False, opp_reply_head=False,
                 final_material_head=False, optimistic_policy_head=False):
        super().__init__()
        planes = self.planes_per_board = planes_per_board
        self.stem = _Stem(channels=channels, nb_input_channels=planes)
        if block == "bottleneck":
            self.blocks = nn.ModuleList([
                _BottlekneckResidualBlock(
                    channels=channels, channels_operating=channels_operating,
                    use_depthwise_conv=True, kernel=kernel,
                    se_type="eca_se" if se_every and index % se_every == se_every - 1 else None)
                for index, kernel in enumerate(kernels)
            ])
        elif block == "dense":
            self.blocks = nn.ModuleList([_DenseResidualBlock(channels, kernel) for kernel in kernels])
        else:
            raise ValueError(f"unknown block type {block!r}")
        attention_type = {"full": _BoardAttention, "lite": _BoardAttentionLite}[attention_style]
        self.exchange_after = {
            index for index in range(len(kernels))
            if exchange_every and index % exchange_every == exchange_every - 1
        }
        self.exchanges = nn.ModuleDict({
            str(index): _BoardExchange(channels, exchange_hidden) for index in self.exchange_after
        })
        self.attention = (attention_type(channels, attention_dim, attention_heads)
                          if attention_dim else None)
        # After the block that ends the first half of the trunk.
        self.mid_attention_after = len(kernels) // 2 - 1 if mid_attention else None
        self.mid_attention = (attention_type(channels, attention_dim or 128, attention_heads)
                              if mid_attention else None)
        self.value_diff = value_diff
        self.policy_head = _PolicyHead(8, 8, channels, channels_policy_head, 0, "relu", True)
        self.value_head = _ValueHead(
            8, 8, 2 * channels if value_diff else channels, channels_value_head, value_fc_size,
            "relu", False, planes,
            use_wdl=True, use_plys_to_end=True)
        self.arrivals_head = _ArrivalsHead(channels) if arrivals else None
        timing = planes - NUM_BUGHOUSE_CHANNELS_PER_BOARD
        self.think_gain_head = (_ThinkGainHead(channels, timing=timing if think_gain_timing else 0)
                                if think_gain else None)
        self.wait_head = _WaitHead(channels, timing) if wait_head else None
        # Built last, so every other parameter initialises as without it.
        self.opp_reply_head = (_PolicyHead(8, 8, channels, channels_policy_head, 0, "relu", True)
                               if opp_reply_head else None)
        # After the opponent-reply head, so a network without this head initialises as before.
        self.final_material_head = _FinalMaterialHead(channels) if final_material_head else None
        # v9 KataGo optimistic policy head (built last: zero RNG / key impact when off).
        self.optimistic_policy_head = (_PolicyHead(8, 8, channels, channels_policy_head, 0, "relu", True)
                                       if optimistic_policy_head else None)
        # The exporter reads these.
        self.joint_policy_rank = 0

    def forward(self, x):
        return self._forward(x)

    def forward_with_opp_reply(self, x):
        """Training only (a network with the opponent-reply head): (the
        outputs, (opp_a, opp_b)). forward keeps its one-argument signature,
        so the ONNX export traces exactly as before."""
        if self.opp_reply_head is None:
            raise ValueError("forward_with_opp_reply needs a network with the opponent-reply head")
        outputs, extras = self._forward(x, ("opp_reply",))
        return outputs, extras["opp_reply"]

    def forward_with_aux(self, x, opp_reply=False, final_material=False, optimistic_policy=False):
        """Training only: (the outputs, {name: output}) with the training-only
        heads asked for: "opp_reply" ((opp_a, opp_b)), "final_material"
        ([batch, 40], board A's 20 then board B's), and "optimistic_policy"
        ((opt_a, opt_b))."""
        wanted = tuple(name for name, on in (("opp_reply", opp_reply),
                                             ("final_material", final_material),
                                             ("optimistic_policy", optimistic_policy)) if on)
        for name in wanted:
            if getattr(self, name + "_head") is None:
                raise ValueError(f"forward_with_aux: the network has no {name} head")
        return self._forward(x, wanted)

    def _forward(self, x, extras=()):
        batch_size = x.shape[0]
        board_a, board_b = x.split(self.planes_per_board, dim=1)
        stacked = torch.cat((board_a, board_b), dim=0)
        out = self.stem(stacked)
        for index, block in enumerate(self.blocks):
            out = block(out)
            if index in self.exchange_after:
                out = self.exchanges[str(index)](out, batch_size)
            if index == self.mid_attention_after:
                out = self.mid_attention(out, batch_size)
        if self.attention is not None:
            out = self.attention(out, batch_size)

        policy = self.policy_head(out)
        policy_a, policy_b = policy[:batch_size], policy[batch_size:]
        # Summing the boards' maps (and their absolute difference) is
        # invariant to swapping them.
        board_a_features, board_b_features = out[:batch_size], out[batch_size:]
        value_input = board_a_features + board_b_features
        if self.value_diff:
            value_input = torch.cat((value_input, (board_a_features - board_b_features).abs()), dim=1)
        value, wdl, plys = self.value_head(value_input)
        auxiliary = torch.cat((wdl, plys), dim=1)
        outputs = (value, (policy_a, policy_b), auxiliary, wdl, plys)
        if self.arrivals_head is not None:
            outputs += (self.arrivals_head(out, batch_size),)
        timing = (timing_values(stacked) if self.wait_head is not None
                  or (self.think_gain_head is not None and self.think_gain_head.timing) else None)
        if self.wait_head is not None:
            outputs += (self.wait_head(out, batch_size, timing),)
        if self.think_gain_head is not None:
            outputs += (self.think_gain_head(out, batch_size, timing),)
        if not extras:
            return outputs
        aux = {}
        if "opp_reply" in extras:
            reply = self.opp_reply_head(out)
            aux["opp_reply"] = (reply[:batch_size], reply[batch_size:])
        if "final_material" in extras:
            aux["final_material"] = self.final_material_head(out, batch_size)
        if "optimistic_policy" in extras:
            opt = self.optimistic_policy_head(out)
            aux["optimistic_policy"] = (opt[:batch_size], opt[batch_size:])
        return outputs, aux


EXTRA_OUTPUTS = ("arrivals", "wait", "think_gain")


def extra_outputs(model, outputs):
    """{name: tensor} of the optional outputs after the first five, in their
    order: arrivals, wait, think_gain (each only when the model has it)."""
    heads = (getattr(model, "arrivals_head", None), getattr(model, "wait_head", None),
             getattr(model, "think_gain_head", None))
    names = [name for name, head in zip(EXTRA_OUTPUTS, heads) if head is not None]
    return dict(zip(names, outputs[5:]))


TWIN_BOARD_SIZES = {
    # name: (channels, channels_operating, blocks, attention_dim)
    "twin-s": (128, 256, 8, 96),
    "twin-m": (192, 384, 10, 128),
    "twin-l": (256, 512, 12, 160),
}


def get_twin_board_model(size="twin-m", mid_attention=False, value_diff=False,
                         block="bottleneck", attention_style="full", se_every=4,
                         channels=None, blocks=None, attention_dim=None,
                         planes_per_board=NUM_CLOCKED_CHANNELS_PER_BOARD, arrivals=False,
                         think_gain=False, think_gain_timing=False, wait_head=False, opp_reply_head=False,
                         final_material_head=False, optimistic_policy_head=False):
    """A named size, optionally overriding its shape (channels, blocks,
    attention_dim) and design options. Dense blocks use 3x3 kernels only."""
    base_channels, operating, base_blocks, base_attention = TWIN_BOARD_SIZES[size]
    channels = channels or base_channels
    blocks = blocks or base_blocks
    attention = base_attention if attention_dim is None else attention_dim
    kernels = [3] * blocks
    if block == "bottleneck":
        for index in range(blocks // 2, blocks, 3):
            kernels[index] = 5
    return TwinBoardNet(channels=channels, channels_operating=operating * channels // base_channels,
                        kernels=kernels, attention_dim=attention,
                        attention_heads=max(1, attention // 32) if attention else 1,
                        mid_attention=mid_attention, value_diff=value_diff, se_every=se_every,
                        block=block, attention_style=attention_style,
                        planes_per_board=planes_per_board, arrivals=arrivals,
                        think_gain=think_gain, think_gain_timing=think_gain_timing,
                        wait_head=wait_head, **({"opp_reply_head": True} if opp_reply_head else {}),
                        **({"final_material_head": True} if final_material_head else {}),
                        **({"optimistic_policy_head": True} if optimistic_policy_head else {}))


STEM_WEIGHT = "stem.body.0.weight"
THINK_TIMING_WEIGHT = "think_gain_head.timing_input.weight"


def widen_to_clock_planes(state_dict):
    """A state dict from before the clock planes, for a network that reads
    them. The stem's weights for the two new planes start at zero, so the
    network computes exactly what it did until training gives them weight.
    A state dict that already reads them is returned as it is."""
    weight = state_dict[STEM_WEIGHT]
    if weight.shape[1] == NUM_CLOCKED_CHANNELS_PER_BOARD:
        return state_dict
    if weight.shape[1] != NUM_BUGHOUSE_CHANNELS_PER_BOARD:
        raise ValueError(f"stem reads {weight.shape[1]} planes per board")
    padding = weight.new_zeros(weight.shape[0], NUM_CLOCK_CHANNELS_PER_BOARD, *weight.shape[2:])
    return {**state_dict, STEM_WEIGHT: torch.cat((weight, padding), dim=1)}


def widen_to_wide_planes(state_dict):
    """Wave 2b: a clocked (or older) state dict for the wide layout. Each
    board's 26 new planes get zero stem weights, appended after the clock
    planes, so the network computes exactly what it did whatever they hold.
    A wide state dict is returned as it is."""
    state_dict = widen_to_clock_planes(state_dict) \
        if state_dict[STEM_WEIGHT].shape[1] != NUM_WIDE_CHANNELS_PER_BOARD else state_dict
    weight = state_dict[STEM_WEIGHT]
    if weight.shape[1] == NUM_WIDE_CHANNELS_PER_BOARD:
        return state_dict
    padding = weight.new_zeros(weight.shape[0], NUM_WIDE_CHANNELS_PER_BOARD - weight.shape[1],
                               *weight.shape[2:])
    return {**state_dict, STEM_WEIGHT: torch.cat((weight, padding), dim=1)}


def load_twin_board_checkpoint(checkpoint, map_location="cpu", wide=None, think_gain=None,
                               think_gain_timing=None, wait_head=None, opp_reply_head=None,
                               final_material_head=None, optimistic_policy_head=None):
    """The network in a training checkpoint (a path or a loaded dict), widened
    to the clock planes when it predates them, with its size and variant. The
    returned variant records the widened input, so saving it keeps the shape.

    A checkpoint whose variant is wide (65 planes per board, wave 2b) stays
    wide; `wide=True` widens a narrow one and adds the arrivals head (its last
    layer zero, so every output it had is unchanged).

    `think_gain=True` adds a fresh think_gain head (spec v7) to a checkpoint
    without one; every other output is unchanged and the head says p = 1/3. A
    checkpoint with the head keeps it unless `think_gain=False`, which drops
    it. None keeps what the checkpoint has.

    talisman docs/time_strength_runs.md: `think_gain_timing=True` gives the
    think_gain head the timing inputs; a spec v7 head gets zero weights for
    them, so its logits are unchanged bit for bit (False on such a head is refused, it
    would lose them). `wait_head=True` adds a fresh wait head (offsets 0, no
    change), False drops one, None keeps what the checkpoint has. Neither key
    is written into the variant while off, so other variants stay as they
    were. `opp_reply_head` (strength plan rank 7) works like `wait_head`: True
    adds a fresh opponent-reply head, False drops one (the ONNX export does),
    None keeps it; it never changes the other outputs. `final_material_head`
    (rank 7's other half) works the same way."""
    if not isinstance(checkpoint, dict):
        checkpoint = torch.load(checkpoint, map_location=map_location)
    size = checkpoint["size"]
    stored = checkpoint.get("variant", {})
    if wide is None:
        wide = stored.get("planes_per_board") == NUM_WIDE_CHANNELS_PER_BOARD
    if wide:
        variant = {**stored, "planes_per_board": NUM_WIDE_CHANNELS_PER_BOARD, "arrivals": True}
        state = widen_to_wide_planes(checkpoint["model"])
    else:
        variant = {**stored, "planes_per_board": NUM_CLOCKED_CHANNELS_PER_BOARD}
        state = widen_to_clock_planes(checkpoint["model"])
    if think_gain is not None:
        variant["think_gain"] = think_gain
    if not variant.get("think_gain"):
        variant.pop("think_gain", None)
        state = {key: value for key, value in state.items() if not key.startswith("think_gain_head.")}
    if think_gain_timing is not None:
        variant["think_gain_timing"] = think_gain_timing
    if not variant.get("think_gain") or not variant.get("think_gain_timing"):
        if variant.get("think_gain") and THINK_TIMING_WEIGHT in state:
            raise ValueError("this checkpoint's think_gain head reads the timing planes: "
                             "think_gain_timing=False would drop its weights")
        variant.pop("think_gain_timing", None)
        state = {key: value for key, value in state.items() if key != THINK_TIMING_WEIGHT}
    # A spec v7 head given the timing inputs: its timing_input weights are
    # missing and keep their zero initialisation, so its logits are unchanged.
    if wait_head is not None:
        variant["wait_head"] = wait_head
    if not variant.get("wait_head"):
        variant.pop("wait_head", None)
        state = {key: value for key, value in state.items() if not key.startswith("wait_head.")}
    if opp_reply_head is not None:
        variant["opp_reply_head"] = opp_reply_head
    if not variant.get("opp_reply_head"):
        variant.pop("opp_reply_head", None)
        state = {key: value for key, value in state.items() if not key.startswith("opp_reply_head.")}
    if final_material_head is not None:
        variant["final_material_head"] = final_material_head
    if not variant.get("final_material_head"):
        variant.pop("final_material_head", None)
        state = {key: value for key, value in state.items() if not key.startswith("final_material_head.")}
    if optimistic_policy_head is not None:
        variant["optimistic_policy_head"] = optimistic_policy_head
    if not variant.get("optimistic_policy_head"):
        variant.pop("optimistic_policy_head", None)
        state = {key: value for key, value in state.items() if not key.startswith("optimistic_policy_head.")}
    model = get_twin_board_model(size, **variant)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Only a freshly added arrivals, wait, think_gain, opponent-reply, final material or optimistic policy head may be missing.
    fresh = ("arrivals_head.", "think_gain_head.", "wait_head.", "opp_reply_head.", "final_material_head.",
             "optimistic_policy_head.")
    if unexpected or any(not key.startswith(fresh) for key in missing):
        raise RuntimeError(f"checkpoint does not fit {size} {variant}: missing {missing}, "
                           f"unexpected {unexpected}")
    return model, size, variant
