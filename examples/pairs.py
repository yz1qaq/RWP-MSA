"""A synthetic, two-coordinate example of whole-pair withdrawal. No data or weights."""

import math


def gelu(x):
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def pair(x):
    # Two GELU units with opposite incoming weights and output signs.
    return gelu(x) - gelu(-x)


def gated_pair(x, gate=1.0):
    # Scalar input to the signed FFN pair, omitting the shared output direction.
    return 2 * (gelu(8 * gate + x / 4) - gelu(8 * gate - x / 4))


def forward(layout, removed=None, audio=(0.8, -0.6), vision=(-0.1, 0.7)):
    # One contrast only. Each coefficient-feature product arrives already centered.
    if layout == "dedicated":
        slots = sum(audio), sum(vision)
    elif layout == "mixed":
        # Each whole pair now carries part of both inputs.
        slots = audio[0] + vision[0], audio[1] + vision[1]
    else:
        raise ValueError(layout)
    return sum(pair(x) for i, x in enumerate(slots) if i != removed)


def demo():
    target = forward("dedicated", vision=(0, 0))
    reference = forward("dedicated")
    assert math.isclose(reference, forward("mixed"))
    print("Synthetic polarity contribution only. Each host pair begins at zero.")
    print(
        f"At x=0.8 the gated pair emits {gated_pair(0.8):.3f} for gate +1"
        f" and {abs(gated_pair(0.8,-1)):.3f} in magnitude for gate -1."
    )
    print(
        f"Full score {reference:.3f}, desired score after visual withdrawal {target:.3f}"
    )
    for layout in ("dedicated", "mixed"):
        out = [forward(layout, k) for k in range(2)]
        closest = min(abs(z - target) for z in out)
        print(
            f"{layout:10s} removing either pair gives {out[0]:.3f} or {out[1]:.3f}"
            f"   minimum absolute error {closest:.3f}"
        )
    print(
        "This toy error is scalar. The model study measures four responses after restoring real host weights."
    )


if __name__ == "__main__":
    demo()
