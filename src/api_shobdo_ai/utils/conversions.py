def dollars_to_cents(amount_major: float) -> int:
    return int(round(amount_major * 100))


def compute_credits(amount_major: float) -> int:
    """Example conversion: $1.00 -> 100 credits. Customize as needed."""
    return int(round(amount_major * 100))
