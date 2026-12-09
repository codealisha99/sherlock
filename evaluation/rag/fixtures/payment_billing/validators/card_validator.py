"""Card and amount validation helpers."""


def validate_card_last4(last4: str) -> bool:
    """Verify a masked 4-digit card suffix."""
    return isinstance(last4, str) and len(last4) == 4 and last4.isdigit()


def validate_charge_amount(amount_cents: int, max_cents: int) -> None:
    """Ensure charge amount is positive and within configured bounds."""
    if amount_cents <= 0:
        raise ValueError("Charge amount must be positive.")
    if amount_cents > max_cents:
        raise ValueError(f"Charge amount {amount_cents} exceeds max {max_cents}.")
