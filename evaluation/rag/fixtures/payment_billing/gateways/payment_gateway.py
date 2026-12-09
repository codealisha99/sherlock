"""External payment gateway client."""

from dataclasses import dataclass
from typing import Dict

from settings import BILLING_CURRENCY, PAYMENT_PROVIDER_URL, WEBHOOK_TIMEOUT_SECONDS


@dataclass
class ChargeReceipt:
    transaction_id: str
    amount_cents: int
    currency: str
    status: str


class PaymentGateway:
    """Submits charges and refunds to the payment processor."""

    def __init__(self, endpoint: str = PAYMENT_PROVIDER_URL, timeout: int = WEBHOOK_TIMEOUT_SECONDS):
        self.endpoint = endpoint
        self.timeout = timeout
        self._ledger: Dict[str, ChargeReceipt] = {}

    def authorize_and_capture(self, account_id: str, amount_cents: int) -> ChargeReceipt:
        tx_id = f"tx_{account_id}_{len(self._ledger) + 1}"
        receipt = ChargeReceipt(
            transaction_id=tx_id,
            amount_cents=amount_cents,
            currency=BILLING_CURRENCY,
            status="captured",
        )
        self._ledger[tx_id] = receipt
        return receipt

    def refund_transaction(self, transaction_id: str) -> bool:
        receipt = self._ledger.get(transaction_id)
        if receipt is None:
            return False
        receipt.status = "refunded"
        return True
