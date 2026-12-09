"""Billing orchestration service (intentionally >120 lines to test chunk boundaries)."""

from typing import Dict, List, Optional

from gateways.payment_gateway import ChargeReceipt, PaymentGateway
from settings import MAX_CHARGE_CENTS
from validators.card_validator import validate_card_last4, validate_charge_amount


class InvoiceRecord:
    def __init__(self, invoice_id: str, account_id: str, amount_cents: int, status: str):
        self.invoice_id = invoice_id
        self.account_id = account_id
        self.amount_cents = amount_cents
        self.status = status


class BillingService:
    """Processes customer payments, saves receipts, and manages invoices."""

    def __init__(self, gateway: Optional[PaymentGateway] = None):
        self.gateway = gateway or PaymentGateway()
        self._invoices: Dict[str, InvoiceRecord] = {}
        self._receipts: List[ChargeReceipt] = []

    def get_invoice(self, invoice_id: str) -> Optional[InvoiceRecord]:
        return self._invoices.get(invoice_id)

    def list_account_invoices(self, account_id: str) -> List[InvoiceRecord]:
        return [inv for inv in self._invoices.values() if inv.account_id == account_id]

    def create_draft_invoice(self, invoice_id: str, account_id: str, amount_cents: int) -> InvoiceRecord:
        inv = InvoiceRecord(invoice_id, account_id, amount_cents, "draft")
        self._invoices[invoice_id] = inv
        return inv

    def _mark_invoice_paid(self, invoice_id: str) -> None:
        inv = self._invoices.get(invoice_id)
        if inv is not None:
            inv.status = "paid"

    def save_payment(self, receipt: ChargeReceipt) -> ChargeReceipt:
        """Persist a captured payment receipt into the billing ledger."""
        self._receipts.append(receipt)
        return receipt

    # --- Lines below cross the 60-line fixed chunk boundary ---

    def list_saved_payments(self) -> List[ChargeReceipt]:
        return list(self._receipts)

    def calculate_account_total(self, account_id: str) -> int:
        return sum(inv.amount_cents for inv in self.list_account_invoices(account_id) if inv.status == "paid")

    def process_payment(self, account_id: str, invoice_id: str, amount_cents: int, card_last4: str) -> ChargeReceipt:
        """Validate card and amount, capture charge via PaymentGateway, and save receipt."""
        if not validate_card_last4(card_last4):
            raise ValueError("Invalid card suffix.")
        validate_charge_amount(amount_cents, MAX_CHARGE_CENTS)
        receipt = self.gateway.authorize_and_capture(account_id, amount_cents)
        self.save_payment(receipt)
        self._mark_invoice_paid(invoice_id)
        return receipt

    def issue_refund(self, transaction_id: str, invoice_id: str) -> bool:
        """Refund a previously captured transaction and reopen invoice."""
        ok = self.gateway.refund_transaction(transaction_id)
        if ok and invoice_id in self._invoices:
            self._invoices[invoice_id].status = "refunded"
        return ok
