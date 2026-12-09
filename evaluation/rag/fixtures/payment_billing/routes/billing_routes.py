"""HTTP route handlers for billing operations."""

from typing import Any, Dict

from services.billing_service import BillingService


def post_charge_route(service: BillingService, body: Dict[str, Any]) -> Dict[str, Any]:
    receipt = service.process_payment(
        account_id=body["account_id"],
        invoice_id=body["invoice_id"],
        amount_cents=int(body["amount_cents"]),
        card_last4=body["card_last4"],
    )
    return {"transaction_id": receipt.transaction_id, "status": receipt.status}
