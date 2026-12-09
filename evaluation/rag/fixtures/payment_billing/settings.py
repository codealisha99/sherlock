"""Payment and billing environment settings."""

import os

PAYMENT_PROVIDER_URL = os.getenv("PAYMENT_PROVIDER_URL", "https://payments.example.local/v1")
BILLING_CURRENCY = os.getenv("BILLING_CURRENCY", "USD")
MAX_CHARGE_CENTS = int(os.getenv("MAX_CHARGE_CENTS", "500000"))
WEBHOOK_TIMEOUT_SECONDS = int(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "15"))
