from .helpers import audit_log as record_audit
from .handlers import OrderHandler as OH
import json


def submit_order(handler: OH, payload: dict) -> str:
    if handler.handle(payload):
        return record_audit("order_ok")
    return "rejected"


def dynamic_hook(target, fn_name: str):
    return getattr(target, fn_name)()
