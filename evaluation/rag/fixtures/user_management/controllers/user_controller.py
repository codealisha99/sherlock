"""HTTP controller endpoints for user management."""

from typing import Any, Dict

from services.user_service import UserService


class UserController:
    def __init__(self, service: UserService):
        self.service = service

    def handle_register(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user = self.service.create_user(
            email=payload["email"],
            password=payload["password"],
            full_name=payload["full_name"],
        )
        return {"user_id": user.user_id, "email": user.email}

    def handle_login(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user = self.service.authenticate_user(payload["email"], payload["password"])
        if user is None:
            return {"authenticated": False}
        return {"authenticated": True, "user_id": user.user_id}
