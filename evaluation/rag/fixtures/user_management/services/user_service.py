"""User business logic service (intentionally >120 lines to test chunk boundaries)."""

import hashlib
import uuid
from typing import List, Optional

from config import HASH_ALGORITHM
from models.user import UserRecord
from repositories.user_repository import UserRepository


def validate_email_format(email: str) -> bool:
    """Validate basic email syntax before persistence."""
    cleaned = (email or "").strip()
    return "@" in cleaned and "." in cleaned.split("@", 1)[-1]


def hash_password(raw_password: str) -> str:
    """Hash a plaintext password using the configured digest algorithm."""
    if not raw_password or len(raw_password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    digest = hashlib.new(HASH_ALGORITHM)
    digest.update(raw_password.encode("utf-8"))
    return digest.hexdigest()


class UserService:
    """Coordinates validation, password hashing, and user persistence."""

    def __init__(self, repository: Optional[UserRepository] = None):
        self.repository = repository or UserRepository()
        self._audit_events: List[str] = []

    def _record_audit(self, action: str, user_id: str) -> None:
        self._audit_events.append(f"{action}:{user_id}")

    def get_audit_log(self) -> List[str]:
        return list(self._audit_events)

    def check_email_available(self, email: str) -> bool:
        return self.repository.find_by_email(email) is None

    def normalize_profile(self, email: str, full_name: str) -> tuple[str, str]:
        clean_email = email.strip().lower()
        clean_name = " ".join(full_name.strip().split())
        if not clean_name:
            raise ValueError("Full name cannot be empty.")
        return clean_email, clean_name

    # --- Lines below cross the 60-line fixed chunk boundary ---

    def validate_registration_payload(self, email: str, password: str, full_name: str) -> tuple[str, str]:
        if not validate_email_format(email):
            raise ValueError("Invalid email address.")
        if not self.check_email_available(email.strip().lower()):
            raise ValueError("Email already registered.")
        return self.normalize_profile(email, full_name)

    def create_user(self, email: str, password: str, full_name: str) -> UserRecord:
        """Validate registration payload, hash password, and persist a new user."""
        clean_email, clean_name = self.validate_registration_payload(email, password, full_name)
        pw_hash = hash_password(password)
        user = UserRecord(
            user_id=str(uuid.uuid4()),
            email=clean_email,
            full_name=clean_name,
            password_hash=pw_hash,
        )
        saved = self.repository.save_user(user)
        self._record_audit("create_user", saved.user_id)
        return saved

    def authenticate_user(self, email: str, password: str) -> Optional[UserRecord]:
        """Verify user credentials against stored password hash."""
        user = self.repository.find_by_email(email.strip().lower())
        if user is None or not user.is_active:
            return None
        if user.password_hash != hash_password(password):
            return None
        self._record_audit("authenticate_user", user.user_id)
        return user

    def deactivate_user(self, user_id: str) -> bool:
        """Disable an existing user account."""
        user = self.repository.find_by_id(user_id)
        if user is None:
            return False
        user.is_active = False
        self.repository.save_user(user)
        self._record_audit("deactivate_user", user_id)
        return True

    def list_directory(self) -> List[UserRecord]:
        return self.repository.list_active_users()
