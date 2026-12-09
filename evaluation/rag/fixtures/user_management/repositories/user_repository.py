"""Persistence layer for user records."""

import sqlite3
from typing import Dict, List, Optional

from config import DATABASE_URL
from models.user import UserRecord


class UserRepository:
    """Stores and retrieves UserRecord entities from SQLite."""

    def __init__(self, db_url: str = DATABASE_URL):
        self.db_url = db_url
        self._store: Dict[str, UserRecord] = {}

    def connect(self) -> sqlite3.Connection:
        path = self.db_url.replace("sqlite:///", "")
        return sqlite3.connect(path)

    def save_user(self, user: UserRecord) -> UserRecord:
        self._store[user.user_id] = user
        return user

    def find_by_id(self, user_id: str) -> Optional[UserRecord]:
        return self._store.get(user_id)

    def find_by_email(self, email: str) -> Optional[UserRecord]:
        for u in self._store.values():
            if u.email == email:
                return u
        return None

    def list_active_users(self) -> List[UserRecord]:
        return [u for u in self._store.values() if u.is_active]

    def delete_user(self, user_id: str) -> bool:
        return self._store.pop(user_id, None) is not None
