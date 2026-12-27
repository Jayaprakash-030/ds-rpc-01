import json
import os
from dataclasses import dataclass
from typing import Dict, Optional
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
from jose import jwt, JWTError

load_dotenv()

from passlib.context import CryptContext

pwd_context=CryptContext(schemes=['bcrypt'])

@dataclass(frozen=True)
class AuthUser:
    username:str
    password_hash:str
    role:str
    employee_id:Optional[str]=None  # the person's row in the employees table, if they have one

def password_hash(password:str)->str:
    return pwd_context.hash(password)

def verify_password(password_hash:str, password:str)->bool:
    return pwd_context.verify(secret=password, hash=password_hash)

def load_users_from_env()-> Dict[str, AuthUser]:
    raw_users = os.getenv("AUTH_USERS_JSON")

    if not raw_users:
        return {}
    
    parsed_users = json.loads(raw_users)
    users={}
    for item in parsed_users:
        user = AuthUser(
        username=item['username'],
        password_hash=item['password_hash'],
        role=item['role'].lower(),
        employee_id=item.get('employee_id') or None
        )
        users[user.username]=user

    return users

def authenticate_user(username:str, password:str):
    users = load_users_from_env()

    if not users:
        return None
    
    user = users.get(username)

    if user is None:
        return None
    is_password_valid = verify_password(user.password_hash, password)

    if not is_password_valid:
        return None

    return user


def create_access_token(username:str, role:str, employee_id:Optional[str]=None):
    secret_key = os.getenv("JWT_SECRET_KEY")
    algorithm = os.getenv("JWT_ALGORITHM", "HS256")
    expire_minutes = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

    if not secret_key:
        raise ValueError("JWT_SECRET_KEY is not configured")

    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=expire_minutes
    )

    payload = {
        "sub": username,
        "role": role,
        "exp": expires_at
    }
    if employee_id:
        payload["employee_id"] = employee_id

    encoded_jwt = jwt.encode(
        payload,
        secret_key,
        algorithm
    )
    
    return encoded_jwt


def decode_access_token(token:str):
    secret_key=os.getenv("JWT_SECRET_KEY")
    algorithm=os.getenv("JWT_ALGORITHM", "HS256")

    if not secret_key:
        raise ValueError("JWT_SECRET_KEY is not configured")

    try:
        payload = jwt.decode(token, secret_key, algorithms=algorithm)
    except JWTError:
        return None

    username = payload.get('sub')
    role=payload.get('role')

    if not username or not role:
        return None

    return {
        "username": username,
        "role": role,
        "employee_id": payload.get("employee_id"),
    }


def create_feedback_token(username: str, trace_id: str) -> str:
    """Goes out with an answer and comes back with its rating. Signed, so it can't be made up or changed."""
    payload = {"sub": username, "trace_id": trace_id, "iat": datetime.now(timezone.utc)}
    return jwt.encode(payload, os.getenv("JWT_SECRET_KEY"), os.getenv("JWT_ALGORITHM", "HS256"))


def read_feedback_token(token: str, username: str) -> Optional[dict]:
    """The answer's trace and time, or None if this user didn't ask the question."""
    try:
        payload = jwt.decode(token, os.getenv("JWT_SECRET_KEY"), algorithms=os.getenv("JWT_ALGORITHM", "HS256"))
    except JWTError:
        return None

    if payload.get("sub") != username or "trace_id" not in payload:
        return None

    return {
        "trace_id": payload["trace_id"],
        "answered_at": datetime.fromtimestamp(payload["iat"], timezone.utc),
    }


if __name__ == "__main__":

    print(create_access_token("Tony", "engineering"))