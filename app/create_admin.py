"""CLI to create admin users.

Usage:
    python -m app.create_admin --username admin --password "MySecurePass123"

Security: Password is hashed with bcrypt, never stored in plain text.
"""

import argparse
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Create admin user for Text-to-SQL Bot")
    parser.add_argument("--username", required=True, help="Admin username")
    parser.add_argument("--password", required=True, help="Admin password (min 4 chars)")
    args = parser.parse_args()

    if len(args.password) < 4:
        logger.error("Password must be at least 4 characters.")
        sys.exit(1)

    # Add app dir to path so we can import
    import pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

    from dotenv import load_dotenv
    load_dotenv()

    from app.auth_models import init_auth_db, get_user_by_username
    from app.auth_service import hash_password, create_access_token

    init_auth_db()

    # Check if username already exists
    existing = get_user_by_username(args.username)
    if existing:
        logger.info(f"User '{args.username}' already exists. Use a different username.")
        sys.exit(1)

    # Create user
    from app.auth_models import create_user
    password_hash = hash_password(args.password)
    user = create_user(args.username, password_hash)
    if not user:
        logger.error(f"Failed to create user '{args.username}'.")
        sys.exit(1)

    # Generate token (for reference, not stored)
    token = create_access_token(user["id"], user["username"])
    logger.info(f"SUCCESS: Created user '{args.username}'")
    logger.info(f"  User ID : {user['id']}")
    logger.info(f"  Created: {user['created_at']}")
    logger.info(f"  Token  : {token[:20]}...")


if __name__ == "__main__":
    main()
