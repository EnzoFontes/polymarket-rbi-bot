"""Account configuration loader supporting single and multi-account setups."""

from __future__ import annotations

from dataclasses import dataclass
from os import environ

from dotenv import load_dotenv


@dataclass
class AccountConfig:
    """Configuration for a single trading account.

    Attributes:
        name: Human-readable account identifier.
        private_key: Ethereum private key for signing.
        funder_address: Address holding USDC collateral (proxy wallet pattern).
        signature_type: 0=EOA, 1=Magic, 2=Proxy.
        active: Whether this account is enabled for trading.
    """

    name: str
    private_key: str
    funder_address: str
    signature_type: int
    active: bool


def load_accounts() -> list[AccountConfig]:
    """Load trading accounts from environment variables.

    Supports numbered account pattern: ACCOUNT_1_KEY, ACCOUNT_1_FUNDER,
    ACCOUNT_1_SIG_TYPE, ACCOUNT_1_NAME, ACCOUNT_1_ACTIVE.

    Falls back to POLYMARKET_PRIVATE_KEY / POLYMARKET_FUNDER_ADDRESS if no
    numbered accounts are present.

    Returns:
        List of AccountConfig instances. Returns empty list if no credentials
        are configured.
    """
    load_dotenv()
    accounts: list[AccountConfig] = []

    i = 1
    while True:
        key = environ.get(f"ACCOUNT_{i}_KEY")
        if not key:
            break
        accounts.append(
            AccountConfig(
                name=environ.get(f"ACCOUNT_{i}_NAME", f"account_{i}"),
                private_key=key,
                funder_address=environ.get(f"ACCOUNT_{i}_FUNDER", ""),
                signature_type=int(environ.get(f"ACCOUNT_{i}_SIG_TYPE", "0")),
                active=environ.get(f"ACCOUNT_{i}_ACTIVE", "true").lower() == "true",
            )
        )
        i += 1

    # Fallback to main config if no numbered accounts found
    if not accounts:
        pk = environ.get("POLYMARKET_PRIVATE_KEY", "")
        if pk:
            accounts.append(
                AccountConfig(
                    name="main",
                    private_key=pk,
                    funder_address=environ.get("POLYMARKET_FUNDER_ADDRESS", ""),
                    signature_type=int(
                        environ.get("POLYMARKET_SIGNATURE_TYPE", "0")
                    ),
                    active=True,
                )
            )

    return accounts
