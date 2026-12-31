"""Squares in Squares toolkit: interval verifier, monotonic store, config, and solver bridges."""
from squares.config import get_competition, get_default_workers, load_dotenv
from squares.store import BestStore
from squares.verifier import verify_csv, verify_puzzle_rows, verify_puzzle_rows_dual_route

__all__ = [
    "BestStore",
    "get_competition",
    "get_default_workers",
    "load_dotenv",
    "verify_csv",
    "verify_puzzle_rows",
    "verify_puzzle_rows_dual_route",
]
