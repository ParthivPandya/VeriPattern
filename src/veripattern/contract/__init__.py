"""Automatic data contracts: infer proposals, approve them, validate data, compare versions."""

from veripattern.contract.compare import ContractChange, ContractDiff, compare_contracts
from veripattern.contract.infer import infer
from veripattern.contract.jsonschema import from_json_schema, to_json_schema
from veripattern.contract.model import ColumnContract, Contract


def load(path: str) -> Contract:
    """Load a ``.yaml``/``.yml``/``.json`` contract (parsed as data; never executed)."""
    return Contract.load(path)


__all__ = [
    "ColumnContract",
    "Contract",
    "ContractChange",
    "ContractDiff",
    "compare_contracts",
    "from_json_schema",
    "infer",
    "load",
    "to_json_schema",
]
