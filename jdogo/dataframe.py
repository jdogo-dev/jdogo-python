"""pandas and polars DataFrames to and from JDogo.

Importing this module also registers the ``df.jdogo`` accessor when pandas is installed
(``df.jdogo.encode()``, ``df.jdogo.schema_card()``, ``df.jdogo.ask(question, llm)``).
Needs the ``pandas`` extra (``pip install "jdogo[pandas]"``) or polars.

Stability: stable.
"""
from ._adapters import (
    from_dataframe,
    to_dataframe,
    dataframe_to_schema_card as schema_card,
    register_pandas_accessor,
)

__all__ = ["from_dataframe", "to_dataframe", "schema_card", "register_pandas_accessor"]
