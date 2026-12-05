"""Read and write large JDogo tables row by row, without holding the whole text in memory.

Stability: stable.
"""
from ._streaming import JDogoStreamReader as StreamReader, JDogoStreamWriter as StreamWriter
from ._doc import iter_decode

__all__ = ["StreamReader", "StreamWriter", "iter_decode"]
