"""The errors JDogo raises. All are ValueError subclasses, so `except ValueError` keeps working."""


class JDogoError(ValueError):
    """Base class for every error JDogo raises about its input."""


class DecodeError(JDogoError):
    """The text is not valid JDogo (or JSON) and was not read; nothing is guessed."""


class LimitError(JDogoError):
    """A safety limit was reached: nesting depth, collection size or payload size."""
