"""The errors JDogo raises. All are ValueError subclasses, so `except ValueError` keeps working."""


class JDogoError(ValueError):
    """Base class for every error JDogo raises about its input."""


class DecodeError(JDogoError):
    """The text is not valid JDogo (or JSON) and was not read; nothing is guessed."""


class LimitError(JDogoError):
    """A safety limit was reached: nesting depth, collection size or payload size."""


class EncodeError(JDogoError):
    """The value holds something JSON has no form for (a set, a date, a Decimal, bytes, a non-string key,
    any other object), so it cannot be written without changing it. Convert it first, for example a date
    to an ISO string."""
