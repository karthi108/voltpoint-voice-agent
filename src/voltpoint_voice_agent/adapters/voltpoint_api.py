"""Reserved production adapter. Strictly disabled pending VOLTPOINT authorization."""

class RealVoltPointApiDisabled(RuntimeError):
    pass


class VoltPointReadOnlyApi:
    def __init__(self, *args: object, **kwargs: object) -> None:
        raise RealVoltPointApiDisabled(
            "VOLTPOINT integration is NOT implemented or approved. "
            "Use DATA_SOURCE=mock. Never use LiveKit/vendor credentials for CPMS."
        )
