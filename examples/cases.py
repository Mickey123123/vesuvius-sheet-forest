"""Public comparison windows in native ZYX coordinates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    volume: str
    start: tuple[int, int, int]
    stop: tuple[int, int, int]
    axis: str
    microns: float

    @property
    def m7(self):
        return (
            f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{self.name}/"
            f"representations/predictions/surfaces/{self.volume}-surface-20260413222639-"
            "surface-m7-L0-th0.2.zarr/0"
        )


CASES = {
    "211": Case("PHerc0211", "20250821151803", (7680, 3072, 2688), (9216, 3648, 4224), "y", 9.362),
    "306": Case("PHerc0306B", "20250521133212", (8448, 2304, 3648), (9984, 3456, 5184), "y", 8.64),
    "841": Case(
        "PHerc0841", "20250821151531", (13632, 2880, 3264), (15168, 4416, 4416), "x", 9.366
    ),
    "1447": Case(
        "PHerc1447", "20250521151220", (12864, 3072, 4032), (14400, 4224, 5568), "y", 8.64
    ),
}
