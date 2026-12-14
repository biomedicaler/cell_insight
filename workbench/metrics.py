"""Read-only raw metric pages; no interpolation, invented zeros or ML imports."""
from __future__ import annotations

from pydantic import TypeAdapter

from .contracts import UUIDString
from .db import Database
from .repository import NotFound


class MetricsService:
    """Stable insertion-ID paging over one SQLite read snapshot.

    raw_count is the total matching points in this snapshot, including earlier
    pages. A bounded page is not a sampled/full curve: clients follow the cursor
    and use each point's explicit axis_value rather than its position in a list.
    """
    def __init__(self, database: Database, gate=None):
        self.database, self.gate = database, gate

    def query(self, run_id, *, series_key=None, axis=None, from_value=None,
              to_value=None, after_id=0, max_points=1000):
        if self.gate is not None:
            self.gate()
        TypeAdapter(UUIDString).validate_python(run_id)
        if series_key is not None and (type(series_key) is not str or not 1 <= len(series_key) <= 512):
            raise ValueError("series_key must contain from 1 to 512 characters")
        if axis is not None and axis not in {"optimizer_step", "epoch", "summary"}:
            raise ValueError("Unsupported metric axis")
        for name, value in (("after_id", after_id), ("from_value", from_value), ("to_value", to_value)):
            if value is not None and (type(value) is not int or not 0 <= value <= 2**63 - 1):
                raise ValueError(name + " must be a nonnegative SQLite integer")
        if type(max_points) is not int or not 1 <= max_points <= 2000:
            raise ValueError("max_points must be from 1 to 2000")
        if from_value is not None and to_value is not None and from_value > to_value:
            raise ValueError("from_value must not exceed to_value")
        if (from_value is not None or to_value is not None) and axis is None:
            raise ValueError("Coordinate range filtering requires an explicit axis")
        clauses, arguments = ["run_id=?"], [run_id]
        for name, value, operator in (("series_key", series_key, "="), ("axis", axis, "="),
                                      ("axis_value", from_value, ">="), ("axis_value", to_value, "<=")):
            if value is not None:
                clauses.append(name + operator + "?")
                arguments.append(value)
        where = " AND ".join(clauses)
        with self.database.read() as connection:
            if connection.execute("SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone() is None:
                raise NotFound("Run does not exist")
            raw_count = connection.execute("SELECT count(*) FROM metrics WHERE " + where, arguments).fetchone()[0]
            watermark = connection.execute("SELECT coalesce(max(id),0) FROM metrics").fetchone()[0]
            rows = connection.execute("SELECT * FROM metrics WHERE " + where + " AND id>? ORDER BY id LIMIT ?",
                                      (*arguments, after_id, max_points + 1)).fetchall()
        has_more = len(rows) > max_points
        points = [dict(row) for row in rows[:max_points]]
        return {"run_id": run_id, "points": points, "raw_count": raw_count, "sampled": False,
                "ordering": "id", "has_more": has_more,
                "next_cursor": points[-1]["id"] if points else after_id, "watermark": watermark}
