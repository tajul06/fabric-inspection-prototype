"""Repository pattern for inspection record database operations."""

from app.models import InspectionRecord, db


class InspectionRepository:
    """Handles database operations for inspection records.

    Implements repository pattern to decouple route handlers from
    direct database access, improving testability and separation of concerns.
    """

    def save(self, record: InspectionRecord) -> None:
        """Save inspection record to database.

        Parameters
        ----------
        record:
            The inspection record to persist.
        """
        db.session.add(record)
        db.session.commit()

    def find_recent(self, limit: int = 8) -> list[InspectionRecord]:
        """Find most recent inspection records.

        Parameters
        ----------
        limit:
            Maximum number of records to return (default 8).

        Returns
        -------
        records:
            List of inspection records, most recent first.
        """
        return (
            InspectionRecord.query.order_by(
                InspectionRecord.created_at.desc(),
                InspectionRecord.id.desc(),
            )
            .limit(limit)
            .all()
        )

    def find_by_id(self, result_id: str) -> InspectionRecord | None:
        """Find inspection record by result ID.

        Parameters
        ----------
        result_id:
            The unique result identifier.

        Returns
        -------
        record:
            The inspection record, or None if not found.
        """
        return InspectionRecord.query.filter_by(result_id=result_id).first()
