from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """Persistent researcher account model (retained and extended from Lab 10)."""
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(150), nullable=False, default='Researcher')
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password = db.Column(db.String(256), nullable=False)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return f'<User {self.email}>'


class AnalysisRun(db.Model):
    """Audit log recording pipeline executions, row counts, and runtime metrics."""
    __tablename__ = 'analysis_runs'

    id = db.Column(db.Integer, primary_key=True)
    topic_id = db.Column(db.String(32), nullable=False, default='AUT-03')
    dataset_name = db.Column(db.String(200), nullable=False)
    filter_spec = db.Column(db.String(256), nullable=False)
    raw_rows = db.Column(db.Integer, nullable=False)
    cleaned_rows = db.Column(db.Integer, nullable=False)
    execution_ms = db.Column(db.Float, nullable=False)
    triggered_by = db.Column(db.String(150), nullable=False)
    ran_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )

    def __repr__(self) -> str:
        return f'<AnalysisRun {self.topic_id} n={self.cleaned_rows}>'
