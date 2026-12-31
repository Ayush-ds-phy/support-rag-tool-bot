import pytest
from pydantic import ValidationError
from src.db import get_connection, init_schema, seed_orders
from src.tools import create_escalation_ticket, get_order_status


@pytest.fixture
def test_db(tmp_path):
    db_path = tmp_path / "test_support.duckdb"
    init_schema(db_path)
    seed_orders(db_path)
    return db_path


def test_get_order_status_valid(test_db):
    res = get_order_status("  ord-1002 ", db_path=test_db)
    assert res["found"] is True
    assert res["order_id"] == "ORD-1002"
    assert res["is_custom"] is True
    assert res["status"] == "delivered"


def test_get_order_status_missing(test_db):
    res = get_order_status("ORD-9999", db_path=test_db)
    assert res["found"] is False
    assert res["order_id"] == "ORD-9999"


def test_create_escalation_ticket_persists_row(test_db):
    res = create_escalation_ticket(
        "ord-1003",
        "Shipment delayed more than 7 business days",
        db_path=test_db,
    )
    assert res["created"] is True
    assert res["ticket_id"].startswith("TKT-")

    with get_connection(test_db) as con:
        rows = con.execute(
            "SELECT ticket_id, order_id, reason, created_at FROM escalation_tickets WHERE ticket_id = ?",
            [res["ticket_id"]],
        ).fetchall()

    assert len(rows) == 1
    assert rows[0][0] == res["ticket_id"]
    assert rows[0][1] == "ORD-1003"
    assert rows[0][2] == "Shipment delayed more than 7 business days"
    assert rows[0][3] is not None


def test_escalation_ticket_guardrails(test_db):
    with pytest.raises(ValidationError):
        create_escalation_ticket("ORD-1003", "   ", db_path=test_db)

    res = create_escalation_ticket(
        "ORD-9999",
        "Customer reports missing item",
        db_path=test_db,
    )
    assert res["created"] is False

    with get_connection(test_db) as con:
        count = con.execute("SELECT COUNT(*) FROM escalation_tickets").fetchall()[0][0]
    assert count == 0


def test_sql_injection_resistance(test_db):
    res = get_order_status("ORD-1001' OR '1'='1", db_path=test_db)
    assert res["found"] is False