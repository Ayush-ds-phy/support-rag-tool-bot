from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid
from pydantic import BaseModel, Field, ValidationError, field_validator
from src.db import DEFAULT_DB_PATH, get_connection


class OrderStatusInput(BaseModel):
    order_id: str = Field(..., min_length=3, max_length=32)

    @field_validator("order_id")
    @classmethod
    def normalize_order_id(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("order_id cannot be blank")
        return cleaned


class EscalationTicketInput(BaseModel):
    order_id: str = Field(..., min_length=3, max_length=32)
    reason: str = Field(..., min_length=5, max_length=500)

    @field_validator("order_id")
    @classmethod
    def normalize_order_id(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("reason")
    @classmethod
    def clean_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise ValueError("reason must be at least 5 non-whitespace characters")
        return cleaned


def get_order_status(
    order_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    validated = OrderStatusInput(order_id=order_id)

    with get_connection(db_path) as con:
        rows = con.execute(
            """
            SELECT order_id, customer_name, item_name, is_custom,
                   amount_usd, status, ordered_at, estimated_delivery, delivered_at
            FROM orders
            WHERE order_id = ?
            """,
            [validated.order_id],
        ).fetchall()

    if not rows:
        return {"found": False, "order_id": validated.order_id, "error": "Order not found"}

    row = rows[0]
    return {
        "found": True,
        "order_id": row[0],
        "customer_name": row[1],
        "item_name": row[2],
        "is_custom": bool(row[3]),
        "amount_usd": float(row[4]),
        "status": row[5],
        "ordered_at": row[6].isoformat(),
        "estimated_delivery": row[7].isoformat(),
        "delivered_at": row[8].isoformat() if row[8] else None,
    }


def create_escalation_ticket(
    order_id: str,
    reason: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    validated = EscalationTicketInput(order_id=order_id, reason=reason)

    with get_connection(db_path) as con:
        exists = con.execute(
            "SELECT 1 FROM orders WHERE order_id = ?",
            [validated.order_id],
        ).fetchall()

        if not exists:
            return {
                "created": False,
                "order_id": validated.order_id,
                "error": "Cannot create escalation ticket: order_id does not exist",
            }

        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        created_at = datetime.now(timezone.utc).replace(tzinfo=None)

        con.execute(
            """
            INSERT INTO escalation_tickets (ticket_id, order_id, reason, created_at)
            VALUES (?, ?, ?, ?)
            """,
            [ticket_id, validated.order_id, validated.reason, created_at],
        )

    return {
        "created": True,
        "ticket_id": ticket_id,
        "order_id": validated.order_id,
        "reason": validated.reason,
        "created_at": created_at.isoformat(),
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_order_status",
        "description": (
            "Look up live order details from the database, including item name, "
            "whether the item is custom/personalized, price in USD, shipping status, "
            "and delivery dates."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The customer order ID, e.g. ORD-1001.",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "create_escalation_ticket",
        "description": (
            "Create a human support escalation ticket in the database for a valid order_id "
            "when policy criteria are met (e.g., delayed > 7 business days, damaged item "
            "over $200, or suspected unauthorized charges)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The verified customer order ID, e.g. ORD-1003.",
                },
                "reason": {
                    "type": "string",
                    "description": "Concise summary of why the order is being escalated.",
                },
            },
            "required": ["order_id", "reason"],
        },
    },
]


def execute_tool(
    name: str,
    arguments: dict[str, Any],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Validate arguments with Pydantic and execute the requested local tool."""
    try:
        if name == "get_order_status":
            validated = OrderStatusInput(**arguments)
            return get_order_status(order_id=validated.order_id, db_path=db_path)
        if name == "create_escalation_ticket":
            validated = EscalationTicketInput(**arguments)
            return create_escalation_ticket(
                order_id=validated.order_id,
                reason=validated.reason,
                db_path=db_path,
            )
        return {"error": f"Unknown tool: {name}"}
    except ValidationError as exc:
        return {"error": f"Invalid arguments for {name}: {exc.errors()}"}
    except Exception as exc:
        return {"error": f"Tool execution failed for {name}: {exc}"}