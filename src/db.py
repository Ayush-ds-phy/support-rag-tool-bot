from pathlib import Path
import duckdb

DEFAULT_DB_PATH = Path("data/support.duckdb")


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


def init_schema(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id VARCHAR PRIMARY KEY,
                customer_name VARCHAR NOT NULL,
                item_name VARCHAR NOT NULL,
                is_custom BOOLEAN NOT NULL,
                amount_usd DOUBLE NOT NULL,
                status VARCHAR NOT NULL,
                ordered_at TIMESTAMP NOT NULL,
                estimated_delivery DATE NOT NULL,
                delivered_at TIMESTAMP
            );
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS escalation_tickets (
                ticket_id VARCHAR PRIMARY KEY,
                order_id VARCHAR NOT NULL,
                reason VARCHAR NOT NULL,
                created_at TIMESTAMP NOT NULL
            );
        """)


def seed_orders(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    sample_orders = [
        # Standard delivered order (eligible for 30-day return)
        ("ORD-1001", "Aarav Sen", "Mechanical Keyboard", False, 120.00, "delivered",
         "2026-12-10 10:15:00", "2026-12-16", "2026-12-15 14:20:00"),
        # Custom delivered order (non-returnable unless damaged)
        ("ORD-1002", "Meera Nair", "Engraved Desk Mat", True, 65.00, "delivered",
         "2026-12-14 09:00:00", "2026-12-20", "2026-12-20 11:05:00"),
        # Severely delayed high-value order (triggers escalation rule)
        ("ORD-1003", "Rohan Das", "Noise-Cancelling Headphones", False, 249.99, "delayed",
         "2026-12-01 16:45:00", "2026-12-08", None),
        # In-transit order (within normal shipping window)
        ("ORD-1004", "Priya Roy", "USB-C Docking Station", False, 89.50, "in_transit",
         "2026-12-26 12:30:00", "2027-01-02", None),
        # Delivered > 30 days ago (outside return window, inside 1-year warranty)
        ("ORD-1005", "Kabir Mehta", "4K Webcam", False, 179.00, "delivered",
         "2026-10-15 08:20:00", "2026-10-21", "2026-10-20 17:10:00"),
        # Cancelled order
        ("ORD-1006", "Sneha Bose", "Laptop Stand", False, 45.00, "cancelled",
         "2026-12-22 19:00:00", "2026-12-28", None),
    ]

    with get_connection(db_path) as con:
        con.executemany("""
            INSERT OR REPLACE INTO orders (
                order_id, customer_name, item_name, is_custom,
                amount_usd, status, ordered_at, estimated_delivery, delivered_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, sample_orders)