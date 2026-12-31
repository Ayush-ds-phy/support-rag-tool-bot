from src.db import DEFAULT_DB_PATH, get_connection, init_schema, seed_orders


def main() -> None:
    init_schema(DEFAULT_DB_PATH)
    seed_orders(DEFAULT_DB_PATH)

    with get_connection(DEFAULT_DB_PATH) as con:
        count = con.execute("SELECT COUNT(*) FROM orders").fetchall()[0][0]

    print(f"Database ready at {DEFAULT_DB_PATH} ({count} orders seeded).")


if __name__ == "__main__":
    main()