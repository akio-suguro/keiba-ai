import unittest
from unittest.mock import patch

from sqlalchemy import create_engine, text

from scripts import database


class DatabaseConnectionTests(unittest.TestCase):
    def test_table_columns_closes_only_its_own_read_transaction(self):
        engine = create_engine("sqlite://")
        try:
            with engine.connect() as connection:
                connection.execute(
                    text("CREATE TABLE sample (value INTEGER)")
                ).close()
                connection.commit()

                self.assertEqual(
                    database.table_columns(connection, "sample"),
                    {"value"},
                )
                self.assertFalse(connection.in_transaction())

                connection.execute(text("SELECT 1")).close()
                self.assertTrue(connection.in_transaction())
                self.assertEqual(
                    database.table_columns(connection, "sample"),
                    {"value"},
                )
                self.assertTrue(connection.in_transaction())
                connection.rollback()
        finally:
            engine.dispose()

    def test_sqlalchemy_read_transaction_must_be_closed_before_write(self):
        engine = create_engine("sqlite://")
        try:
            with engine.connect() as connection:
                with database.transaction(connection):
                    result = database.execute(
                        connection,
                        "CREATE TABLE sample (value INTEGER)",
                    )
                    self.assertTrue(result.closed)

                self.assertFalse(connection.in_transaction())
                rows = database.read_sql_query(
                    "SELECT value FROM sample",
                    connection,
                )
                self.assertTrue(rows.empty)
                self.assertTrue(connection.in_transaction())

                with self.assertRaisesRegex(
                    RuntimeError,
                    "idle SQLAlchemy connection",
                ):
                    with database.transaction(connection):
                        database.execute(
                            connection,
                            "INSERT INTO sample (value) VALUES (?)",
                            (1,),
                        )
                self.assertTrue(connection.in_transaction())

                connection.commit()
                with database.transaction(connection):
                    result = database.execute(
                        connection,
                        "INSERT INTO sample (value) VALUES (?)",
                        (1,),
                    )
                    self.assertTrue(result.closed)
        finally:
            engine.dispose()

    def test_neon_pooler_disables_psycopg_prepared_statements(self):
        database.get_engine.cache_clear()
        try:
            with (
                patch(
                    "scripts.database.database_url",
                    return_value=(
                        "postgresql+psycopg://user:pass@"
                        "ep-example-pooler.region.aws.neon.tech/db"
                    ),
                ),
                patch("scripts.database.create_engine") as create_engine_mock,
            ):
                database.get_engine()

            connect_args = create_engine_mock.call_args.kwargs["connect_args"]
            self.assertIsNone(connect_args["prepare_threshold"])
        finally:
            database.get_engine.cache_clear()


if __name__ == "__main__":
    unittest.main()
