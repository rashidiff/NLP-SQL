import json
import sqlite3
from http.server import HTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from nlp_sql.api import NlpSqlRequestHandler, handle_api_request
from nlp_sql.compiler import PostgresDialect, SqlCompiler
from nlp_sql.engine import NlpSqlEngine
from nlp_sql.executor import ExecutionPolicy, SQLiteExecutor
from nlp_sql.query_ast import (
    AggregationExpression,
    ColumnExpression,
    HavingPredicate,
    Predicate,
    QueryAST,
    QueryType,
)
from nlp_sql.result import SqlQuery
from nlp_sql.schema import SchemaRegistry
from nlp_sql.validator import ASTValidator


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "test.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE orders (customer_id INTEGER, amount REAL)")
        connection.executemany("INSERT INTO orders VALUES (?, ?)", [(1, 10), (1, 20), (2, 30)])
    return path


def test_http_rejects_non_object_json():
    server = HTTPServer(("127.0.0.1", 0), NlpSqlRequestHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for value in (None, [], 42, "hello", True):
            request = Request(
                f"http://127.0.0.1:{server.server_port}/parse",
                data=json.dumps(value).encode(),
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(HTTPError) as error:
                urlopen(request, timeout=5)
            assert error.value.code == 400
            assert json.load(error.value)["error"]["code"] == "INVALID_REQUEST"
        status, body = handle_api_request("/parse", {"query": "Show customers"}, NlpSqlEngine())
        assert status == 200 and body["success"]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_postgres_wildcards_and_identifiers():
    compiler = SqlCompiler(PostgresDialect())
    ast = QueryAST(
        QueryType.SELECT,
        "orders",
        select=(ColumnExpression("column", "*"), ColumnExpression("column", "orders.amount")),
        aggregations=(AggregationExpression("aggregation", "COUNT", "*"),),
    )
    assert compiler.compile(ast).sql == ('SELECT *, "orders"."amount", COUNT(*) FROM "orders"')


def test_not_in_and_having(database):
    validator = ASTValidator(SchemaRegistry.default())
    ast = QueryAST(
        QueryType.SELECT,
        "orders",
        select=(ColumnExpression("column", "customer_id"),),
        filters=(Predicate("customer_id", "NOT IN", (2, 3)),),
        group_by=("customer_id",),
        having=(HavingPredicate(AggregationExpression("aggregation", "COUNT", "*"), ">", 1),),
    )
    assert validator.validate(ast) is None
    compiled = SqlCompiler().compile(ast)
    assert SQLiteExecutor(database).execute(compiled) == [{"customer_id": 1}]
    pg = SqlCompiler(PostgresDialect()).compile(ast)
    assert '"customer_id" NOT IN ($1, $2)' in pg.sql
    assert "COUNT(*) > $3" in pg.sql
    assert pg.parameters == (2, 3, 1)


def test_invalid_aggregation_and_empty_list():
    validator = ASTValidator(SchemaRegistry.default())
    for function, column in (("SUM", "*"), ("COUNT", "missing")):
        ast = QueryAST(
            QueryType.SELECT,
            "orders",
            group_by=("customer_id",),
            having=(
                HavingPredicate(AggregationExpression("aggregation", function, column), ">", 1),
            ),
        )
        assert validator.validate(ast) is not None
    ast = QueryAST(QueryType.SELECT, "orders", filters=(Predicate("amount", "NOT IN", ()),))
    assert validator.validate(ast).code == "INVALID_VALUE"
    with pytest.raises(ValueError, match="NOT IN"):
        SqlCompiler().compile(ast)


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "2", None])
def test_invalid_row_limits(database, limit):
    with pytest.raises(ValueError, match="positive integer"):
        ExecutionPolicy(max_rows=limit)
    with pytest.raises(ValueError, match="positive integer"):
        SQLiteExecutor(database).execute(SqlQuery("SELECT * FROM orders", ()), limit)
    status, body = handle_api_request(
        "/execute", {"query": "Show customers", "max_rows": limit}, NlpSqlEngine()
    )
    assert status == 400 and body["error"]["code"] == "INVALID_REQUEST"


@pytest.mark.parametrize("suffix", ["", " LIMIT 1000", " LIMIT -1", " LIMIT 1"])
def test_policy_caps_results(database, suffix):
    executor = SQLiteExecutor(database, ExecutionPolicy(max_rows=2))
    rows = executor.execute(SqlQuery("SELECT * FROM orders" + suffix, ()), 100)
    assert len(rows) == (1 if suffix == " LIMIT 1" else 2)
    assert len(executor.execute(SqlQuery("SELECT * FROM orders" + suffix, ()), 1)) == 1
