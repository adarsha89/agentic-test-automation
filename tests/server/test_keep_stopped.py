"""The Lambda that stops a database AWS started, and never one a person started."""

import importlib.util
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import boto3
import pytest
from moto import mock_aws

LAMBDA = Path(__file__).parents[2] / "infra/modules/database/lambda/keep_stopped.py"


@pytest.fixture
def rds(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(key, "test")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
    with mock_aws():
        client = boto3.client("rds")
        client.create_db_instance(
            DBInstanceIdentifier="db",
            DBInstanceClass="db.t4g.micro",
            Engine="postgres",
            AllocatedStorage=20,
            MasterUsername="postgres",
            MasterUserPassword="not-a-secret",
        )
        yield client


def send(rds: Any, event_id: str) -> str:
    spec = importlib.util.spec_from_file_location("keep_stopped", LAMBDA)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    arn = rds.describe_db_instances()["DBInstances"][0]["DBInstanceArn"]
    detail = {"EventID": event_id, "SourceIdentifier": "db", "SourceArn": arn}
    answer: str = module.handler({"detail": detail}, None)
    return answer


def status(rds: Any) -> str:
    found: str = rds.describe_db_instances()["DBInstances"][0]["DBInstanceStatus"]
    return found


def test_a_database_a_person_started_keeps_running(rds: Any) -> None:
    assert send(rds, "RDS-EVENT-0088") == "left running"
    assert status(rds) == "available"


def test_a_database_aws_started_is_stopped_once(rds: Any) -> None:
    assert send(rds, "RDS-EVENT-0154") == "marked"
    assert status(rds) == "available"  # it is still starting: too early to stop
    assert send(rds, "RDS-EVENT-0088") == "stopped"
    assert status(rds) == "stopped"
    rds.start_db_instance(DBInstanceIdentifier="db")  # a person, later the same day
    assert send(rds, "RDS-EVENT-0088") == "left running"
    assert status(rds) == "available"
