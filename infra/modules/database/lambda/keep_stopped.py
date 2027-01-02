"""AWS starts a stopped database after 7 days, and it then costs money unnoticed.

0154: AWS is starting it. That is written down as a tag, because it can't be stopped yet.
0088: it is up. With the tag, stop it again; without, a person started it, so leave it alone."""

from typing import Any

import boto3

TAG = "started-by-aws"


def handler(event: dict[str, Any], _context: object) -> str:
    rds = boto3.client("rds")
    arn = event["detail"]["SourceArn"]
    if event["detail"]["EventID"] == "RDS-EVENT-0154":
        rds.add_tags_to_resource(ResourceName=arn, Tags=[{"Key": TAG, "Value": "true"}])
        return "marked"
    tags = rds.list_tags_for_resource(ResourceName=arn)["TagList"]
    if not any(tag["Key"] == TAG for tag in tags):
        return "left running"
    # first stop, then remove the tag: if stopping fails, Lambda's retry still finds it
    rds.stop_db_instance(DBInstanceIdentifier=event["detail"]["SourceIdentifier"])
    rds.remove_tags_from_resource(ResourceName=arn, TagKeys=[TAG])
    return "stopped"
