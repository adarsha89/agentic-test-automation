import pytest

from agentic_qa_server.aws import Aws
from agentic_qa_server.settings import ServerSettings


@pytest.mark.parametrize(
    ("endpoint", "start"),
    [
        # real AWS: the address infra/modules/storage allows in the page's security policy
        (None, "https://files.s3.ap-south-1.amazonaws.com/"),
        ("http://localhost:4566", "http://localhost:4566/files"),
    ],
)
def test_links_go_to_the_region_of_the_bucket(
    settings: ServerSettings, endpoint: str | None, start: str
) -> None:
    update = {"aws_region": "ap-south-1", "bucket": "files", "aws_endpoint_url": endpoint}
    aws = Aws(settings.model_copy(update=update))
    assert aws.upload_link("orgs/1/a.txt", 10)["url"].startswith(start)
    assert aws.download_link("orgs/1/a.txt", "a.txt").startswith(start)
