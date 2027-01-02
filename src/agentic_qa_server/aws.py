"""S3, SQS and KMS (LocalStack here, AWS elsewhere): the same calls, another endpoint."""

import asyncio
import json
import uuid
from collections.abc import Mapping
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from agentic_qa_server.settings import ServerSettings


class Aws:
    def __init__(self, settings: ServerSettings) -> None:
        self.settings = settings
        config = Config(
            region_name=settings.aws_region,
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
            connect_timeout=5,
            read_timeout=30,
            # virtual: links name the bucket's own region. Without it they use the global address,
            # which redirects for a new bucket, and a browser's upload does not survive that
            s3={"addressing_style": "path" if settings.aws_endpoint_url else "virtual"},
            proxies={},  # AWS is reached directly, never through the customers' way out
        )

        def client(name: str, url: str | None) -> Any:
            return boto3.client(name, endpoint_url=url, config=config)

        self._s3 = client("s3", settings.aws_endpoint_url)
        self._links = client("s3", settings.aws_public_endpoint_url or settings.aws_endpoint_url)
        self._sqs = client("sqs", settings.aws_endpoint_url)
        self._kms = client("kms", settings.aws_endpoint_url)
        self._urls: dict[str, str] = {}

    # ---- files ------------------------------------------------------------------------------

    def upload_link(self, key: str, max_bytes: int) -> dict[str, Any]:
        """A form the browser posts one file with, straight to S3, for five minutes."""
        link: dict[str, Any] = self._links.generate_presigned_post(
            self.settings.bucket,
            key,
            Conditions=[["content-length-range", 1, max_bytes]],
            ExpiresIn=300,
        )
        return link

    def download_link(self, key: str, filename: str) -> str:
        link: str = self._links.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": self.settings.bucket,
                "Key": key,
                "ResponseContentDisposition": f'attachment; filename="{filename}"',
            },
            ExpiresIn=300,
        )
        return link

    async def size(self, key: str) -> int | None:
        try:
            head = await asyncio.to_thread(
                self._s3.head_object, Bucket=self.settings.bucket, Key=key
            )
        except ClientError:
            return None
        return int(head["ContentLength"])

    async def get(self, key: str, max_bytes: int) -> bytes:
        def read() -> bytes:
            body = self._s3.get_object(Bucket=self.settings.bucket, Key=key)["Body"]
            data: bytes = body.read(max_bytes + 1)
            return data

        data = await asyncio.to_thread(read)
        if len(data) > max_bytes:
            raise ValueError("the file is larger than allowed")
        return data

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        await asyncio.to_thread(
            self._s3.put_object,
            Bucket=self.settings.bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )

    async def delete_prefix(self, prefix: str) -> None:
        def delete() -> None:
            pages = self._s3.get_paginator("list_objects_v2")
            for page in pages.paginate(Bucket=self.settings.bucket, Prefix=prefix):
                keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
                if keys:
                    self._s3.delete_objects(Bucket=self.settings.bucket, Delete={"Objects": keys})

        await asyncio.to_thread(delete)

    # ---- queues -----------------------------------------------------------------------------

    def _queue(self, name: str) -> str:
        if name not in self._urls:
            self._urls[name] = self._sqs.get_queue_url(QueueName=name)["QueueUrl"]
        return self._urls[name]

    async def send(self, queue: str, message: Mapping[str, Any]) -> None:
        def send() -> None:
            self._sqs.send_message(QueueUrl=self._queue(queue), MessageBody=json.dumps(message))

        await asyncio.to_thread(send)

    async def receive(self, queue: str, visible_after_s: int) -> tuple[dict[str, Any], str] | None:
        def receive() -> list[dict[str, Any]]:
            found = self._sqs.receive_message(
                QueueUrl=self._queue(queue),
                MaxNumberOfMessages=1,
                WaitTimeSeconds=10,
                VisibilityTimeout=visible_after_s,
            )
            messages: list[dict[str, Any]] = found.get("Messages", [])
            return messages

        found = await asyncio.to_thread(receive)
        if not found:
            return None
        return json.loads(found[0]["Body"]), found[0]["ReceiptHandle"]

    async def hold(self, queue: str, receipt: str, seconds: int) -> None:
        await asyncio.to_thread(
            self._sqs.change_message_visibility,
            QueueUrl=self._queue(queue),
            ReceiptHandle=receipt,
            VisibilityTimeout=seconds,
        )

    async def done(self, queue: str, receipt: str) -> None:
        await asyncio.to_thread(
            self._sqs.delete_message, QueueUrl=self._queue(queue), ReceiptHandle=receipt
        )

    # ---- secrets (H10) ------------------------------------------------------------------------

    @staticmethod
    def _bound_to(org: uuid.UUID, workspace: uuid.UUID, name: str) -> dict[str, str]:
        """KMS refuses to decrypt with another context, so a ciphertext copied to another
        workspace's row is useless."""
        return {"org": str(org), "workspace": str(workspace), "name": name}

    async def encrypt(self, org: uuid.UUID, workspace: uuid.UUID, name: str, value: str) -> bytes:
        answer = await asyncio.to_thread(
            self._kms.encrypt,
            KeyId=self.settings.kms_key,
            Plaintext=value.encode(),
            EncryptionContext=self._bound_to(org, workspace, name),
        )
        blob: bytes = answer["CiphertextBlob"]
        return blob

    async def decrypt(self, org: uuid.UUID, workspace: uuid.UUID, name: str, blob: bytes) -> str:
        answer = await asyncio.to_thread(
            self._kms.decrypt,
            KeyId=self.settings.kms_key,
            CiphertextBlob=blob,
            EncryptionContext=self._bound_to(org, workspace, name),
        )
        text: bytes = answer["Plaintext"]
        return text.decode()


def prefix(org: uuid.UUID, workspace: uuid.UUID) -> str:
    return f"orgs/{org}/workspaces/{workspace}/"
