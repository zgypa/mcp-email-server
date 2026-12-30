"""Exercise attachment listing and download using synthetic certified-mail envelopes."""

import asyncio
from email.parser import BytesParser
from email.policy import default
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from mcp_email_server.emails.classic import EmailClient


@pytest.fixture
def email_client(email_server):
    return EmailClient(email_server)


@pytest_asyncio.fixture
async def mock_imap():
    imap = AsyncMock()
    imap._client_task = asyncio.get_running_loop().create_future()
    imap._client_task.set_result(None)
    imap.id.return_value.result = "OK"
    return imap


@pytest.fixture
def pec_message():
    return (
        b"From: receipt@example.invalid\r\n"
        b"To: recipient@example.invalid\r\n"
        b"Subject: Synthetic certified-mail envelope\r\n"
        b"Date: Sat, 26 Dec 2026 12:00:00 +0000\r\n"
        b"MIME-Version: 1.0\r\n"
        b'Content-Type: multipart/mixed; boundary="envelope"\r\n\r\n'
        b"--envelope\r\nContent-Type: text/plain\r\n\r\nSynthetic receipt.\r\n"
        b"--envelope\r\nContent-Type: message/rfc822\r\n"
        b'Content-Disposition: attachment; filename="postacert.eml"\r\n\r\n'
        b"From: sender@example.invalid\r\n"
        b"To: recipient@example.invalid\r\n"
        b"Subject: Synthetic enclosed message\r\n"
        b"MIME-Version: 1.0\r\n"
        b'Content-Type: multipart/mixed; boundary="enclosed"\r\n\r\n'
        b"--enclosed\r\nContent-Type: text/plain\r\n\r\nSynthetic message body.\r\n"
        b"--enclosed\r\nContent-Type: application/pdf\r\n"
        b'Content-Disposition: attachment; filename="report.pdf"\r\n'
        b"Content-Transfer-Encoding: base64\r\n\r\nJVBERi1zeW50aGV0aWM=\r\n"
        b"--enclosed--\r\n--envelope--\r\n"
    )


@pytest.mark.asyncio
async def test_download_listed_rfc822_attachment(email_client, mock_imap, pec_message, tmp_path):
    assert email_client._parse_email_data(pec_message)["attachments"] == ["postacert.eml", "report.pdf"]
    envelope = BytesParser(policy=default).parsebytes(pec_message)
    attached_message = next(part for part in envelope.walk() if part.get_filename() == "postacert.eml")
    assert attached_message.get_payload(decode=True) is None

    destination = tmp_path / "postacert.eml"
    with (
        patch.object(email_client, "_imap_connect", return_value=mock_imap),
        patch.object(email_client, "_fetch_email_with_formats", return_value=[b"HEADER", bytearray(pec_message)]),
    ):
        result = await email_client.download_attachment("123", "postacert.eml", str(destination))

    enclosed = BytesParser(policy=default).parsebytes(destination.read_bytes())
    assert enclosed["Subject"] == "Synthetic enclosed message"
    assert (
        next(part for part in enclosed.walk() if part.get_filename() == "report.pdf").get_payload(decode=True)
        == b"%PDF-synthetic"
    )
    assert result["mime_type"] == "message/rfc822"
    assert result["size"] == destination.stat().st_size
    mock_imap.logout.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("disposition", ["attachment", "inline", None])
async def test_download_uses_listed_decoded_filename(email_client, mock_imap, pec_message, tmp_path, disposition):
    header = (
        f"Content-Disposition: {disposition}; filename*=utf-8''ricevuta%20%C3%A8.eml\r\n".encode()
        if disposition
        else b""
    )
    raw_email = pec_message.replace(
        b'Content-Type: message/rfc822\r\nContent-Disposition: attachment; filename="postacert.eml"\r\n',
        b"Content-Type: message/rfc822; name*=utf-8''ricevuta%20%C3%A8.eml\r\n" + header,
    )
    assert email_client._parse_email_data(raw_email)["attachments"] == ["ricevuta è.eml", "report.pdf"]
    destination = tmp_path / "download.eml"
    with (
        patch.object(email_client, "_imap_connect", return_value=mock_imap),
        patch.object(email_client, "_fetch_email_with_formats", return_value=[b"HEADER", bytearray(raw_email)]),
    ):
        result = await email_client.download_attachment("123", "ricevuta è.eml", str(destination))
    assert result["attachment_name"] == "ricevuta è.eml"
    assert BytesParser(policy=default).parsebytes(destination.read_bytes())["Subject"] == "Synthetic enclosed message"


@pytest.mark.asyncio
@pytest.mark.parametrize("disposition", ["attachment", "inline", None])
async def test_download_file_inside_attached_message(email_client, mock_imap, pec_message, tmp_path, disposition):
    header = f'Content-Disposition: {disposition}; filename="report.pdf"\r\n'.encode() if disposition else b""
    raw_email = pec_message.replace(
        b'Content-Type: application/pdf\r\nContent-Disposition: attachment; filename="report.pdf"\r\n',
        b'Content-Type: application/pdf; name="report.pdf"\r\n' + header,
    )
    assert email_client._parse_email_data(raw_email)["attachments"] == ["postacert.eml", "report.pdf"]
    destination = tmp_path / "report.pdf"
    with (
        patch.object(email_client, "_imap_connect", return_value=mock_imap),
        patch.object(email_client, "_fetch_email_with_formats", return_value=[b"HEADER", bytearray(raw_email)]),
    ):
        result = await email_client.download_attachment("123", "report.pdf", str(destination))
    assert destination.read_bytes() == b"%PDF-synthetic"
    assert result["mime_type"] == "application/pdf"


@pytest.mark.asyncio
async def test_download_recursively_attached_message(email_client, mock_imap, pec_message, tmp_path):
    raw_email = pec_message.replace(
        b"--enclosed--\r\n",
        b"--enclosed\r\nContent-Type: message/rfc822\r\n"
        b'Content-Disposition: inline; filename="nested.eml"\r\n\r\n'
        b"Subject: Synthetic nested message\r\nContent-Type: text/plain\r\n\r\nNested body.\r\n"
        b"--enclosed--\r\n",
    )
    assert email_client._parse_email_data(raw_email)["attachments"] == ["postacert.eml", "report.pdf", "nested.eml"]
    destination = tmp_path / "nested.eml"
    with (
        patch.object(email_client, "_imap_connect", return_value=mock_imap),
        patch.object(email_client, "_fetch_email_with_formats", return_value=[b"HEADER", bytearray(raw_email)]),
    ):
        await email_client.download_attachment("123", "nested.eml", str(destination))
    message = BytesParser(policy=default).parsebytes(destination.read_bytes())
    assert message["Subject"] == "Synthetic nested message"
    assert message.get_content().strip() == "Nested body."


@pytest.mark.asyncio
async def test_missing_attachment_does_not_create_file(email_client, mock_imap, pec_message, tmp_path):
    destination = tmp_path / "missing.eml"
    with (
        patch.object(email_client, "_imap_connect", return_value=mock_imap),
        patch.object(email_client, "_fetch_email_with_formats", return_value=[b"HEADER", bytearray(pec_message)]),
        pytest.raises(ValueError, match=r"Attachment 'missing\.eml' not found"),
    ):
        await email_client.download_attachment("123", "missing.eml", str(destination))
    assert not destination.exists()
    mock_imap.logout.assert_awaited_once()
