import logging
import mimetypes
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)


class ImageDownloadError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def guess_content_type_from_filename(filename: str | None) -> str | None:
    if not filename:
        return None

    guessed, _ = mimetypes.guess_type(filename)
    return guessed


def extract_filename_from_url(url: str) -> str | None:
    path = urlparse(url).path
    if not path:
        return None

    filename = path.split("/")[-1]
    return filename or None


def safe_url_for_logs(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


async def download_image_from_url(image_url: str) -> dict:
    timeout = httpx.Timeout(20.0, connect=10.0)
    safe_url = safe_url_for_logs(image_url)

    logger.info("Starting image download from URL: %s", safe_url)

    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.get(image_url)
    except httpx.ConnectTimeout as exc:
        logger.warning("Connect timeout while downloading image from URL: %s", safe_url)
        raise ImageDownloadError("Timed out while connecting to image URL", status_code=504) from exc
    except httpx.ReadTimeout as exc:
        logger.warning("Read timeout while downloading image from URL: %s", safe_url)
        raise ImageDownloadError("Timed out while downloading image", status_code=504) from exc
    except httpx.HTTPError as exc:
        logger.exception("HTTP error while downloading image from URL: %s", safe_url)
        raise ImageDownloadError("Failed to download image from URL", status_code=502) from exc

    if response.status_code != 200:
        logger.warning(
            "Unexpected image URL status code %s for URL: %s",
            response.status_code,
            safe_url,
        )
        raise ImageDownloadError(
            f"Image URL returned unexpected status code {response.status_code}",
            status_code=502,
        )

    file_bytes = response.content
    if not file_bytes:
        logger.warning("Downloaded image is empty from URL: %s", safe_url)
        raise ImageDownloadError("Downloaded image is empty", status_code=400)

    content_type = response.headers.get("content-type")
    if content_type:
        content_type = content_type.split(";")[0].strip()

    filename = extract_filename_from_url(str(response.url))

    if not content_type:
        content_type = guess_content_type_from_filename(filename)

    logger.info(
        "Image download completed: url=%s, filename=%s, content_type=%s, size_bytes=%s",
        safe_url,
        filename,
        content_type,
        len(file_bytes),
    )

    return {
        "file_bytes": file_bytes,
        "content_type": content_type,
        "filename": filename,
    }
