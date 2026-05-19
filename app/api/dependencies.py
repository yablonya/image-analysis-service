from fastapi import Header, HTTPException, status

from app.core.settings import get_settings


async def verify_internal_api_key(
    x_internal_api_key: str | None = Header(default=None),
) -> None:
    settings = get_settings()

    if not x_internal_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing internal API key",
        )

    if x_internal_api_key != settings.internal_api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid internal API key",
        )
