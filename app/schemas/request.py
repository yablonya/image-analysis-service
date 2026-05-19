from pydantic import BaseModel, HttpUrl


class AnalyzeImageUrlRequest(BaseModel):
    image_url: HttpUrl
    filename: str | None = None
