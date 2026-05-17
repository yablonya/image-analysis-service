from typing import Optional
from pydantic import BaseModel, Field


class ReceivedFileInfo(BaseModel):
    filename: str
    content_type: Optional[str]
    size_bytes: int


class ImageInfo(BaseModel):
    format: str
    width: int
    height: int
    mode: str


class FaceBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class FaceCropInfo(BaseModel):
    format: str
    width: int
    height: int


class AttributeItem(BaseModel):
    name: str
    value: Optional[bool] = None
    confidence: Optional[float] = None


class AnalyzeImageResponse(BaseModel):
    status: str
    face_detected: bool
    multiple_faces: bool
    face_count: int
    ready_for_attribute_extraction: bool
    received_file: ReceivedFileInfo
    image: Optional[ImageInfo] = None
    primary_face_bbox: Optional[FaceBox] = None
    crop: Optional[FaceCropInfo] = None
    attributes: list[AttributeItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None
