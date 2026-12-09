"""Request and response models for the HTTP API."""

from pydantic import BaseModel, ConfigDict, Field


class BlogRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    topic: str = Field(
        min_length=3,
        max_length=300,
        description="What the blog post should be about.",
        examples=["How vector databases power RAG applications"],
    )
    language: str = Field(
        default="english",
        min_length=2,
        max_length=30,
        description="Language of the post. Anything other than English goes through the Translation Agent.",
        examples=["english", "french", "hindi"],
    )


class SourceOut(BaseModel):
    title: str
    url: str


class BlogResponse(BaseModel):
    topic: str
    language: str
    title: str
    markdown: str
    html: str
    sources: list[SourceOut]
