from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator


class STTResponse(BaseModel):
    language: str
    text: str


class AnswerRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        validation_alias=AliasChoices("question", "text"),
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


class AnswerResponse(BaseModel):
    confidence: Literal["confident", "unsure"]
    text_answer: str
    duration: float
    audio_base64: str
