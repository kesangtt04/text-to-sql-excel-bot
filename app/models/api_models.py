from pydantic import BaseModel

class GenerateSQLRequest(BaseModel):
    question: str
    table_name: str | None = None

class GenerateSQLResponse(BaseModel):
    success: bool
    sql: str
    error: str | None
    source: str | None = None
    match_score: float | None = None
    suggested_template: dict | None = None
    source_label: str | None = None
    source_detail: dict | None = None

class AnalyzeExcelRequest(BaseModel):
    filename: str
    table_name: str | None = None

class AskRequest(BaseModel):
    question: str
    table_name: str | None = None

class SaveTemplateRequest(BaseModel):
    description: str
    question_patterns: list[str]
    sql: str
    table_name: str | None = None
    rating: float | None = None
    verified: bool = True

class TeachQAResquest(BaseModel):
    question: str
    sql: str
    table_name: str | None = None
    rating: float = 1.0
    verified: bool = True
    description: str = ""
    question_patterns: list[str] | None = None

class TeachRatingRequest(BaseModel):
    rating: float

class ExecuteSQLRequest(BaseModel):
    sql: str
    original_sql: str | None = None
    original_source: dict | None = None

class DebugTestQuestionRequest(BaseModel):
    question: str
    table_name: str | None = None
