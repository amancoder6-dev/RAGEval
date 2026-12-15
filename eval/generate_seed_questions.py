from __future__ import annotations

import json
from pathlib import Path


def entry(question_id: str, category: str, question: str, answer: str, path: str, section: str, evidence: str, answerable: bool = True) -> dict:
    return {
        "question_id": question_id,
        "category": category,
        "question": question,
        "ground_truth_answer": answer,
        "expected_doc_path": path,
        "expected_section": section,
        "expected_evidence_span": evidence,
        "is_answerable": answerable,
    }


factual = [
    ("What HTTP status code does FastAPI return for request validation errors?", "FastAPI returns HTTP status code 422 Unprocessable Entity for request validation errors.", "handling-errors.md", "Handling Errors", "422 Unprocessable Entity"),
    ("What are path parameters in FastAPI?", "Path parameters are required path variables declared in a function signature.", "path-parameters.md", "Path Parameters", "required path variables"),
    ("How are query parameters identified?", "Function parameters not declared as path parameters are interpreted as query parameters.", "query-parameters.md", "Query Parameters", "interpreted as query parameters"),
    ("What declares a JSON request body in FastAPI?", "Pydantic models declare JSON request body fields in FastAPI.", "request-body.md", "Request Body", "Pydantic models"),
    ("What is the default successful HTTP status code?", "The default successful HTTP status code for an operation is 200 OK.", "status-codes.md", "Status Codes", "200 OK"),
    ("What status code is commonly used for successful POST resource creation?", "FastAPI commonly uses status code 201 Created for POST operations that create resources.", "post-status.md", "POST Status", "201 Created"),
    ("How are shared dependencies declared?", "The Depends function declares shared dependencies for FastAPI path operations.", "dependencies.md", "Dependencies", "Depends"),
    ("What class provides bearer-token authentication?", "FastAPI provides OAuth2PasswordBearer for bearer token authentication.", "oauth2.md", "OAuth2", "OAuth2PasswordBearer"),
    ("What middleware handles browser cross-origin requests?", "CORSMiddleware handles cross-origin browser requests.", "cors.md", "CORS", "CORSMiddleware"),
    ("How is middleware registered?", "Use app.add_middleware to register middleware in FastAPI.", "middleware.md", "Middleware", "app.add_middleware"),
    ("What does BackgroundTasks.run_in_threadpool do?", "BackgroundTasks.run_in_threadpool executes synchronous background functions when needed.", "background-tasks.md", "Background Tasks", "run_in_threadpool"),
    ("What class represents a WebSocket endpoint?", "The WebSocket class provides the websocket endpoint, receive, and send operations.", "websockets.md", "WebSockets", "WebSocket"),
    ("What library does TestClient use?", "TestClient uses httpx and lets tests call the FastAPI application directly.", "testing.md", "Testing", "httpx"),
    ("What does jsonable_encoder convert?", "jsonable_encoder converts Pydantic models and database objects into JSON-compatible values.", "json-compatible.md", "JSON Compatible Encoder", "JSON-compatible values"),
    ("What does the Header class declare?", "The Header class declares header request parameters and supports convert_underscores.", "headers.md", "Headers", "header request parameters"),
    ("What does the Cookie class declare?", "The Cookie class declares cookie request parameters.", "cookies.md", "Cookies", "cookie request parameters"),
    ("What does Form declare?", "Form declares an x-www-form-urlencoded or multipart form field.", "forms.md", "Form Data", "x-www-form-urlencoded"),
    ("What methods does UploadFile provide?", "UploadFile provides async file upload methods including read and write.", "files.md", "File Uploads", "read and write"),
    ("What does response_model control?", "The response_model parameter filters and validates response data.", "response-model.md", "Response Models", "filters and validates"),
    ("How does lifespan handle startup and shutdown?", "The lifespan async context manager performs startup and shutdown events.", "lifespan.md", "Lifespan", "startup and shutdown"),
]

exact = [
    ("Which identifier returns validation errors as status 422?", "422 Unprocessable Entity", "handling-errors.md", "Handling Errors", "422 Unprocessable Entity"),
    ("Name the parameter type used for required path variables.", "Path parameters", "path-parameters.md", "Path Parameters", "Path parameters"),
    ("Name the function used to declare dependencies.", "Depends", "dependencies.md", "Dependencies", "Depends"),
    ("Name the FastAPI bearer-token helper.", "OAuth2PasswordBearer", "oauth2.md", "OAuth2", "OAuth2PasswordBearer"),
    ("Name the CORS middleware class.", "CORSMiddleware", "cors.md", "CORS", "CORSMiddleware"),
    ("Name the middleware registration method.", "app.add_middleware", "middleware.md", "Middleware", "app.add_middleware"),
    ("Name the threadpool method on BackgroundTasks.", "run_in_threadpool", "background-tasks.md", "Background Tasks", "run_in_threadpool"),
    ("Name the WebSocket endpoint class.", "WebSocket", "websockets.md", "WebSockets", "WebSocket"),
    ("Name the HTTP test client.", "TestClient", "testing.md", "Testing", "TestClient"),
    ("Name the JSON conversion helper.", "jsonable_encoder", "json-compatible.md", "JSON Compatible Encoder", "jsonable_encoder"),
    ("Name the header parameter class.", "Header", "headers.md", "Headers", "Header"),
    ("Name the cookie parameter class.", "Cookie", "cookies.md", "Cookies", "Cookie"),
    ("Name the upload object class.", "UploadFile", "files.md", "File Uploads", "UploadFile"),
    ("Name the parameter that filters responses.", "response_model", "response-model.md", "Response Models", "response_model"),
    ("Name the reusable operation router class.", "APIRouter", "routers.md", "Routers", "APIRouter"),
]

synthesis = [
    ("How should a POST endpoint combine resource status and response filtering?", "Use 201 Created for successful resource creation and response_model to filter and validate returned data.", "post-status.md", "POST Status", "201 Created"),
    ("How can middleware and CORS work together?", "Register CORSMiddleware with app.add_middleware and configure its allowed origins and headers.", "cors.md", "CORS", "CORSMiddleware"),
    ("How do dependencies and database sessions relate?", "Declare shared dependencies with Depends and create database sessions per request, closing them afterward.", "dependencies.md", "Dependencies", "Depends"),
    ("How can WebSockets and background tasks be distinguished?", "WebSocket handles bidirectional endpoint communication while BackgroundTasks executes synchronous work in a threadpool.", "websockets.md", "WebSockets", "WebSocket"),
    ("How should request body and validation errors be handled?", "Declare Pydantic request body fields and FastAPI returns 422 Unprocessable Entity for validation failures.", "request-body.md", "Request Body", "Pydantic models"),
    ("How can testing cover middleware behavior?", "TestClient calls the FastAPI app directly, while app.add_middleware registers middleware to test.", "testing.md", "Testing", "TestClient"),
    ("How do Header and Cookie parameters differ from query parameters?", "Header and Cookie declare HTTP headers and cookies, while query parameters come from ordinary function parameters.", "headers.md", "Headers", "Header"),
    ("How can file uploads and form fields appear in a request?", "Use UploadFile for uploaded files and Form for x-www-form-urlencoded or multipart fields.", "files.md", "File Uploads", "UploadFile"),
    ("How can OpenAPI metadata and paths be customized?", "Use title and description for metadata and openapi_url to control the schema endpoint.", "metadata.md", "Metadata", "title"),
    ("How should startup resources and database sessions be managed?", "Use lifespan for startup and shutdown work and database sessions per request, closing them afterward.", "lifespan.md", "Lifespan", "startup and shutdown"),
]

unanswerable = [
    ("What is the FastAPI sponsorship contract amount?", "sponsorship contract"),
    ("Which database vendor ships with FastAPI by default?", "bundled database vendor"),
    ("What GPU hardware does FastAPI require?", "GPU requirements"),
    ("What is the FastAPI license expiration date?", "license expiration"),
    ("How much RAM is mandatory for a FastAPI deployment?", "required RAM"),
]

rows = []
for index, item in enumerate(factual, 1):
    question, answer, path, section, evidence = item
    rows.append(entry(f"Q{index:02}", "single_hop_factual", question, answer, path, section, evidence))
for offset, item in enumerate(exact, 21):
    question, answer, path, section, evidence = item
    rows.append(entry(f"Q{offset:02}", "exact_identifier", question, answer, path, section, evidence))
for offset, item in enumerate(synthesis, 36):
    question, answer, path, section, evidence = item
    rows.append(entry(f"Q{offset:02}", "multi_section_synthesis", question, answer, path, section, evidence))
for offset, item in enumerate(unanswerable, 46):
    question, unused_topic = item
    rows.append(entry(f"Q{offset:02}", "out_of_scope", question, "INSUFFICIENT_CONTEXT", "not-in-corpus.md", "None", unused_topic, False))

output = Path(__file__).resolve().parents[1] / "eval" / "ground_truth.jsonl"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
print(f"Wrote {len(rows)} ground-truth entries")
