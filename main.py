
from pathlib import Path

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import uvicorn

from model import GradeModel

# Project paths
BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI()

# Static files
app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

# Disable Jinja's cache temporarily for diagnosis
templates = Jinja2Templates(
    directory=str(TEMPLATE_DIR)
)

# Load model
model = GradeModel()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.get("/grades", response_class=HTMLResponse)
def grades_form(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="grades.html",
        context={"grade": None, "answer": ""}
    )


@app.post("/grades", response_class=HTMLResponse)
def submit_grade(request: Request, answer: str = Form(...)):
    predicted_grade = model.predict(answer)

    return templates.TemplateResponse(
        request=request,
        name="grades.html",
        context={
            "grade": round(predicted_grade, 2),
            "answer": answer
        }
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
