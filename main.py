from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import uvicorn

from model import GradeModel

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")


model = GradeModel()

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/grades", response_class=HTMLResponse)
def grades_form(request: Request):
    return templates.TemplateResponse("grades.html", {"request": request, "grade": None})

@app.post("/grades", response_class=HTMLResponse)
def submit_grade(request: Request, answer: str = Form(...)):
    predicted_grade = model.predict(answer)

    return templates.TemplateResponse(
        "grades.html",
        {"request": request, "grade": predicted_grade, "answer": answer},
    )

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
