from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google.adk.runners import InMemoryRunner

from agente import root_agent

app = FastAPI()
ejecutor = InMemoryRunner(agent=root_agent)


class Pregunta(BaseModel):
    texto: str


@app.get("/")
def mostrar_pagina():
    return FileResponse("Static/index.html", headers={"Cache-Control": "no-store"})


@app.post("/chat")
async def chat(pregunta: Pregunta):
    try:
        eventos = await ejecutor.run_debug(pregunta.texto, quiet=True)

        texto_respuesta = ""
        datos_grafico = None
        for evento in eventos:
            for resultado in evento.get_function_responses():
                if resultado.name == "generar_grafico_soporte":
                    datos_grafico = resultado.response
            if evento.is_final_response() and evento.content and evento.content.parts:
                texto_respuesta = evento.content.parts[0].text

        return {"respuesta": texto_respuesta, "grafico": datos_grafico}
    except Exception as e:
        print("ERROR EN /chat:", repr(e))
        return {"respuesta": f"Error interno del servidor: {e}", "grafico": None}