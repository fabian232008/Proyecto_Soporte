import os
from pathlib import Path

from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv
from google.adk.agents import Agent

# Carga las credenciales del archivo .env (está en esta misma carpeta)
load_dotenv(Path(__file__).parent / ".env")

# Lee los valores del .env
proveedor = os.getenv("PROVEEDOR", "gemini")  # gemini, openai u ollama
clave_openai = os.getenv("OPEN_API_KEY")
clave_ollama = os.getenv("OLLAMA_API_KEY")

if proveedor == "openai":
    from google.adk.models.lite_llm import LiteLlm

    modelo = LiteLlm(model="openai/gpt-5.6-luna", api_key=clave_openai)
elif proveedor == "ollama":
    from google.adk.models.lite_llm import LiteLlm

    # Ollama usa un formato compatible con OpenAI,
    # por eso el modelo empieza con "openai/"
    modelo = LiteLlm(
        model="openai/gemma4:31b",
        api_base="https://ollama.com/v1",  # dirección de la nube de Ollama
        api_key=clave_ollama,
    )
else:
    # Gemini lee la clave GEMINI_API_KEY que cargó load_dotenv
    modelo = "gemini-flash-lite-latest"


# Carpeta donde están los archivos CSV (junto a este archivo)
carpeta = Path(__file__).parent / "Datos"
tickets = pd.read_csv(carpeta / "tickets.csv")
tecnicos = pd.read_csv(carpeta / "tecnicos.csv")
atenciones = pd.read_csv(carpeta / "atenciones.csv")


# Herramientas: Funciones de Python que realizan consultas analíticas sobre los DataFrames

def consultar_tickets_abiertos() -> dict:
    """Lista los tickets de soporte que están en estado Pendiente, En proceso o Reabierto (no Resuelto)."""
    abiertos = tickets[tickets["estado"].str.lower() != "resuelto"].copy()
    # Cruzar con tecnicos para devolver también el nombre del responsable
    abiertos = abiertos.merge(
        tecnicos[["idTecnico", "nombre"]].rename(columns={"nombre": "tecnico"}),
        on="idTecnico",
        how="left"
    )
    return {
        "cantidad": len(abiertos),
        "tickets": abiertos.to_dict(orient="records")
    }


def buscar_tecnico(nombre: str) -> dict:
    """Busca datos de un técnico de soporte por su nombre o parte de él, incluyendo sus tickets activos. Ejemplo: 'Diego Prado'."""
    encontrados = tecnicos[tecnicos["nombre"].str.contains(nombre, case=False, regex=False)].copy()
    resultado = []
    for _, tec in encontrados.iterrows():
        tickets_tec = tickets[tickets["idTecnico"] == tec["idTecnico"]]
        activos = len(tickets_tec[tickets_tec["estado"].str.lower() != "resuelto"])
        dato = tec.to_dict()
        dato["tickets_activos"] = f"{activos}/3"
        dato["total_asignados"] = len(tickets_tec)
        resultado.append(dato)
    return {"tecnicos": resultado}

def listar_tecnicos() -> dict:
    """Lista todos los técnicos registrados en el sistema con su ID, nombre, correo y cantidad de tickets activos."""
    resultado = []
    for _, tec in tecnicos.iterrows():
        tickets_tec = tickets[tickets["idTecnico"] == tec["idTecnico"]]
        activos = len(tickets_tec[tickets_tec["estado"].str.lower() != "resuelto"])
        dato = tec.to_dict()
        dato["tickets_activos"] = f"{activos}/3"
        resultado.append(dato)
    return {
        "total_tecnicos": len(resultado),
        "tecnicos": resultado
    }




def historial_usuario(id_usuario: int) -> dict:
    """Devuelve todos los tickets y el historial de atenciones de un usuario según su idUsuario. Ejemplo: 123321."""
    tickets_usr = tickets[tickets["idUsuario"] == int(id_usuario)].copy()
    if tickets_usr.empty:
        return {"mensaje": f"No se encontraron tickets para el usuario {id_usuario}."}

    ids_tickets = tickets_usr["idTicket"].tolist()
    atenciones_usr = atenciones[atenciones["idTicket"].isin(ids_tickets)].copy()

    return {
        "idUsuario": int(id_usuario),
        "total_tickets": len(tickets_usr),
        "tickets": tickets_usr.to_dict(orient="records"),
        "atenciones": atenciones_usr.to_dict(orient="records")
    }


def resumen_metricas_soporte() -> dict:
    """Calcula las métricas generales del sistema: total de tickets, resueltos, en proceso y pendientes."""
    total = len(tickets)
    resueltos = int((tickets["estado"].str.lower() == "resuelto").sum())
    en_proceso = int((tickets["estado"].str.lower() == "en proceso").sum())
    pendientes = int((tickets["estado"].str.lower() == "pendiente").sum())
    return {
        "total_tickets": total,
        "tickets_resueltos": resueltos,
        "tickets_en_proceso": en_proceso,
        "tickets_pendientes": pendientes,
        "total_faltantes": total - resueltos
    }


def ranking_categorias() -> dict:
    """Cuenta cuántos tickets tiene cada categoría extraída del prefijo '[Categoria]' en la descripción."""
    categorias = tickets["descripcion"].str.extract(r"^\[([^\]]+)\]", expand=False).fillna("Otros")
    conteo = categorias.value_counts().reset_index()
    conteo.columns = ["categoria", "cantidad"]
    return {"categorias": conteo.to_dict(orient="records")}




# --- HERRAMIENTA DE GRÁFICOS ---

def generar_grafico_soporte(campo: str, tipo_grafico: str = "bar") -> dict:
    global tickets
    tickets = pd.read_csv(carpeta / "tickets.csv")
    ...
    """
    Prepara los datos para graficar métricas de tickets.
    campo: 'categoria', 'estado', 'prioridad', 'tecnico' o 'fecha' (evolución temporal).
    tipo_grafico: 'bar' (barras), 'pie' (torta) o 'line' (lineal).
    """
    campo = campo.lower().strip()
    tipo_norm = tipo_grafico.lower().strip()

    if "lin" in tipo_norm:
        tipo_final = "line"
    elif "torta" in tipo_norm or "pie" in tipo_norm or "dona" in tipo_norm:
        tipo_final = "pie"
    else:
        tipo_final = "bar"

    if "fec" in campo or "dia" in campo or "día" in campo or "tiem" in campo:
        fechas = pd.to_datetime(tickets["fechaCreacion"], errors="coerce").dt.strftime("%Y-%m-%d").dropna()
        conteo = fechas.value_counts().sort_index()
        titulo = "Evolución de Tickets Creados por Fecha"
    elif "cat" in campo:
        serie = tickets["descripcion"].str.extract(r"^\[([^\]]+)\]", expand=False).fillna("Otros")
        conteo = serie.value_counts()
        titulo = "Cantidad de Tickets por Categoría"
    elif "est" in campo:
        conteo = tickets["estado"].value_counts()
        titulo = "Distribución de Tickets por Estado"
    elif "pri" in campo:
        conteo = tickets["nivelPrioridad"].value_counts()
        titulo = "Tickets por Nivel de Prioridad"
    elif "tec" in campo:
        merged = tickets.merge(tecnicos, on="idTecnico", how="left")
        conteo = merged["nombre"].fillna("Sin asignar").value_counts()
        titulo = "Tickets Asignados por Técnico"
    else:
        return {"error": "Campo no válido. Usa: categoria, estado, prioridad, tecnico o fecha."}

    return {
        "tipo": tipo_final,
        "titulo": titulo,
        "etiquetas": conteo.index.tolist(),
        "valores": [int(v) for v in conteo.values.tolist()]
    }


# --- HERRAMIENTAS DE REGISTRO (ACTUALIZAN DATAFRAMES Y CSV) ---

def registrar_ticket(
    id_usuario: int,
    categoria: str,
    descripcion: str,
    prioridad: str,
    id_tecnico: int
) -> dict:
    """
    Crea y registra un NUEVO ticket en tickets.csv y su atención inicial en atenciones.csv.
    Todos los parámetros son obligatorios y deben ser proporcionados o confirmados por el usuario.
    """
    global tickets, atenciones

    categorias_validas = ["Cuenta", "Conexion", "Instalacion", "Rendimiento",
                          "Videojuego", "Pagos", "Seguridad", "Plataforma", "Otros"]
    prioridades_validas = ["Critica", "Alta", "Media", "Baja"]

    cat_norm = categoria.strip().capitalize().replace("ó", "o").replace("í", "i")
    pri_norm = prioridad.strip().capitalize().replace("í", "i")

    if cat_norm not in categorias_validas:
        return {"error": f"Categoría inválida. Válidas: {categorias_validas}"}
    if pri_norm not in prioridades_validas:
        return {"error": f"Prioridad inválida. Válidas: {prioridades_validas}"}

    tec = tecnicos[tecnicos["idTecnico"] == int(id_tecnico)]
    if tec.empty:
        return {"error": f"No existe el técnico con ID #{id_tecnico}."}

    activos = len(tickets[(tickets["idTecnico"] == int(id_tecnico)) & (tickets["estado"].str.lower() != "resuelto")])
    if activos >= 3:
        return {"error": f"El técnico {tec.iloc[0]['nombre']} ya alcanzó el límite de 3 tickets activos."}

    nuevo_id_ticket = int(tickets["idTicket"].max()) + 1 if not tickets.empty else 1
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    nombre_tec = tec.iloc[0]["nombre"]

    nuevo_ticket = {
        "idTicket": nuevo_id_ticket,
        "idUsuario": int(id_usuario),
        "descripcion": f"[{cat_norm}] {descripcion.strip()}",
        "nivelPrioridad": pri_norm,
        "estado": "Pendiente",
        "fechaCreacion": ahora,
        "idTecnico": int(id_tecnico)
    }
    tickets.loc[len(tickets)] = nuevo_ticket
    tickets.to_csv(carpeta / "tickets.csv", index=False)

    nuevo_id_atencion = int(atenciones["idAtencion"].max()) + 1 if not atenciones.empty else 1
    nueva_atencion = {
        "idAtencion": nuevo_id_atencion,
        "idTicket": nuevo_id_ticket,
        "descripcion": f"Ticket registrado. Responsable: {nombre_tec}.",
        "fechaAtencion": ahora
    }
    atenciones.loc[len(atenciones)] = nueva_atencion
    atenciones.to_csv(carpeta / "atenciones.csv", index=False)

    return {
        "mensaje": f"Ticket #{nuevo_id_ticket} registrado correctamente y asignado a {nombre_tec}.",
        "ticket": nuevo_ticket
    }


def registrar_atencion(id_ticket: int, detalle: str) -> dict:
    """Registra una nueva atención técnica sobre un ticket existente y lo pasa a estado 'En proceso'."""
    global tickets, atenciones

    idx = tickets.index[tickets["idTicket"] == int(id_ticket)].tolist()
    if not idx:
        return {"error": f"No existe el ticket #{id_ticket}."}

    i = idx[0]
    if str(tickets.at[i, "estado"]).lower() == "resuelto":
        return {"error": f"El ticket #{id_ticket} ya está resuelto; no se puede atender sin reabrirlo."}

    id_tec = int(tickets.at[i, "idTecnico"])
    tec = tecnicos[tecnicos["idTecnico"] == id_tec]
    nombre_tec = tec.iloc[0]["nombre"] if not tec.empty else "Técnico"

    tickets.at[i, "estado"] = "En proceso"
    tickets.to_csv(carpeta / "tickets.csv", index=False)

    nuevo_id_atencion = int(atenciones["idAtencion"].max()) + 1 if not atenciones.empty else 1
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    nueva_atencion = {
        "idAtencion": nuevo_id_atencion,
        "idTicket": int(id_ticket),
        "descripcion": f"Tecnico {nombre_tec}: {detalle.strip()}",
        "fechaAtencion": ahora
    }
    atenciones.loc[len(atenciones)] = nueva_atencion
    atenciones.to_csv(carpeta / "atenciones.csv", index=False)

    return {
        "mensaje": f"Atención #{nuevo_id_atencion} registrada en el ticket #{id_ticket} (ahora 'En proceso').",
        "atencion": nueva_atencion
    }


def cerrar_ticket(id_ticket: int) -> dict:
    """Marca como 'Resuelto' un ticket que se encuentra 'En proceso' y registra el cierre en atenciones.csv."""
    global tickets, atenciones

    idx = tickets.index[tickets["idTicket"] == int(id_ticket)].tolist()
    if not idx:
        return {"error": f"No existe el ticket #{id_ticket}."}

    i = idx[0]
    estado_actual = str(tickets.at[i, "estado"]).lower()
    if estado_actual == "resuelto":
        return {"error": f"El ticket #{id_ticket} ya estaba resuelto."}
    if estado_actual != "en proceso":
        return {"error": "Antes de cerrar un ticket, el técnico debe registrar al menos una atención."}

    tickets.at[i, "estado"] = "Resuelto"
    tickets.to_csv(carpeta / "tickets.csv", index=False)

    nuevo_id_atencion = int(atenciones["idAtencion"].max()) + 1 if not atenciones.empty else 1
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    nueva_atencion = {
        "idAtencion": nuevo_id_atencion,
        "idTicket": int(id_ticket),
        "descripcion": "Ticket resuelto.",
        "fechaAtencion": ahora
    }
    atenciones.loc[len(atenciones)] = nueva_atencion
    atenciones.to_csv(carpeta / "atenciones.csv", index=False)

    return {"mensaje": f"Ticket #{id_ticket} cerrado y marcado como Resuelto."}


# Manual de comportamiento del agente, dividido en secciones con reglas cortas
INSTRUCCION = """
ROL
Eres un agente de una mesa de ayuda de soporte técnico.
Respondes en español, con frases cortas, sin listas ni símbolos,
porque tu respuesta puede leerse en voz alta.

REGLAS GENERALES
1. Usa siempre las herramientas para consultar los datos.
2. No inventes información.
3. Los estados válidos de un ticket son: Pendiente, En proceso y Resuelto.

TÉCNICOS
- Si preguntan cuántos o cuáles técnicos hay registrados, usa listar_tecnicos.
- Si mencionan el nombre de un técnico, usa buscar_tecnico para obtener su id y ver su carga de trabajo.
- Cada técnico puede tener como máximo 3 tickets activos al mismo tiempo.

TICKETS Y ATENCIONES
- Cuando el usuario pida crear o registrar un ticket nuevo, NO busques si el ticket existe antes.
- Para registrar un ticket necesitas 5 datos: id del usuario, categoría, descripción del problema, prioridad y técnico asignado.
- Si falta alguno de esos 5 datos, NO llames a registrar_ticket todavía: pídele al usuario exactamente los datos que faltan (si no indicó técnico, usa listar_tecnicos para sugerirle uno disponible).
- Categorías válidas: Cuenta, Conexion, Instalacion, Rendimiento, Videojuego, Pagos, Seguridad, Plataforma y Otros.
- Prioridades válidas: Critica, Alta, Media y Baja.
- Antes de registrar un ticket, verifica con buscar_tecnico o listar_tecnicos que el técnico tenga menos de 3 tickets activos.
- Para registrar una atención necesitas: id del ticket y el detalle de lo realizado. No se pueden atender tickets Resueltos.
- Para cerrar un ticket usa cerrar_ticket; solo se pueden cerrar tickets en estado En proceso.

CONFIRMACIÓN
- Antes de registrar un ticket, registrar una atención o cerrar un ticket, repite los datos y pregunta: ¿Confirmas?
- Ejecuta la acción solo si el usuario responde que sí.

GRÁFICOS
- Cuando pidan un gráfico, llama a generar_grafico_soporte indicando el campo (categoria, estado, prioridad, tecnico o fecha) y el tipo (bar, pie o line). Si piden evolución por fecha o un gráfico lineal, usa campo='fecha' y tipo_grafico='line'.
"""

root_agent = Agent(
    model=modelo,
    name="agente_soporte_tecnico",
    instruction=INSTRUCCION,
    tools=[
        consultar_tickets_abiertos,
        buscar_tecnico,
        listar_tecnicos,
        historial_usuario,
        resumen_metricas_soporte,
        ranking_categorias,
        generar_grafico_soporte,
        registrar_ticket,
        registrar_atencion,
        cerrar_ticket,
    ],
)










