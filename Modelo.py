from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ml_context = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artefacto = joblib.load(Path(__file__).with_name("modelo_demanda.pkl"))
    ml_context["modelo"] = artefacto["modelo"]
    ml_context["features"] = artefacto["features"]
    ml_context["productos"] = artefacto["productos"]
    yield
    ml_context.clear()


app = FastAPI(
    title="Microservicio de Predicción de Demanda",
    version="1.0.0",
    lifespan=lifespan,
)


class PrediccionRequest(BaseModel):
    producto: str = Field(..., examples=["Triple Dipper"])
    fecha: date = Field(..., examples=["2026-12-05"])
    es_festivo: bool = Field(default=False)
    evento_local: bool = Field(default=False)
    reservas_previas: int = Field(..., ge=0, examples=[35])


class PrediccionDiaRequest(BaseModel):
    fecha: date = Field(..., examples=["2026-12-05"])
    es_festivo: bool = Field(default=False)
    evento_local: bool = Field(default=False)
    reservas_previas: int = Field(..., ge=0, examples=[35])


class PrediccionResponse(BaseModel):
    producto: str
    fecha: date
    dia_semana: int
    cantidad_estimada: int


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "productos_disponibles": ml_context["productos"],
    }


@app.post("/predecir", response_model=PrediccionResponse)
def predecir_demanda(payload: PrediccionRequest):
    productos_validos = ml_context["productos"]
    if payload.producto not in productos_validos:
        raise HTTPException(
            status_code=400,
            detail=f"Producto no reconocido. Válidos: {productos_validos}",
        )

    features = ml_context["features"]
    dia_semana = payload.fecha.weekday()  # 0 = Lunes, 6 = Domingo

    fila = {col: 0 for col in features}
    fila["dia_semana"] = dia_semana
    fila["es_festivo"] = int(payload.es_festivo)
    fila["evento_local"] = int(payload.evento_local)
    fila["reservas_previas"] = payload.reservas_previas
    fila[f"producto_{payload.producto}"] = 1

    df_input = pd.DataFrame([fila])[features]
    prediccion = ml_context["modelo"].predict(df_input)[0]

    return PrediccionResponse(
        producto=payload.producto,
        fecha=payload.fecha,
        dia_semana=dia_semana,
        cantidad_estimada=max(0, int(round(prediccion))),
    )


@app.post("/predecir-dia", response_model=list[PrediccionResponse])
def predecir_demanda_dia(payload: PrediccionDiaRequest):
    features = ml_context["features"]
    productos_validos = ml_context["productos"]
    dia_semana = payload.fecha.weekday()

    filas = []
    for prod in productos_validos:
        fila = {col: 0 for col in features}
        fila["dia_semana"] = dia_semana
        fila["es_festivo"] = int(payload.es_festivo)
        fila["evento_local"] = int(payload.evento_local)
        fila["reservas_previas"] = payload.reservas_previas
        fila[f"producto_{prod}"] = 1
        filas.append(fila)

    df_batch = pd.DataFrame(filas)[features]
    predicciones = ml_context["modelo"].predict(df_batch)

    return [
        PrediccionResponse(
            producto=prod,
            fecha=payload.fecha,
            dia_semana=dia_semana,
            cantidad_estimada=max(0, int(round(pred))),
        )
        for prod, pred in zip(productos_validos, predicciones)
    ]