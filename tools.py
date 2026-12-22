import pandas as pd
from langchain_core.tools import tool

df = pd.read_csv("realistic_game_retriever.csv")


@tool
def rating_promedio(juego: str) -> str:
    """Calcula el rating promedio real de un juego usando TODAS las reviews del dataset.
    Usala siempre que te pregunten por el promedio, el puntaje o la nota de un juego.
    El parametro 'juego' es el nombre, por ejemplo: Rocket League, Fortnite, FIFA, LoL."""

    texto = df["Title"] + " " + df["Review"]
    matches = df[texto.str.contains(juego, case=False, na=False)]

    if matches.empty:
        return f"No hay reviews de '{juego}' en el dataset."

    return f"{juego}: promedio {matches['Rating'].mean():.2f} de 5, sobre {len(matches)} reviews."
