import pandas as pd
from langchain_core.tools import tool

df = pd.read_csv("realistic_game_retriever.csv")
df.columns = df.columns.str.strip()


@tool
def rating_promedio(juego: str) -> str:
    """Calculate the average rating of a game from the demo review dataset.

    Use when asked for the average score, rating, or review score of a game.
    The 'juego' argument is a game title, e.g. 'Frostbound Odyssey'.
    """
    title = juego.strip().casefold()
    matches = df[df["Title"].astype(str).str.strip().str.casefold() == title]

    if matches.empty:
        return f"No hay reviews de '{juego}' en el dataset."

    promedio = pd.to_numeric(matches["Rating"], errors="coerce").mean()
    if pd.isna(promedio):
        return f"No hay ratings válidos para '{juego}'."

    return (
        f"{juego.strip()}: promedio {promedio:.2f} de 5, "
        f"basado en {len(matches)} reviews."
    )
