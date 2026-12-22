from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from tools import rating_promedio

model = ChatOllama(model="qwen2.5:7b")

tools = {"rating_promedio": rating_promedio}

model_con_tools = model.bind_tools(list(tools.values()))

SISTEMA = SystemMessage(
    "You are an assistant that answers questions about video game reviews."
    "Use the rating_promedio tool ONLY if askes about the average, the score,"
    "or the rating oaf a specific game. For greetings, general conversation, or any other"
    "topic, respond directly without using any tool."
)

while True:
    print("\n" + "-" * 60)
    pregunta = input("Ask your question Amiel 💪 (o 'q' para salir): ")
    if pregunta == "q":
        break

    mensajes = [SISTEMA, HumanMessage(pregunta)]

    while True:
        respuesta = model_con_tools.invoke(mensajes)
        mensajes.append(respuesta)

        if not respuesta.tool_calls:
            print("\n" + respuesta.content)
            break

        for tc in respuesta.tool_calls:
            print(f"\n [el modelo pide] {tc['name']}({tc['args']})")

            try:
                resultado = tools[tc["name"]].invoke(tc["args"])
            except Exception as e:
                resultado = f"Error al ejecutar la tool: {e}"

            print(f"    [resultado]     {resultado}")

            mensajes.append(ToolMessage(resultado, tool_call_id=tc["id"]))
