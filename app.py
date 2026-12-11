import os
import json
import time
from datetime import datetime
from threading import Thread

# Impede consultas online ao Hugging Face
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

# ---------------------------------------------------------------- CONFIGURAÇÕES
CAMINHO = "./modelos/qwen3-0.6b"
PASTA_CONVERSAS = "./conversas"
CONTEXTO_MAXIMO = 8192          # Qwen3 suporta 32k, mas na CPU 8k já é bastante
RESERVA_RESPOSTA = 512          # espaço reservado p/ a resposta dentro do contexto
MARCA_RODAPE = "\n\n*🧠 contexto:"
SYSTEM_PADRAO = (
    "Você é um assistente virtual útil. Responda em português brasileiro, "
    "com clareza e objetividade. Use o histórico da conversa para manter "
    "o contexto e lembrar do que o usuário já disse."
)

torch.set_num_threads(min(4, os.cpu_count() or 1))

print("Carregando chatbot local na CPU...")
tokenizer = AutoTokenizer.from_pretrained(CAMINHO, local_files_only=True)
modelo = AutoModelForCausalLM.from_pretrained(
    CAMINHO, dtype=torch.float32, local_files_only=True
)
modelo.to("cpu")
modelo.eval()
print("Modelo carregado com sucesso!")


# ---------------------------------------------------------------- MEMÓRIA
def texto_da_mensagem(conteudo):
    """O Gradio pode entregar o conteúdo como str ou como lista de partes."""
    if isinstance(conteudo, list):
        conteudo = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in conteudo
        )
    # remove o rodapé de estatísticas para não poluir o contexto do modelo
    return str(conteudo).split(MARCA_RODAPE)[0].strip()


def montar_mensagens(system, historico, mensagem):
    """System prompt + TODO o histórico + pergunta atual."""
    msgs = [{"role": "system", "content": system}]
    for m in historico:
        msgs.append({"role": m["role"], "content": texto_da_mensagem(m["content"])})
    msgs.append({"role": "user", "content": mensagem})
    return msgs


def gerar_prompt(msgs):
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def contar_tokens(prompt):
    return len(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def ajustar_ao_contexto(system, historico, mensagem):
    """
    Envia o histórico COMPLETO. Só se estourar a janela de contexto do modelo
    é que as interações mais antigas (pares pergunta/resposta) são descartadas.
    Retorna (prompt, qtd_tokens, mensagens_descartadas).
    """
    historico = list(historico)
    descartadas = 0
    limite = CONTEXTO_MAXIMO - RESERVA_RESPOSTA
    while True:
        prompt = gerar_prompt(montar_mensagens(system, historico, mensagem))
        n = contar_tokens(prompt)
        if n <= limite or not historico:
            return prompt, n, descartadas
        historico = historico[2:] if len(historico) >= 2 else []
        descartadas += 2


# ---------------------------------------------------------------- GERAÇÃO
def responder(mensagem, historico, system, temperatura, max_tokens, top_p, penalidade):
    system = (system or "").strip() or SYSTEM_PADRAO
    prompt, n_tokens, descartadas = ajustar_ao_contexto(system, historico, mensagem)

    entradas = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    params = dict(
        **entradas,
        streamer=streamer,
        max_new_tokens=int(max_tokens),
        repetition_penalty=float(penalidade),
        pad_token_id=tokenizer.eos_token_id,
    )
    if temperatura > 0:
        params.update(do_sample=True, temperature=float(temperatura),
                      top_p=float(top_p), top_k=20)
    else:
        params.update(do_sample=False)

    def _gerar():
        with torch.inference_mode():
            modelo.generate(**params)

    inicio = time.time()
    Thread(target=_gerar, daemon=True).start()

    resposta = ""
    for pedaco in streamer:
        resposta += pedaco
        yield resposta

    # Rodapé informativo
    segundos = time.time() - inicio
    n_resp = len(tokenizer(resposta, add_special_tokens=False)["input_ids"])
    info = f"{MARCA_RODAPE} {n_tokens} tokens · {n_resp} gerados · {segundos:.1f}s"
    if descartadas:
        info += f" · ⚠️ {descartadas} msgs antigas descartadas (limite de contexto)"
    yield resposta.strip() + info + "*"


# ---------------------------------------------------------------- SALVAR / CARREGAR
def salvar_conversa(historico):
    if not historico:
        return "Nada para salvar."
    os.makedirs(PASTA_CONVERSAS, exist_ok=True)
    caminho = os.path.join(
        PASTA_CONVERSAS, f"conversa_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    dados = [{"role": m["role"], "content": texto_da_mensagem(m["content"])}
             for m in historico]
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)
    return f"Salva em {caminho}"


def carregar_conversa(arquivo):
    if arquivo is None:
        return gr.skip()
    with open(arquivo, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- INTERFACE
with gr.Blocks(title="Chatbot Local com Qwen3") as interface:
    gr.Markdown(
        "# 🤖 Chatbot Local com Qwen3\n"
        "IA executada 100% na CPU, sem internet. "
        "A cada pergunta o modelo recebe **todo o histórico** da conversa."
    )

    with gr.Accordion("⚙️ Configurações", open=False):
        system = gr.Textbox(label="Prompt de sistema (personalidade)",
                            value=SYSTEM_PADRAO, lines=3)
        temperatura = gr.Slider(0, 1.5, value=0.7, step=0.05,
                                label="Temperatura (0 = determinístico)")
        top_p = gr.Slider(0.1, 1.0, value=0.8, step=0.05, label="Top-p")
        max_tokens = gr.Slider(32, 1024, value=320, step=32,
                               label="Máx. tokens por resposta")
        penalidade = gr.Slider(1.0, 1.5, value=1.1, step=0.05,
                               label="Penalidade de repetição")

    chatbot = gr.Chatbot(height=480, label="Conversa")
    chat = gr.ChatInterface(
        fn=responder,
        chatbot=chatbot,
        additional_inputs=[system, temperatura, max_tokens, top_p, penalidade],
        examples=[
            ["Olá! Meu nome é Rafael. Quem é você?"],
            ["Qual é o meu nome?"],
            ["Explique o que é o protocolo MQTT."],
            ["Me explique o funcionamento de um ESP32."],
        ],
    )

    with gr.Row():
        btn_salvar = gr.Button("💾 Salvar conversa")
        arquivo = gr.File(label="Carregar conversa (.json)", file_types=[".json"],
                          height=80)
    status = gr.Markdown()
    btn_salvar.click(salvar_conversa, chatbot, status)
    arquivo.upload(carregar_conversa, arquivo, chatbot)

if __name__ == "__main__":
    interface.queue().launch(server_name="127.0.0.1", server_port=7860, share=False)
