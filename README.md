# 🤖 Chatbot Local com Qwen3

Trabalho da disciplina **ELE0606**, ministrada pelo professor **Alan de Medeiros Martins**.

Chatbot de conversa que roda **100% localmente, na CPU e sem internet**, usando um modelo de
linguagem da [Hugging Face](https://huggingface.co) (**Qwen3-0.6B**). A "memória" da conversa é feita
**sem RAG**: a cada pergunta, o modelo recebe **todo o histórico** da conversa, como orientado pelo professor.

---

## ✨ Funcionalidades

- **Memória por histórico completo:** o prompt de cada turno contém o prompt de sistema, todas as mensagens anteriores e a pergunta atual.
- **Controle automático de contexto:** se a conversa passar do limite (8192 tokens, reservando espaço para a resposta), as mensagens mais antigas são descartadas e o app avisa na tela.
- **Streaming:** a resposta aparece token a token.
- **Painel de configurações:** prompt de sistema, temperatura, top-p, máximo de tokens e penalidade de repetição.
- **Estatísticas por resposta:** tokens de contexto, tokens gerados e tempo.
- **Salvar e carregar conversas** em JSON (pasta `conversas/`).
- **100% offline** depois do download inicial do modelo.

## 🧠 Como a memória funciona

O modelo de linguagem não guarda estado entre chamadas. Por isso, a cada pergunta, a aplicação remonta toda a conversa e a envia novamente:

```
[sistema] + [user 1] + [bot 1] + [user 2] + [bot 2] + ... + [pergunta atual]
```

O texto é formatado pelo *chat template* do tokenizer e o cache interno (KV-cache) do modelo evita recalcular tudo do zero. Não há embeddings, banco vetorial nem busca externa.

## 🗂️ Estrutura do projeto

```
chatbotlocal/
├── app.py              # aplicação: modelo, memória e interface Gradio
├── baixar_modelo.py    # baixa o Qwen3-0.6B da Hugging Face (executar uma vez)
├── requirements.txt    # dependências
├── modelos/            # modelo baixado (ignorado pelo git)
├── conversas/          # conversas salvas em JSON (criada ao salvar)
└── relatorio/          # relatório em LaTeX
```

## 🛠️ Tecnologias

| Componente | Papel |
|---|---|
| Python 3 | linguagem do projeto |
| PyTorch (build CPU) | execução do modelo |
| `transformers` | carregamento do modelo/tokenizer e geração de texto |
| `huggingface_hub` | download do modelo |
| `safetensors` | formato dos pesos |
| Gradio | interface web de chat |

**Modelo:** [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B), ≈ 0,6 bilhão de parâmetros, 28 camadas, executado em `float32` na CPU.

## 📋 Requisitos

- Python 3.10 ou superior
- ≈ 4 GB de RAM livres (o modelo em `float32` ocupa cerca de 3 GB)
- ≈ 2 GB de disco para o modelo
- Internet **somente** para instalar as dependências e baixar o modelo na primeira vez

## 🚀 Como rodar

### 1. Clonar o repositório e criar o ambiente virtual

```powershell
git clone <url-do-repositorio>
cd chatbotlocal

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> Linux/macOS: `source .venv/bin/activate`

### 2. Instalar as dependências

```powershell
pip install -r requirements.txt
```

### 3. Baixar o modelo (uma única vez)

```powershell
python baixar_modelo.py
```

O modelo será salvo em `./modelos/qwen3-0.6b`.

### 4. Executar o chatbot

```powershell
python app.py
```

Abra no navegador: **http://127.0.0.1:7860**

A partir daqui nenhuma conexão com a internet é necessária (`HF_HUB_OFFLINE=1`).

## 💬 Testando a memória

1. Envie: `Olá! Meu nome é Rafael.`
2. Em seguida envie: `Qual é o meu nome?`
3. O bot deve responder usando o histórico enviado a ele. A cada resposta o rodapé mostra quantos tokens de contexto foram usados, e esse número cresce a cada turno.

## ⚙️ Configurações no código

No início do [`app.py`](app.py):

| Variável | Descrição | Padrão |
|---|---|---|
| `CAMINHO` | pasta do modelo | `./modelos/qwen3-0.6b` |
| `CONTEXTO_MAXIMO` | janela de contexto usada (tokens) | `8192` |
| `RESERVA_RESPOSTA` | tokens reservados para a resposta | `512` |
| `SYSTEM_PADRAO` | prompt de sistema padrão | assistente em português |

## ⚠️ Limitações

- Modelo pequeno (0,6B): pode errar fatos e "alucinar".
- Em CPU, as respostas ficam mais lentas conforme o histórico cresce.
- O modo de raciocínio do Qwen3 está desativado (`enable_thinking=False`) para ganhar velocidade.
- Ao exceder o contexto, as mensagens mais antigas são descartadas.

## 🔭 Melhorias futuras

- Resumo automático das mensagens antigas em vez de descartá-las.
- Uso de GPU e/ou modelos maiores.
- Modo de raciocínio opcional do Qwen3.

## 📚 Créditos

- Disciplina **ELE0606** — Prof. **Alan de Medeiros Martins**
- Modelo: [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) (Alibaba Cloud), via Hugging Face
- Interface: [Gradio](https://www.gradio.app)
