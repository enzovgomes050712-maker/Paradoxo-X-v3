PARADOXO X
Um Modelo de Linguagem e Assistente de Código 100% NumPy
Do zero ao Transformer: Tokenização BPE, Backpropagation manual, Otimização Vetorizada, RAG integrado e Visão Computacional. Sem PyTorch. Sem TensorFlow. Apenas matemática e C.

Python 3.9+ | NumPy | License: MIT

StatusLicençaPerformance

 Sumário
 Destaques Técnicos
 Extremamente Vetorizado e Eficiente
 Visão da Arquitetura
 Módulos do Projeto
 Início Rápido
 Guia de Uso da API
 Destaques Técnicos
Zero Dependências de DL: Construído inteiramente em Python + NumPy. Ideal para entender o funcionamento interno dos LLMs.
Tokenizer BPE Real: Algoritmo idêntico ao do GPT-2/GPT-4. Aprende subpalavras otimizadas pelos dados e nunca gera tokens <UNK>.
Otimizador "Adam Rápido": Reescrevemos o Adam do zero para operar inteiramente no nível de matrizes NumPy, eliminando hash lookups e alcançando 20x–50x de speedup.
KV Cache Nativo: Geração autoregressiva otimizada que reduz a complexidade de O(N2) para O(N) por token gerado.
Engine de RAG Integrada: Sistema de recuperação de contexto baseado em TF-IDF vetorial sem bibliotecas externas, salvável em JSON.
Detecção de Intenções: Classificador baseado em Regex ponderada capaz de diferenciar comandos de análise, correção, refatoração e criação de código com grau de confiança.
Visão Computacional (Pillow): Módulo completo que analisa imagens, extrai cores dominantes, metadados EXIF e texto via OCR, sem depender de modelos de ML pesados.
Checkpoints "Tanque de Guerra": Sistema de salvamento que cria backups .bak antes de sobrescrever, garantindo que quedas de energia ou Ctrl+C não corrompam o modelo ou o estado do otimizador.
 Extremamente Vetorizado e Eficiente
O Paradoxo X não é apenas um modelo escrito em Python; é um estudo profundo de otimização computacional. Em vez de sucumbir aos gargalos clássicos de interpretadores Python, o código foi desenhado para delegar quase 100% do trabalho pesado para a camada C/Fortran do NumPy. O resultado é uma engine de IA puramente acadêmica que surpreende pela velocidade em hardware padrão.

A eficiência é atingida através de 4 pilares de otimização:

1. Eliminação Total de Laços Python no Backpropagation
Implementar backpropagation em redes neurais geralmente exige iteração sobre cada peso. No Paradoxo X, o cálculo dos gradientes da Multi-Head Attention e das Feed-Forward Networks é feito inteiramente via álgebra linear matricial (@, np.einsum). Um passo que levaria milissegundos em Python puro é executado em microssegundos em C.

2. Otimizador Adam Nível-Matriz
Enquanto implementações comuns atualizam pesos um a um usando dicionários e laços for, o adam_rapido.py e a integração no treino.py tratam os tensores de forma holística:

# Em vez de atualizar peso por peso:m = b1 * m + (1 - b1) * gradv = b2 * v + (1 - b2) * (grad ** 2)peso -= lr * (m / corr1) / (np.sqrt(v / corr2) + eps)
Isso elimina milhares de chamadas de função e alocações de memória por camada.

3. Engine de Dados Desacoplada (Zero Gargalo de I/O)
O dataloader.py utiliza um sistema de paginação SQL inteligente com Memory-Mapped I/O (PRAGMA mmap_size) e cache agressivo. O resultado é que o pipeline de dados nunca espera a CPU terminar o backpropagation, e vice-versa.

4. Concisão de Memória e KV Cache
A geração de texto (inferência) utiliza um KV Cache nativo que recalcula apenas os novos tokens da sequência, cortando drásticamente a redundância matemática e tornando o chat interativo viável mesmo sem aceleração por GPU.

Resumo: O Paradoxo X prova que é possível ter um loop de treinamento de Transformer viável, robusto e rápido sem recorrer a compiladores JIT (como JAX/TorchCompile) ou bibliotecas pesadas.

 Visão da Arquitetura
O núcleo do Paradoxo X é um Decoder-only Transformer (Pre-LayerNorm), a mesma arquitetura base do GPT-2.

text

        Entrada: "def soma(a, b):"                    
                    │                    
                    ▼        
        ┌─────────────────────┐        
        │   Tokenizer (BPE)   │ ──► [45, 88, 12, 5, 99, 3]        
        └─────────────────────┘                    
                    │       
       ┌────────────┴────────────┐       
       │       CAMADA TRANSFORMER │ (Repetido N vezes)
       │  ┌───────────────────┐  │       
       │  │   Layer Norm 1    │  │       
       │  └─────────┬─────────┘  │       
       │            ▼            │       
       │  ┌───────────────────┐  │       
       │  │ Multi-Head Attn   │◄─┼──► Máscara Causal & KV Cache       
       │  └─────────┬─────────┘  │       
       │     X + Attn (Residual) │       
       │            ▼            │       
       │  ┌───────────────────┐  │       
       │  │   Layer Norm 2    │  │       
       │  └─────────┬─────────┘  │       
       │            ▼            │       
       │  ┌───────────────────┐  │       
       │  │    Feed Forward   │  │       
       │  │  (Linear→GELU→Lin)│  │       
       │  └─────────┬─────────┘  │       
       │      X + FF (Residual)  │       
       └────────────┬────────────┘                    
                    │                    
                    ▼        
        ┌─────────────────────┐        
        │   Layer Norm Final  │        
        └─────────┬───────────┘        
                  ▼        
        ┌─────────────────────┐        
        │  Projeção (Logits)  │ ──► [0.12, -0.44, 0.98, ...]        
        └─────────────────────┘        
                  │                  
                  ▼        
        Top-K / Top-P / Beam Search                  
                  │                  
                  ▼        
              "return a + b"
 Módulos do Projeto
O ecossistema é dividido em 4 pilares fundamentais:

 1. Core & Treinamento (O "Motor")
O coração matemático do projeto. Onde a rede neural realmente aprende.

transformer.py: O Modelo. Implementa o bloco Transformer, funções GELU, Positional Encoding, estratégias de Sampling (Top-K/P, Temp) e Beam Search.
attention.py: O Foco. O mecanismo de Scaled Dot-Product Attention e Multi-Head Attention. Gerencia a máscara causal e o estado do KV Cache.
tokenizer.py: A Ponte. Transforma texto em IDs e vice-versa. Contém o algoritmo de treino BPE core e heurísticas para isolar blocos de código.
adam_rapido.py: O Motor. Otimizador Adam vetorizado. Atualiza centenas de milhares de pesos usando operações matriciais C-level via NumPy.
treino.py: O loop de treinamento definitivo (v6). Possui matemática exata de Forward/Backward vetorizada, serialização do estado do Adam, barra de progresso com ETA e sistema de checkpoints robusto.
 2. Visão & Código (Os "Sentidos")
Módulos de engenharia que permitem ao Paradoxo X entender o mundo além do texto puro.

vision.py: Módulo de visão computacional completo. Recebe uma imagem e devolve metadados, cores dominantes, orientação, tipo (foto vs diagrama) e texto via OCR (Tesseract). Tudo usando apenas Pillow.
refactor.py: O Code Engine. Analisa, corrige, melhora e cria código em qualquer linguagem. Possui corretores específicos (Python, JS/TS) e universais. No modo "Criar", consome os logits do Transformer treinado ou usa templates como fallback.
 3. Orquestração (O "Cérebro")
brain.py: Orquestra tudo. Contém o DetectorIntencao, a RAGEngine, o GeradorResposta (fallback sem modelo) e conecta a API de código e a Memória.
treinando.py: O Launcher. Script de entrada que configura os hiperparâmetros, carrega o dataset do SQLite e dispara o loop de treino.
teste_pad.py: O Validator. Teste de sanidade que verifica se o Dataloader está vazando tokens <PAD> como alvo de previsão.
 4. Memória & Dados (O "Subconsciente")
Como a IA lembra de você, como processa dados massivos e como o modelo é alimentado.

Memory.py: Sistema de memória persistente em SQLite. Gerencia o histórico, o contexto de arquivos analisados e as preferências do usuário (aprendidas automaticamente, ex: "me chamo João").
dataset.py: Gerenciador de dataset via CLI. Permite adicionar .txt, .json, .csv, .md ou pastas inteiras, além de gerenciar e exportar esses dados.
dataloader.py: Pipeline de dados de alta performance (v3). Conecta o banco ao treinamento com shuffles (global/página), attention masks e diagnóstico de comprimento de tokens.
apidataset.py: Servidor HTTP para alimentar o banco remotamente. Usa fila de escrita serializada (Thread + Queue) que zera o erro de "database is locked" do SQLite.
alimentador.py: Robô que puxa artigos da Wikipedia e os processa via Groq (LLaMA 3) para gerar textos de treino em português. Possui rate-limiting e retry com backoff exponencial.
extrair_wikipedia.py: Parser do dump XML da Wikipedia. Extrai textos limpos em massa usando apenas iterparse e regex.
 Início Rápido
1. Pré-requisitos
Certifique-se de ter o Python e o NumPy instalados:

bash

pip install numpy
pip install Pillow  # Opcional, apenas para o módulo vision.py
2. Preparar os Dados
O sistema espera um banco de dados SQLite contendo os textos de treino e um vocabulário BPE pré-treinado. Você tem três rotas:

Rota A: Coletar da Wikipedia (Automático via Groq)
Edite a GROQ_API_KEY no arquivo alimentador.py e rode:

bash

python alimentador.py --topicos 50
Rota B: Dump local da Wikipedia (Offline)
Baixe o dump XML da Wikipedia em português e rode:

bash

python extrair_wikipedia.py --xml ptwiki-latest-pages-articles.xml --limite 50000
python dataset.py add wikipedia_limpa.txt --categoria wikipedia
Rota C: Seus próprios textos

bash

python dataset.py add meus_codigos.txt
python dataset.py add pasta_com_arquivos/
3. Treinar o Tokenizer (Opcional)
Se adicionou dados novos, retreine o BPE:

bash

python dataset.py treinar --num-merges 1000
4. Treinar o Modelo
Use o script de treinamento. Ele permite configurar arquiteturas desde micro-modelos até redes maiores:

bash

python treinando.py
(O sistema de checkpoint permite pausar com Ctrl+C e retomar exatamente de onde parou, incluindo o estado do otimizador Adam).

 Guia de Uso da API
Chat Básico
O ParadoxoBrain unifica o modelo neural, a engine baseada em regras e o sistema de memória.

python

from brain import ParadoxoBrain

# Inicializa (carrega modelo, tokenizer, memória e RAG)
brain = ParadoxoBrain(
    caminho_vocab="vocab.json",
    caminho_modelo="modelo_paradoxox.json",
    caminho_db="paradoxox_memory.db"
)

# Conversação simples
print(brain.chat("Oi, tudo bem?"))

# Análise de código
print(brain.chat("""
Analisa esse código:
```python
def dividir(a, b):
    return a / b
"""))

Criação orientada a linguagem
print(brain.chat("Cria uma classe Pessoa com nome e idade em Python"))

Encerrar sessão limpando recursos
brain.fechar()

text


### Modo Debug / Metadados
Se você estiver construindo uma interface (como um bot do Discord ou Web), pode pedir os metadados da intenção:

```python
resposta = brain.chat("arruma esse bug", retornar_meta=True)

print(resposta["resposta"])   # Texto mostrado ao usuário
print(resposta["intencao"])   # "corrigir"
print(resposta["confianca"])  # 1.0
print(resposta["linguagem"])  # None
Usando o Módulo de Visão
Para analisar imagens de forma independente:

python

from vision import VisionProcessor

vp = VisionProcessor()
resultado = vp.processar("foto.jpg")

print(resultado.resumo())       #  foto.jpg (1920x1080px, 2.07MP) | ...
print(resultado.descricao)      # Descrição textual gerada
print(resultado.texto_ocr)      # Texto extraído (se houver)
Usando o RAG (Indexação de Contexto)
Você pode alimentar a base de conhecimento do ParadoxoX em tempo de execução:

python

# Indexa documentação ou arquivos do projeto
brain.indexar_documento("api.py", open("api.py").read())
brain.indexar_documento("README.md", open("README.md").read())

# Quando o usuário perguntar algo, o Brain automaticamente
# injeta os trechos mais relevantes no contexto do modelo.
brain.chat("Onde fica a função de login?")
Alimentando a API de Dados
Se tiver outra aplicação gerando textos de treino:

bash

# Terminal 1: Liga o servidor
python apidataset.py

# Terminal 2: Envia dados
curl -X POST http://localhost:7799/add \
     -H "Content-Type: application/json" \
     -d '{"texto": "O gato preto pulou a cerca."}'
<div align="center">
Desenvolvido como um estudo profundo de Modelos de Linguagem.<br>
Nenhuma magia negra, apenas <strong>Matrizes, Backpropagation e Python</strong>.
</div>
```


