# Classificação de Cenas Aéreas com Redes Neurais — Projeto 3

Projeto da Unidade III (Redes Neurais e Deep Learning) da disciplina de Ciência de Dados — Unifor.

**Autores:** Paulo Henrico Rabelo (matrícula 2312652) e Joey Alan (matrícula 2320416).

Comparamos duas MLPs e duas CNNs, treinadas do zero, no recorte de dez classes do NWPU-RESISC45, e medimos o efeito da resolução (128 × 128 versus 256 × 256) nas CNNs. As seis execuções finais e a avaliação única do teste foram concluídas. O YOLO *classify* é um bônus opcional ainda não executado.

## Dados e classes

O recorte tem 7.000 imagens RGB de 256 × 256 px, 700 por classe, cada uma com um único rótulo de cena. A ordem das classes é fixa em todo o código, métricas e matrizes:

| # | Pasta | Classe |
|---|---|---|
| 0 | `airport` | Aeroporto |
| 1 | `beach` | Praia |
| 2 | `circular_farmland` | Áreas agrícolas circulares |
| 3 | `dense_residential` | Área residencial densa |
| 4 | `desert` | Deserto |
| 5 | `forest` | Floresta |
| 6 | `harbor` | Porto |
| 7 | `mountain` | Montanha |
| 8 | `river` | Rio |
| 9 | `storage_tank` | Tanques de armazenamento |

O link OneDrive do catálogo oficial respondeu HTTP 403. Usamos uma cópia pública do mesmo ZIP no [Hugging Face](https://huggingface.co/datasets/isaaccorley/resisc45/blob/main/NWPU-RESISC45.zip), verificada por SHA-256. As imagens não vão para o Git.

```bash
mkdir -p dados/raw
curl -L --fail -o dados/raw/NWPU-RESISC45.zip \
  'https://huggingface.co/datasets/isaaccorley/resisc45/resolve/main/NWPU-RESISC45.zip'
echo 'beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53  dados/raw/NWPU-RESISC45.zip' | sha256sum -c -
unzip -q dados/raw/NWPU-RESISC45.zip 'NWPU-RESISC45/airport/*' 'NWPU-RESISC45/beach/*' \
  'NWPU-RESISC45/circular_farmland/*' 'NWPU-RESISC45/dense_residential/*' 'NWPU-RESISC45/desert/*' \
  'NWPU-RESISC45/forest/*' 'NWPU-RESISC45/harbor/*' 'NWPU-RESISC45/mountain/*' 'NWPU-RESISC45/river/*' \
  'NWPU-RESISC45/storage_tank/*' -d dados/raw
```

## Instalação

Requer Linux, Python 3.12 e [`uv`](https://docs.astral.sh/uv/) (ou `venv` + `pip`). As dependências diretas estão em `requirements.txt` e as versões exatas usadas, em `requirements.lock.txt`.

```bash
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
cp .env.example .env
./scripts/python_gpu.sh -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
```

`tensorflow[and-cuda]` instala as bibliotecas CUDA no próprio ambiente; o wrapper `scripts/python_gpu.sh` as expõe ao carregador. Sem GPU, tudo roda em CPU, mas devagar: num Ryzen 5 PRO 4650U medimos ~23 s por época na MLP-A-128, ~95 s na CNN-A-128 e ~490 s na CNN-B-256, o que daria mais de 10 h para as seis execuções. Use GPU ou o Google Colab. Se faltar memória de GPU, reduza `BATCH_SIZE_*` no `.env` e registre a alteração, pois o lote faz parte do protocolo.

## Ordem de execução

| Passo | Comando | Saídas |
|---|---|---|
| 1. Inventário e partições | `./scripts/python_gpu.sh scripts/preparar_dados.py` | `dados/splits/particoes.csv`, `inventario.json`, `quase_duplicatas.csv` |
| 2. Exploração | `notebooks/01_exploracao.ipynb` | `resultados/figuras/eda_*.png` |
| 3. Arquiteturas | `./scripts/python_gpu.sh scripts/resumo_arquiteturas.py` | `resultados/arquiteturas.csv`, `resultados/arquiteturas/*.txt` |
| 4. Treinos (um por vez) | `./scripts/python_gpu.sh scripts/treinar.py CNN-A-128` | `modelos/<exp>.keras`, `modelos/<exp>.json`, `resultados/historicos/<exp>.csv` |
| 5. Previsões de validação | `./scripts/python_gpu.sh scripts/prever.py` | `resultados/previsoes/<exp>_validacao.csv` |
| 6. Avaliação | `./scripts/python_gpu.sh scripts/avaliar.py` | `resultados/experimentos.csv`, `metricas/`, `figuras/` |
| 7. Teste (**uma única vez, ao final**) | `./scripts/python_gpu.sh scripts/prever.py --teste` e de novo `scripts/avaliar.py` | `previsoes_teste.csv`, `erros_teste.csv`, `selecao.json`, figuras de teste |
| 8. Resultados | `notebooks/02_resultados.ipynb` | tabelas e figuras consolidadas |

`./scripts/executar_tudo.sh` executa os passos 1, 3, 4, 5 e 6 em sequência e pula modelos já treinados. Com `--teste`, inclui o passo 7. No Google Colab, use `notebooks/00_colab_treino.ipynb`, que baixa os dados, instala as dependências, roda os seis treinos em GPU e copia os resultados para o Drive.

**Para avaliar sem treinar:** as previsões, métricas, históricos e figuras gerados estão em `resultados/`. Os checkpoints `.keras` estão disponíveis localmente em `modelos/`; para reproduzir as previsões em outra máquina, é necessário obtê-los junto à equipe ou executar os treinos.

## Preparação e prevenção de vazamento

- `preparar_dados.py` abre todas as imagens, confere dimensões (256 × 256) e modo de cor (RGB) e calcula SHA-256. Os originais nunca são alterados.
- Duplicatas exatas (SHA-256) e quase-duplicatas formam grupos. As quase-duplicatas são detectadas por dHash de 256 bits comparado nas 8 orientações, então rotações e espelhamentos também contam; o limiar de Hamming é definido por `NEAR_DUP_THRESHOLD`. Cada grupo é sorteado como uma unidade, de modo que todas as versões de uma cena ficam na mesma partição.
- A divisão é 70/15/15, estratificada por classe, com semente 42 e caminhos ordenados antes do sorteio. Sem grupos, seriam 490/105/105 imagens por classe; as contagens finais estão em `dados/splits/inventario.json`.
- A partição de cada arquivo fica salva em `particoes.csv`, com caminhos relativos, e é reutilizada por todos os experimentos e pelo bônus.
- A exploração visual usa só o treino. Validação e teste aparecem apenas em contagens e checagens de integridade e de sobreposição.
- A normalização é RGB redimensionado a partir do original (bilinear com antialias) e pixels ÷ 255. Nenhuma estatística é aprendida. O aumento de dados (espelhamentos e giros de 90°) atua apenas no treino.

## Arquiteturas e hipóteses

As quatro arquiteturas estão em `src/projeto3/models.py`. As camadas e os parâmetros de cada uma ficam em `resultados/arquiteturas/`.

| Modelo | Estrutura | Hipótese |
|---|---|---|
| MLP A | vetor 49.152 → Dense 256 → Dense 10 | Uma camada oculta larga; referência sem viés espacial. |
| MLP B | vetor 49.152 → Dense 256 → 128 → 64 → Dense 10 | Quase o mesmo número de parâmetros de A, com três camadas ocultas. Isola o efeito da **profundidade** numa MLP. |
| CNN A | 3 blocos [Conv 3×3 → BN → ReLU → MaxPool] (32/64/128) → GAP → Dense 10 | Convolução com pesos compartilhados capta textura local com uma fração dos parâmetros da MLP. |
| CNN B | 4 blocos (32/64/128/256) → GAP → Dense 128 → Dense 10 | Um bloco a mais dobra o campo receptivo e adiciona capacidade. Espera-se ganho maior em 256 px, onde o campo receptivo da CNN A cobre uma fração menor da cena. |

As camadas ocultas das MLPs usam BatchNorm e Dropout de 0,3; as CNNs têm Dropout de 0,3 antes da saída. O BatchNorm usa `momentum=0.9` em vez do padrão 0,99. Num teste com o padrão, depois de 2 épocas (cerca de 300 lotes) a variância móvel da primeira camada ainda era 0,048, quase toda herdada do valor inicial 1, enquanto a variância real dos lotes era 0,003. A validação colapsava numa única classe (11% de acurácia, contra 66% no treino). Com 0,9, as estatísticas de inferência acompanham as do treino já na primeira época. As CNNs usam `GlobalAveragePooling2D`, então filtros, kernels, blocos e cabeça, e portanto os parâmetros, são idênticos em 128 e 256 px; `resumo_arquiteturas.py` verifica isso. Nenhum peso é reaproveitado entre resoluções.

## Protocolo de treinamento

| Item | Valor |
|---|---|
| Biblioteca | TensorFlow/Keras (versões em `requirements.lock.txt` e em cada `modelos/<exp>.json`) |
| Inicialização | pesos novos em todas as execuções, sem pré-treinamento |
| Perda / otimizador | entropia cruzada categórica esparsa / Adam, taxa 0,001 |
| Lote executado | 8 nas duas resoluções (`BATCH_SIZE_128`, `BATCH_SIZE_256`), para caber na RTX 2050 de 4 GB |
| Épocas executadas | protocolo original: até 12; estudo de 60: 60 completas; tentativa com limite 448: 387 completas; retomada ramificada do checkpoint 372 até a época 448 |
| Seleção e parada | F1 macro de validação calculado a cada época; checkpoint da época de maior F1; parada após 4 épocas sem melhora (`PATIENCE`) |
| Semente | 42 (`keras.utils.set_random_seed`, embaralhamento e sorteio das partições) |
| Aumento | espelhamento horizontal/vertical e rotação de 90° aleatórios, só no treino (`AUGMENTATION=1`) |
| Custo | `time.perf_counter` em volta de `model.fit`, mais o tempo de cada época; exclui download e preparação |

Pré-processamento, semente, otimizador, taxa, lote e política de parada são os mesmos para cada CNN nas duas resoluções, o que isola o efeito da resolução. O teste não é lido durante o treino nem na escolha de configurações. Ele é previsto uma única vez, com `prever.py --teste`, depois de encerradas as escolhas. Buscas exploratórias extras devem ficar separadas das seis execuções finais; por exemplo, rode-as com outro `.env` e não sobrescreva `modelos/`.

Cada `modelos/<exp>.json` registra a arquitetura, os hiperparâmetros, o critério de parada, a época do checkpoint, o F1 macro de validação do checkpoint recuperado, os tempos (total e médio por época), o tamanho do arquivo, o hardware (GPU/CPU) e as versões das bibliotecas.

## Resultados dos seis treinos

| Modelo | F1 macro validação | F1 macro teste | Tempo total (s) |
|---|---:|---:|---:|
| MLP-A-128 | 0,5409 | 0,5295 | 96,5 |
| MLP-B-128 | 0,5325 | 0,5261 | 118,2 |
| CNN-A-128 | 0,8169 | 0,8041 | 157,1 |
| CNN-B-128 | **0,8195** | **0,8410** | 182,3 |
| CNN-A-256 | 0,8067 | 0,8095 | 380,3 |
| CNN-B-256 | 0,8170 | 0,8204 | 434,6 |

`CNN-B-128` foi selecionada pelo maior F1 macro de validação. O teste foi previsto uma vez após essa escolha; o lote de **inferência** foi 4 por causa da memória da GPU e não altera o protocolo de treino. O artigo em `docs/artigo.pdf` discute custo, curvas, confusões e erros. Os números completos estão em `resultados/experimentos.csv` e `resultados/metricas/`.

### Verificação do limite de 24 épocas

Depois dos seis treinos originais, elevamos **somente** `MAX_EPOCHS` de 12 para 24 e repetimos a `CNN-B-128` em um diretório isolado. Lote 8, paciência 4, semente 42, arquitetura, taxa de aprendizagem, dados e aumento permaneceram iguais. O treino executou 12 épocas e parou antecipadamente: o melhor F1 macro de validação foi **0,8255 na época 8**; as épocas 9–12 não superaram esse valor. O checkpoint de 8 foi restaurado. O limite maior não forçou épocas adicionais nem demonstrou ganho causado por mais épocas; a diferença frente ao treino original (F1 0,8195 na época 10) ocorreu antes da época 12 e pode resultar de variação entre execuções na GPU.

O histórico, log, gráfico e metadados dessa repetição estão em `resultados/historicos/CNN-B-128-24ep.*`, `resultados/figuras/curvas_CNN-B-128-24ep.png` e `modelos/CNN-B-128-24ep.json`. O checkpoint local está em `modelos/CNN-B-128-24ep.keras` (fora do Git, como os demais checkpoints). Para reproduzir a repetição, use uma cópia isolada do projeto com os mesmos dados e configure `MAX_EPOCHS=24`, `BATCH_SIZE_128=8`, `PATIENCE=4` e `AUGMENTATION=1` no `.env`; o `.env.example` contém valores genéricos de lote e paciência. Os resultados e documentos originais continuam referentes ao protocolo de 12 épocas. Aumentar apenas o limite mantém a parada por quatro épocas sem melhora; por isso uma execução pode terminar antes da época 24.

### Comparação com 60 épocas completas

Para verificar o efeito de continuar treinando, repetimos a `CNN-B-128` do zero por **60 épocas completas**, em um diretório isolado. Mantivemos dados, arquitetura, lote 8, Adam 0,001, aumento e semente 42. Nesta execução desativamos apenas a parada antecipada com `--todas-epocas`; o checkpoint de maior F1 macro de validação continuou sendo salvo e restaurado. O treino levou **779,0 s (13,0 min)** na RTX 2050 e terminou sem erro. O sistema usou swap durante o treino, mas os tempos por época permaneceram próximos de 12 s depois da primeira época.

Para separar o efeito da duração da variação entre execuções, a tabela abaixo compara os melhores checkpoints que **a mesma execução de 60 épocas** teria fornecido se o limite fosse 12, 24 ou 60. O tempo é a soma dos tempos das épocas no histórico; o tempo total de `model.fit` inclui pequena sobrecarga adicional.

| Limite observado | Melhor época até o limite | F1 macro validação | Acurácia validação | Tempo acumulado |
|---:|---:|---:|---:|---:|
| 12 | 10 | 82,59% | 82,55% | 3,2 min |
| 24 | 17 | 87,13% | 87,04% | 5,6 min |
| 60 | **56** | **92,66%** | **92,76%** | **12,9 min** |

O F1 da **última época (60)** foi 88,12%; por isso usamos o checkpoint da época 56, e não os pesos finais. O ganho de 10,07 pontos percentuais entre os melhores checkpoints até 12 e até 60 ocorreu na **mesma execução**. A validação ainda apresentou novos recordes após a época 40, sem evidência de piora sustentada até a época 60, embora oscile bastante. Esses números são exploratórios: uma única semente e a escolha repetida de checkpoints pela mesma validação não comprovam o desempenho em dados novos. O conjunto de teste não foi usado nesta comparação.

Os artefatos estão em `resultados/historicos/CNN-B-128-60ep.*`, `modelos/CNN-B-128-60ep.json`, `resultados/comparacao_epocas.csv` e `resultados/figuras/comparacao_epocas_CNN-B-128.png`. O checkpoint local `modelos/CNN-B-128-60ep.keras` fica fora do Git. `scripts/comparar_epocas.py` regenera tabela e gráfico. Para reproduzir sem substituir os modelos originais, use uma cópia isolada do projeto com os mesmos dados, configure no `.env` `MAX_EPOCHS=60`, `BATCH_SIZE_128=8`, `PATIENCE=4` e `AUGMENTATION=1`, e execute:

```bash
./scripts/python_gpu.sh scripts/treinar.py CNN-B-128 --todas-epocas
./scripts/python_gpu.sh scripts/comparar_epocas.py
```

Sem `--todas-epocas`, a parada por paciência continua ativa e o treino pode terminar antes de 60 épocas. O artigo e os resultados finais originais permanecem associados ao protocolo inicial de 12 épocas; esta comparação é uma análise posterior.

### Tentativa com limite de 448 épocas: interrompida após 387

Uma nova execução da `CNN-B-128` foi iniciada do zero com limite de **448 épocas**, mantendo os mesmos dados, arquitetura, lote 8, Adam 0,001, aumento, semente 42 e checkpoint por F1 macro de validação. A parada antecipada ficou desativada com `--todas-epocas`. O usuário pediu a interrupção durante a época 388; portanto **387 épocas foram concluídas nessa execução original**. O arquivo salvo foi verificado por nova inferência nas 1.049 imagens de validação. O melhor checkpoint ocorreu na **época 372**: F1 macro **97,32%**, acurácia **97,33%** (1.021/1.049 imagens) e precisão macro **97,35%**. A época 387 teve F1 de 94,75%; seus pesos não substituíram o checkpoint.

Comparação dos melhores checkpoints observados **dentro dessa mesma execução**:

| Épocas consideradas | Melhor época | F1 macro validação | Acurácia validação | Tempo acumulado |
|---:|---:|---:|---:|---:|
| 12 | 8 | 80,73% | 81,60% | 3,2 min |
| 60 | 56 | 92,42% | 92,47% | 13,0 min |
| 150 | 149 | 95,99% | 96,00% | 31,5 min |
| 250 | 229 | 96,75% | 96,76% | 52,0 min |
| 350 | 335 | 97,14% | 97,14% | 72,4 min |
| 387 | **372** | **97,32%** | **97,33%** | **81,4 min** |

O ganho de 150 a 387 épocas foi de 1,33 ponto percentual de F1 por cerca de 50 minutos adicionais. A perda de treino se aproximou de zero, enquanto a de validação oscilou perto de 0,2 no trecho final; há sinal de sobreajuste/instabilidade em algumas épocas, embora o melhor F1 ainda tenha melhorado. O swap de 4 GB ficou cheio e houve episódios de lentidão; a GPU permaneceu em torno de 50–54 °C. A interrupção impediu o script de gerar automaticamente o JSON final, então `modelos/CNN-B-128-448ep-parcial.json` foi reconstruído do histórico e do checkpoint verificado e marca explicitamente `interrompido_pelo_usuario`.

Histórico, metadados, relatório por classe e gráfico: `resultados/historicos/CNN-B-128-448ep-parcial.csv`, `modelos/CNN-B-128-448ep-parcial.json`, `resultados/metricas/CNN-B-128-448ep-parcial_validacao_por_classe.csv` e `resultados/figuras/comparacao_epocas_448_parcial.png`. A tabela reproduzível está em `resultados/comparacao_epocas_448_parcial.csv`; `scripts/comparar_epocas.py` regenera os gráficos e as tabelas. O checkpoint local `.keras` fica fora do Git, como os demais modelos. O `.env` local e o `.env.example` têm `MAX_EPOCHS=448` como **limite configurado**, não como quantidade concluída.

Este é um estudo exploratório de **validação**. O teste do artigo pertence ao protocolo original de 12 épocas e não foi reavaliado para o novo checkpoint; por isso 97,32% não deve ser apresentado como acurácia ou F1 de teste. A seleção do melhor ponto entre centenas de épocas pode favorecer a própria validação, e uma repetição com outras sementes ou um teste independente seria necessária para estimar generalização.

### Retomada a partir do checkpoint da época 372 até a época 448

Depois da interrupção, treinamos mais **76 épocas**, da 373 à 448, começando com os pesos do melhor checkpoint salvo na época 372. Assim, as épocas 373–387 foram **refeitas**. Os pesos e o estado do otimizador na época 387 não existiam; o Adam foi reiniciado. Esta é uma **ramificação** da execução original, não uma continuação exata a partir da época 388. Dados, arquitetura, lote 8, taxa 0,001, aumento e semente permaneceram iguais. A parada antecipada ficou desativada. Cada época nova salvou também o modelo completo mais recente, com estado do otimizador.

O segmento concluiu as 76 épocas em **818,7 s (13,6 min)** na RTX 2050. Seu melhor F1 macro de validação foi **97,322% na época 390**, ligeiramente abaixo dos **97,325%** do checkpoint de origem (372). A época 448 terminou com F1 **96,652%** e acurácia **96,663%**. O melhor checkpoint considerando os dois segmentos continua sendo o da **época 372**, com F1 **97,325%** e acurácia **97,331%**. O arquivo salvo foi recarregado e essa métrica foi reproduzida nas 1.049 imagens de validação. Portanto, neste experimento, continuar até a época 448 **não melhorou o melhor resultado de validação**. O conjunto de teste não foi usado nessa retomada.

O histórico novo está em `resultados/historicos/CNN-B-128-448ep-retomada.csv`, os metadados em `modelos/CNN-B-128-448ep-retomada.json` e o gráfico com as duas trajetórias em `resultados/figuras/comparacao_retomada_448.png`. O modelo completo da última época fica localmente em `modelos/CNN-B-128-448ep-retomada-ultimo.keras` (fora do Git); o melhor checkpoint segue sendo `modelos/CNN-B-128-448ep-parcial.keras`. Para reproduzir a ramificação em uma cópia isolada que contenha o checkpoint de origem:

```bash
./scripts/python_gpu.sh scripts/retomar_448.py --limite 448
.venv/bin/python scripts/grafico_retomada_448.py
```

O script recusa sobrescrever os arquivos de uma retomada já executada. Os documentos e slides anteriores retratam a tentativa interrompida em 387 épocas; ao usar o gráfico novo, identifique explicitamente a ramificação e o reinício do otimizador.

## Evidências geradas (`scripts/avaliar.py`)

- `resultados/experimentos.csv`: por modelo, acurácia, F1 macro, precisão e recall macro (validação e teste), parâmetros, tamanho, épocas, checkpoint, tempos, lote e dispositivo.
- `resultados/metricas/<exp>_<particao>_por_classe.csv`: precisão, recall, F1 e suporte nas dez classes. Quando uma classe nunca é prevista, a precisão é 0/0; usamos `zero_division=0` e listamos essas classes em `classes_sem_previsao_*`.
- `resultados/metricas/<exp>_<particao>_confusao.csv` e as figuras `confusao_*.png`: contagens e normalização por classe real, com reais nas linhas e previstas nas colunas.
- `figuras/curvas_*.png` e `painel_curvas_*.png`: perda e acurácia de treino e validação por época, com o checkpoint marcado.
- `figuras/desempenho_custo_*.png` e `f1_por_classe_*.png`.
- `erros_teste.csv` e `figuras/erros_teste.png`: até seis erros de teste, os de maior confiança, do modelo com maior F1 macro de validação (`selecao.json`).
- `resultados/previsoes_teste.csv`: previsões de teste de todos os modelos, com confiança e as dez probabilidades.

## Bônus: YOLO classify

Usa um ambiente separado, para não misturar CUDA do PyTorch com a do TensorFlow:

```bash
uv venv --python 3.12 .venv-yolo
uv pip install --python .venv-yolo/bin/python -r requirements-yolo.txt
.venv-yolo/bin/python scripts/yolo_bonus.py --pesos yolo11n-cls.pt --epocas 30 --imgsz 256 --lote 32
./scripts/python_gpu.sh scripts/avaliar.py
```

O script monta `dados/yolo/{train,val,test}/<classe>/` com links simbólicos para as mesmas partições, ajusta os pesos pré-treinados no ImageNet e salva `modelos/YOLO-cls.pt`, o histórico e as previsões no mesmo formato. Os argumentos completos do treino ficam em `modelos/YOLO-cls.json`. A Ultralytics escolhe o checkpoint pela acurácia top-1 de validação, e não pelo F1 macro; registramos o F1 macro desse checkpoint. `avaliar.py` inclui o YOLO nas tabelas e compara com a CNN de maior F1 macro de validação (`selecao.json`).

## Modelos salvos

Os seis arquivos `.keras` são ignorados pelo Git por causa do tamanho (as MLPs têm cerca de 49 MB cada). Eles estão anexados à [release `resultados-v1`](https://github.com/JoeyAlanS/redes-reurais-fotos-satelite/releases/tag/resultados-v1) deste repositório privado; é necessário acesso ao repositório para baixá-los. Para reproduzir as previsões sem treinar:

```bash
gh release download resultados-v1 -p '*.keras' -D modelos
cd modelos && sha256sum -c SHA256SUMS.txt && cd ..
```

Os metadados, resumos e hashes SHA-256 ficam versionados em `modelos/`. O professor precisará ser adicionado como colaborador ao repositório privado para acessar a release.

## Documentos (`docs/`)

`docs/acompanhamento.pdf`, `docs/artigo.pdf` e `docs/pitch.pdf` são gerados a partir dos fontes LaTeX em `docs/src/`:

```bash
./docs/src/compilar.sh            # os três; ou: ./docs/src/compilar.sh artigo
```

O script roda `scripts/dados_docs.py`, que lê `dados/splits/inventario.json`, `resultados/experimentos.csv` e `resultados/selecao.json` e grava os números em `docs/src/gerado/dados.tex`. Depois, compila com XeLaTeX ou Tectonic. O artigo foi atualizado com os seis resultados, gráficos e discussão; acompanhamento e pitch ainda exigem revisão dos autores antes da entrega. O acompanhamento não deve mostrar métricas de teste.

### Apresentação no Canva e gráficos adicionais

A [apresentação editável no Canva](https://www.canva.com/d/Hp0Pc7KYV-WWPwz) tem 14 slides. O visual segue como referência o modelo fornecido pelos autores; o conteúdo usa somente os resultados medidos deste projeto. Uma [cópia em PDF](docs/apresentacao_canva.pdf) permite apresentar sem conexão. O [HTML fonte](docs/apresentacao_canva.html) e o [pacote para reimportação](docs/apresentacao_canva.zip) também estão versionados.

Quatro gráficos novos são gerados dos CSVs, sem valores simulados:

| Gráfico | Fonte dos dados |
| --- | --- |
| Efeito da resolução nas CNNs | `resultados/experimentos.csv` |
| Precisão e recall por classe da CNN-B-128 | `resultados/metricas/CNN-B-128_teste_por_classe.csv` |
| Confusões mais frequentes da CNN-B-128 | `resultados/metricas/CNN-B-128_teste_confusao.csv` |
| Evolução e checkpoint da CNN-B-128 | `resultados/historicos/CNN-B-128.csv` |

Para regenerar os gráficos e o pacote de importação:

```bash
.venv/bin/python scripts/graficos_apresentacao.py
.venv/bin/python scripts/empacotar_slides_canva.py
```

Os gráficos ficam em `resultados/figuras/apresentacao_*.png`. Se os dados forem atualizados, regenere os gráficos e o pacote antes de revisar os slides; o PDF e a apresentação no Canva não são atualizados automaticamente. Os gráficos inseridos no Canva são imagens; o texto e os demais elementos dos slides podem ser editados no editor.

## Estrutura

```text
dados/raw/            ZIP e imagens (fora do Git)
dados/splits/         particoes.csv, inventario.json, quase_duplicatas.csv
notebooks/            00_colab_treino.ipynb, 01_exploracao.ipynb, 02_resultados.ipynb
src/projeto3/         classes, preparação, dataset, modelos, avaliação
scripts/              preparar_dados, resumo_arquiteturas, treinar, comparar_epocas, prever, avaliar, yolo_bonus, dados_docs, graficos_apresentacao, empacotar_slides_canva
modelos/              checkpoints (fora do Git) e metadados .json
resultados/           experimentos.csv, previsoes_teste.csv, historicos/, previsoes/, metricas/, figuras/
docs/                 acompanhamento.pdf, artigo.pdf, pitch.pdf, apresentacao_canva.{html,zip,pdf}; fontes LaTeX em docs/src/
```

## Referências

- CHENG, G.; HAN, J.; LU, X. Remote sensing image scene classification: benchmark and state of the art. *Proceedings of the IEEE*, v. 105, n. 10, p. 1865–1883, 2017.
- TensorFlow: [classificação de imagens](https://www.tensorflow.org/tutorials/images/classification) e [catálogo RESISC45](https://www.tensorflow.org/datasets/catalog/resisc45).
- Keras: [GlobalAveragePooling2D](https://keras.io/api/layers/pooling_layers/global_average_pooling2d/) e [callbacks](https://keras.io/api/callbacks/).
- scikit-learn: [métricas de classificação](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).
- Ultralytics: [YOLO classify](https://docs.ultralytics.com/tasks/classify/).
- KRAWETZ, N. *Kind of like that* (dHash), 2013. Disponível em: https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html.
