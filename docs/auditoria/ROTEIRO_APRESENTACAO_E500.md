# Roteiro de fala — Classificação de Cenas Aéreas com Redes Neurais (estudo E500)

Apresentação revisada no Canva: 25 slides, incluindo um apêndice técnico ao final. Tempo-alvo da apresentação principal: cerca de 15 minutos. Tempo-alvo: cerca de 15 minutos.
Cada bloco traz a fala sugerida, onde dar ênfase (**negrito**) e a transição para o slide seguinte.
Todos os números vêm dos próprios slides (fontes indicadas no rodapé de cada um).

Divisão sugerida entre os dois apresentadores: Paulo, slides 1–13 (até o fim das curvas de treino); Joey, slides 14–24. O slide 25 é um apêndice técnico para perguntas (ajustem como preferirem).

---

## 1 · Capa — *Classificação de cenas aéreas com redes neurais* (≈ 30 s)

Bom dia. Somos Paulo Henrico Rabelo e Joey Alan, e vamos apresentar o Projeto 3: a classificação de cenas aéreas com redes neurais.
Comparamos **seis arquiteturas**, cada uma treinada por **500 épocas completas**, usando um recorte da base pública NWPU-RESISC45.
A pergunta que guia a apresentação é simples: que tipo de rede reconhece melhor uma cena vista de cima, e quanto custa chegar lá?

*Transição:* Antes das redes, vamos ao problema.

## 2 · O problema (≈ 45 s)

A tarefa é de classificação: **uma imagem, uma classe**. A rede recebe uma foto aérea e precisa dizer que tipo de cena é — um aeroporto, uma floresta, um rio ou um porto, por exemplo.
O painel à direita mostra por que isso não é trivial: são imagens de treino que se parecem com outra classe. Texturas de deserto e montanha, por exemplo, podem ser muito próximas.
Nosso objetivo foi comparar arquiteturas e tamanhos de imagem **sob o mesmo protocolo de treino**, para que as diferenças venham do modelo, e não de condições diferentes.

*Transição:* Vamos ver com que dados trabalhamos.

## 3 · Dados e partições (≈ 45 s)

São **7.000 imagens RGB de 256 por 256 pixels**, em **10 classes com 700 imagens cada** — uma base equilibrada.
A divisão usa a **semente fixa 42**: **4.901 imagens de treino (70%)**, **1.049 de validação** e **1.050 de teste**, cerca de 15% cada.
Reparem que validação e teste não têm exatamente o mesmo tamanho. Isso é intencional, e o próximo slide explica o motivo.

*Transição:* A diferença vem da preparação dos dados.

## 4 · Preparação dos dados (≈ 1 min)

A preparação teve três etapas.
**Primeiro, similaridade**: usamos SHA-256 e dHash para encontrar cópias idênticas e versões muito próximas da mesma cena.
**Segundo, partição**: cada grupo de imagens semelhantes fica inteiro em uma única partição — treino, validação ou teste. Assim, a rede não pode ser avaliada numa imagem que ela praticamente já viu no treino. É por isso que a validação ficou com 1.049 imagens.
**Terceiro, treino**: os pixels são divididos por 255, e o aumento de dados — espelhos e giros — é aplicado **só no treino**.
A ênfase aqui é **evitar vazamento de dados**: o desempenho medido precisa refletir imagens realmente novas.

*Transição:* Com os dados prontos, quais redes comparamos?

## 5 · As seis arquiteturas comparadas (≈ 1 min)

Temos duas famílias.
À esquerda, os **MLPs**, que tratam a **imagem como vetor**: os pixels são achatados numa lista. O MLP A tem uma camada oculta e o B tem três; ambos passam de **12,5 milhões de parâmetros**.
À direita, as **CNNs**, que exploram **padrões espaciais** com convoluções. A CNN A tem três blocos convolucionais e cerca de **95 mil parâmetros**; a CNN B tem quatro blocos e **424 mil**.
Um contraste importante: **as CNNs têm cerca de 30 a 130 vezes menos parâmetros que os MLPs**. Tamanho não é tudo — a forma como a rede olha para a imagem pesa mais.
Os nomes seguem o padrão família, variante e resolução: CNN-B-256 é a CNN B com entrada de 256 pixels. Os MLPs foram treinados em 128 pixels; as CNNs, em 128 e em 256.

*Transição:* Agora, como essas redes foram treinadas.

## 6 · Como treinamos os modelos (≈ 1 min)

Este é o fluxo completo, lido da esquerda para a direita e de cima para baixo.
Partimos do **dataset**; verificamos a **integridade** — leitura, tamanho, canais e duplicatas —; fazemos a **divisão 70/15/15** estratificada, com duplicatas juntas; e o **pré-processamento** em 128 ou 256 pixels.
No **treino**, cada modelo começa com pesos novos, usa o otimizador Adam com taxa 0,001 e lotes de 8 imagens. Ao fim de cada época, calculamos o **F1 macro na validação** e guardamos o **melhor checkpoint**.
Só no final vem o **teste**: as 1.050 imagens são avaliadas nos seis modelos.
Um ponto de transparência: essa leitura do teste foi registrada com os hashes dos checkpoints, mas **é a terceira vez que o conjunto de teste é lido no projeto**. Voltaremos a isso nas limitações.

*Transição:* Vamos aos números do protocolo deste estudo.

## 7 · Protocolo E500 (≈ 40 s)

Resumindo o estudo E500 em três números: **8 imagens por lote**, **500 épocas em cada modelo** e **6 modelos treinados do zero**, numa GPU RTX 2050.
O tempo total de treino variou de **47 minutos**, no MLP-A-128, a **250 minutos**, na CNN-B-256.
Não usamos parada antecipada: **todas as 500 épocas foram executadas**. A época usada para avaliar cada modelo não é a última, e sim a de **maior F1 de validação**.
Escolhemos o **F1 macro** porque ele dá o mesmo peso às dez classes: um modelo não consegue um bom F1 macro acertando bem só algumas classes.

*Transição:* Como esse F1 evoluiu ao longo das 500 épocas? Vamos ver família por família.

## 8 · F1 na validação · MLP-A/B (≈ 45 s)

Vamos olhar o treino família por família, começando pelos MLPs.
No gráfico, a curva **azul** é o F1 macro de validação; a **cinza**, a acurácia de treino; a **linha vermelha**, o checkpoint escolhido.
A acurácia de treino continua subindo ao longo das 500 épocas, mas o F1 de validação **estaciona**: **0,6387 no MLP-A**, na época 214, e **0,6674 no MLP-B**, na época 253.
A distância crescente entre as duas curvas é o primeiro sinal de que a rede decora o treino sem generalizar.

*Transição:* A perda confirma essa leitura.

## 9 · Curvas de perda · MLP-A/B (≈ 45 s)

Agora a perda: **azul** para treino, **laranja** para validação.
A perda de treino cai sem parar. A de validação **para de cair cedo** e, no MLP-A, **volta a subir**: é o sinal clássico de **sobreajuste**.
Isso explica por que os melhores checkpoints dos MLPs ficaram no meio do treino, e não no fim.

*Transição:* E as CNNs, com a mesma entrada de 128 pixels?

## 10 · F1 na validação · CNN-A/B 128 px (≈ 45 s)

Com a mesma resolução dos MLPs, o comportamento muda completamente.
O F1 sobe rápido nas primeiras épocas e acompanha o treino de perto: **0,9598 na CNN-A-128** e **0,9705 na CNN-B-128**.
São **cerca de 30 pontos acima dos MLPs**, com a mesma entrada e muito menos parâmetros: a diferença vem da convolução.
Os checkpoints ficaram tarde, nas épocas 495 e 428 — a CNN-A ainda melhorava perto do fim.

*Transição:* Vejamos a perda dessas duas redes.

## 11 · Curvas de perda · CNN-A/B 128 px (≈ 40 s)

Treino e validação **caem juntos** nas primeiras épocas.
Na CNN-A-128, as duas curvas seguem próximas até o fim. Na CNN-B-128, a validação fica **acima do treino e mais ruidosa** na parte final: há algum sobreajuste, mas muito menor que nos MLPs.

*Transição:* O que acontece quando dobramos a resolução para 256 pixels?

## 12 · F1 na validação · CNN-A/B 256 px (≈ 45 s)

Em 256 pixels, a **CNN-A-256 chega a 0,9444**, no checkpoint da época 408, e a **CNN-B-256 a 0,9800**, na época 313 — o **maior F1 de validação entre os seis modelos**.
Reparem que, de novo, a melhor época não é a última. É por isso que guardamos o melhor checkpoint em vez de usar o modelo do fim do treino.

*Transição:* A perda mostra o porquê.

## 13 · Curvas de perda · CNN-A/B 256 px (≈ 45 s)

Aqui a perda de validação **oscila bastante na segunda metade**, com **picos fortes na CNN-A-256**. Na CNN-B-256, ela volta a subir depois do checkpoint da época 313.
A mensagem desta sequência de gráficos é que treinar 500 épocas sem parada antecipada **exige um critério de seleção**: sem o checkpoint pela validação, acabaríamos avaliando uma época pior.

*Transição:* Vamos colocar os seis modelos lado a lado.

## 14 · Validação · seis arquiteturas (≈ 1 min)

A tabela resume a validação, com 1.049 imagens. As linhas estão agrupadas por família e, dentro das CNNs, pela variante.
Os MLPs ficam em **0,639 e 0,667** de F1. Todas as CNNs passam de **0,94**.
A melhor é a **CNN-B-256, com F1 e acurácia de 98,00%** na validação, no checkpoint da época 313. É ela que levamos ao teste como modelo principal.
A última coluna mostra o custo: as versões em 256 pixels levam **cerca de três vezes mais tempo por época** — a CNN-B-256 levou quase 250 minutos.
E reforçando: **essa escolha foi feita só com a validação**. O teste só foi lido depois.

*Transição:* Será que as 500 épocas valeram a pena em relação ao treino inicial?

## 15 · 12 × 500 épocas · F1 e custo (≈ 1 min)

À esquerda, o F1 de validação de cada arquitetura no **treino inicial, limitado a 12 épocas**, em cinza, e no **E500**, em azul. Todos os modelos melhoraram — nas CNNs, de cerca de 0,82 para 0,94 a 0,98.
À direita, o mesmo F1 contra o **tempo total de treino**, em escala logarítmica. Círculos são o treino de 12 épocas; quadrados, o de 500. O ganho veio com um custo de tempo muito maior.
Atenção: os dois treinos são execuções independentes, e essa comparação é **de validação, não de teste**.

*Transição:* Um dos fatores de custo é a resolução. Vale a pena aumentá-la?

## 16 · O impacto da resolução (≈ 1 min)

Passar de 128 para 256 pixels significa **4 vezes mais posições de pixel**: 65.536 contra 16.384.
Isso se traduz em cerca de **3 vezes mais tempo por época**: de 9,0 para 26,6 segundos na CNN A e de 10,2 para 29,9 na CNN B.
E o efeito no desempenho **depende da arquitetura**: a **CNN A caiu** de 95,98% para 94,44% de F1, enquanto a **CNN B subiu** de 97,05% para 98,00%.
A leitura que fazemos é cautelosa: com uma única execução por configuração, a resolução maior não é uma melhoria garantida; ela ajudou a rede mais profunda e custou caro nas duas.

*Transição:* Com as escolhas feitas, chegamos ao teste.

## 17 · Resultados no teste · E500 (≈ 1 min)

Agora sim, o **teste: 1.050 imagens** que não participaram de nenhuma escolha deste estudo.
A ordem dos modelos se mantém: MLPs entre **0,616 e 0,665** de F1; CNNs entre **0,943 e 0,976**.
O destaque é a **CNN-B-256: F1 macro de 97,63% e 1.025 acertos em 1.050 imagens**. A diferença para a validação, que foi de 98,00%, é pequena, o que sugere que a seleção não ficou presa a particularidades da validação.

*Transição:* Vamos olhar esse resultado classe por classe.

## 18 · F1 por classe · teste · CNN-B-256 (≈ 45 s)

O gráfico mostra o F1 de cada classe no teste, do melhor para o pior. Observem que o eixo começa em 88%, para destacar as diferenças.
**Agrícola circular chega a 100%**; floresta, residencial densa e porto ficam em 99,5%.
As classes mais difíceis são **rio, aeroporto, deserto e montanha**, entre 94% e 96%. Mesmo a pior classe passa de 94%.

*Transição:* Onde estão exatamente os erros?

## 19 · 25 erros no teste · CNN-B-256 (≈ 40 s)

Dos 1.050 casos, foram **25 erros**, contados aqui pela classe real da imagem.
**Deserto lidera, com 7**, seguido de **aeroporto, com 5**, e **rio, com 4**. Montanha e tanques têm 3 cada. Agrícola circular e floresta não tiveram nenhum erro.

*Transição:* A matriz de confusão mostra para onde esses erros vão.

## 20 · Matriz de confusão · teste (≈ 1 min)

Nas linhas estão as classes reais; nas colunas, as previstas. A diagonal são os acertos.
À esquerda, as contagens; à direita, os valores normalizados por classe real, que facilitam comparar.
O padrão mais claro é a confusão entre **deserto e montanha**: há imagens de deserto previstas como montanha e de montanha previstas como deserto. As duas classes compartilham relevo e textura do solo.
Fora isso, os erros são poucos e espalhados.

*Transição:* Vejamos alguns desses casos.

## 21 · Exemplos de erros · teste · parte 1/2 (≈ 40 s)

Este slide amplia os três primeiros casos, escolhidos entre os seis erros com maior confiança do modelo.
O primeiro era deserto e foi previsto como montanha, com 100% de confiança. O segundo também era deserto previsto como montanha, com 99,39%. O terceiro era montanha prevista como deserto, com 97,97%.
Dunas e encostas podem ter texturas e formas parecidas em imagens aéreas. Isso é uma interpretação visual possível, não uma causa comprovada pelo treinamento.
A confiança mostrada é a maior saída softmax; não foi calibrada e não deve ser entendida como probabilidade real de acerto.

*Transição:* Na próxima página, estão os outros três erros.

## 22 · Exemplos de erros · teste · parte 2/2 (≈ 40 s)

Aqui estão os três exemplos restantes. O primeiro é deserto previsto como montanha, com 96,77%; o segundo é montanha prevista como deserto, com 96,53%; e o terceiro é uma imagem de tanques prevista como aeroporto, com 94,42%.
Os dois primeiros reforçam a confusão entre deserto e montanha. O caso de tanques e aeroporto mostra outro tipo de semelhança possível, mas os exemplos não bastam para provar o motivo de cada erro.
Reforço: uma confiança softmax alta não garante acerto nem é uma probabilidade calibrada.

*Transição:* Agora vamos considerar as limitações do experimento.

## 23 · Limitações (≈ 1 min)

Quatro limitações principais.
**Uma execução por configuração**: diferenças pequenas, como entre as CNNs, podem mudar com outra semente.
**Teste da mesma distribuição**: o resultado não mede o desempenho em novas regiões ou outros sensores.
**Resolução simulada**: reduzir a imagem não reproduz o ruído de outro sensor.
**Hash de imagens**: cenas parcialmente sobrepostas podem escapar da detecção de duplicatas.
E, como dissemos, **esta é a terceira leitura do conjunto de teste** no projeto. Por isso, tratamos as comparações como descritivas, e o próximo passo natural é repetir com outras sementes.

*Transição:* Para fechar, as conclusões.

## 24 · Conclusões (≈ 1 min)

Três números resumem o trabalho.
**0,9763**: o F1 macro de teste da CNN-B-256, o melhor modelo.
**+16,3 pontos** de F1 na validação em relação ao treino inicial de 12 épocas da mesma arquitetura: treinar mais, com seleção pelo melhor checkpoint, fez diferença.
**+31,1 pontos** de F1 no teste entre a CNN-B-256 e o melhor MLP: **a estrutura convolucional importa mais do que o número de parâmetros**.
Como próximos passos, queremos repetir os treinos com outras sementes e testar imagens de novas regiões.
Obrigado. Ficamos à disposição para perguntas.

---

## Quadro de consulta rápida: camadas, épocas e duração

| Modelo | Camadas ocultas / blocos | Parâmetros | Épocas executadas | Melhor checkpoint (época) | Tempo total | Média por época | F1 macro validação | F1 macro teste |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MLP-A-128 | 1 camada densa oculta (256 unidades) | 12.586.506 | 500 | 214 | 47 min 08 s | 5,46 s | 0,6387 | 0,6155 |
| MLP-B-128 | 3 camadas densas ocultas (256, 128, 64) | 12.626.314 | 500 | 253 | 49 min 20 s | 5,71 s | 0,6674 | 0,6652 |
| CNN-A-128 | 3 blocos convolucionais (32, 64, 128 filtros) | 95.210 | 500 | 495 | 75 min 28 s | 9,02 s | 0,9598 | 0,9620 |
| CNN-B-128 | 4 blocos convolucionais (32, 64, 128, 256 filtros) + cabeça densa de 128 | 424.042 | 500 | 428 | 85 min 42 s | 10,28 s | 0,9705 | 0,9649 |
| CNN-A-256 | 3 blocos convolucionais (32, 64, 128 filtros) | 95.210 | 500 | 408 | 221 min 46 s | 26,61 s | 0,9444 | 0,9426 |
| CNN-B-256 | 4 blocos convolucionais (32, 64, 128, 256 filtros) + cabeça densa de 128 | 424.042 | 500 | 313 | 249 min 49 s | 29,98 s | 0,9800 | 0,9763 |

Tempos são as durações acumuladas registradas para cada execução, incluindo validação e leitura/cache da primeira época; não incluem preparação/download do dataset. O lote foi 8 para todos os modelos e o hardware foi NVIDIA GeForce RTX 2050. Cada execução completou 500 épocas; “checkpoint” indica qual época foi guardada como melhor pelo F1 macro de validação. A configuração registra paciência 60, mas a parada antecipada ficou desativada no estudo E500.

### Como explicar a contagem de camadas

Quando alguém perguntar “quantas camadas?”, especifique o tipo de camada contada. A entrada e a camada final de classificação não entram na contagem de camadas ocultas abaixo. Batch Normalization, ReLU, Dropout, Flatten, MaxPooling e Global Average Pooling fazem parte da arquitetura, mas não são camadas ocultas de neurônios densos/convolucionais para esta contagem resumida.

- **MLP-A-128:** uma camada oculta Dense com 256 neurônios, seguida por normalização, ReLU e dropout. A camada final tem 10 saídas (uma por classe).
- **MLP-B-128:** três camadas ocultas Dense, com 256, 128 e 64 neurônios; camada final de 10 classes.
- **CNN-A (128 ou 256):** três blocos Conv2D, com 32, 64 e 128 filtros. Cada bloco faz convolução 3×3, Batch Normalization, ReLU e MaxPooling. Em seguida, Global Average Pooling, Dropout e camada final de 10 classes.
- **CNN-B (128 ou 256):** quatro blocos Conv2D, com 32, 64, 128 e 256 filtros; depois Global Average Pooling, uma camada oculta Dense de 128 unidades, Dropout e saída de 10 classes.

Assim, se a pergunta for especificamente sobre **camadas ocultas densas com neurônios**, CNN-A não tem Dense oculta; CNN-B tem uma. Se contar os **blocos convolucionais**, CNN-A tem três e CNN-B quatro. A resolução muda o tamanho das entradas e o custo de computação, mas não muda a quantidade de camadas nem o total de parâmetros dessas CNNs.

### Comparações que valem destacar oralmente

- **Mais profundidade no MLP:** ao passar de 1 camada oculta (MLP-A) para 3 (MLP-B), o F1 de validação subiu de 0,6387 para 0,6674 — ganho de 2,87 pontos percentuais — e o tempo mudou de 47,1 para 49,3 min. Ambos ficaram limitados por representarem cada pixel como posição isolada no vetor.
- **Mais um bloco na CNN a 128 px:** CNN-B-128 superou CNN-A-128 na validação (0,9705 contra 0,9598; +1,07 p.p.), com 4,46 vezes mais parâmetros (424.042 contra 95.210) e 13,9% mais tempo (85,7 contra 75,5 min).
- **Mais um bloco na CNN a 256 px:** CNN-B-256 superou CNN-A-256 (0,9800 contra 0,9444; +3,56 p.p.), com os mesmos 4,46 vezes mais parâmetros e 12,7% mais tempo (249,8 contra 221,8 min).
- **Dobrar a resolução das CNNs:** 256×256 tem quatro vezes mais posições de pixel que 128×128. O tempo por época ficou quase 3 vezes maior. O F1 da CNN-A caiu 1,54 p.p. (0,9598→0,9444), enquanto o da CNN-B aumentou 0,95 p.p. (0,9705→0,9800). Logo, resolução maior não garante melhoria: o efeito depende da arquitetura.
- **Variação entre teste e validação:** F1 de teste menos validação foi −2,32 p.p. no MLP-A, −0,22 p.p. no MLP-B, +0,22 p.p. na CNN-A-128, −0,56 p.p. na CNN-B-128, −0,18 p.p. na CNN-A-256 e −0,37 p.p. na CNN-B-256. São diferenças desta divisão única, não uma estimativa de variação entre sementes.
- **Custo total:** as seis execuções somaram aproximadamente **729 min 12,474 s (12 h 09 min 12,474 s)** de treinamento medido. CNN-B-256 foi a mais demorada (249 min 49 s); MLP-A-128 foi a mais rápida (47 min 08 s). A resolução de 256 px foi o principal fator de custo entre as CNNs.

### Fala explicada sobre épocas, checkpoints e custo

“Todos os seis modelos executaram exatamente 500 épocas; não paramos o treinamento antes do limite. Porém, o modelo que comparamos não é necessariamente o da época 500. A cada época medimos o F1 macro na validação e guardamos o melhor checkpoint. Por isso, por exemplo, a CNN-B-256 completou 500 épocas, mas seu checkpoint escolhido foi o da época 313; a CNN-A-128 teve o melhor checkpoint bem no fim, na época 495. Isso não significa que o treino teve só 313 ou 495 épocas: significa que o estado salvo naquela época foi o que melhor generalizou na validação. A duração total variou de 47 a 250 minutos por modelo porque as CNNs processam mais pixels e as entradas de 256×256 custam mais. Todos usaram lote 8 e a mesma GPU RTX 2050.”

---

# Material ampliado para estudo: todos os números e explicação dos slides 13–24

Esta parte serve como apoio de estudo e respostas a perguntas. Os resultados são do estudo E500, cujo CSV de experimentos é `resultados/estudos/e500/experimentos.csv`. Valores percentuais abaixo são proporções multiplicadas por 100; arredondamentos podem causar diferenças de 0,01 ponto.

## Números gerais do protocolo

- Dataset usado no projeto: 7.000 imagens RGB, 10 classes equilibradas, 700 por classe; resolução original 256×256.
- Partições: treino 4.901 imagens, validação 1.049, teste 1.050; semente 42 e grupos de imagens semelhantes mantidos na mesma partição.
- Pré-processamento: RGB, redimensionamento bilinear com antialias; MLP em 128×128; CNN em 128×128 ou 256×256; pixels normalizados por divisão por 255.
- Aumento de dados: espelhamento horizontal e vertical e rotação aleatória de 90°, somente durante treino.
- Treino: seis modelos iniciados do zero, lote 8, Adam, taxa de aprendizagem 0,001, perda sparse categorical cross-entropy, 500 épocas executadas, GPU NVIDIA GeForce RTX 2050. Semente 42.
- Paciência registrada: 60; parada antecipada desativada no E500. Todas as execuções atingiram o limite de 500 épocas. O melhor checkpoint é selecionado pelo F1 macro de validação.
- Soma exata das seis durações nos JSONs: 43.752,474 s = **729 min 12,474 s** (12 h 09 min 12,474 s; arredondada ao segundo mais próximo, 729 min 12 s). A soma das seis durações da tabela depois de arredondar cada uma ao segundo dá 729 min 13 s; a diferença de um segundo vem do arredondamento individual. O cronômetro inclui leitura/cache na primeira época e validação; exclui download e preparação das partições.

## Ficha técnica detalhada do treinamento E500

Esta ficha registra valores usados no código e nos metadados das seis execuções. Referências: configs/estudo_500.env, scripts/treinar.py, src/projeto3/models.py, src/projeto3/dataset.py e modelos/estudos/e500/<modelo>.json.

### Dados de entrada e pipeline

- Base: recorte do NWPU-RESISC45 com 7.000 imagens RGB de 256×256 pixels, 10 classes balanceadas (700 imagens por classe).
- Partições fixas: 4.901 treino, 1.049 validação e 1.050 teste. A semente 42 é usada na geração das partições. Imagens com SHA-256 idêntico e grupos detectados pelo dHash são mantidos juntos para reduzir vazamento entre partições.
- Leitura: TensorFlow decodifica cada arquivo como RGB com 3 canais. As imagens originais são mantidas intactas.
- Redimensionamento: interpolação bilinear (tf.image.resize) com antialias=True; MLP recebe 128×128; CNN recebe 128×128 ou 256×256. O redimensionamento parte sempre da imagem original de 256×256, não de uma versão previamente reduzida.
- Normalização: valores de pixel são limitados ao intervalo 0–255 e divididos por 255; entram na rede no intervalo [0,1].
- Aumento de dados (data augmentation): somente na partição de treino; flip horizontal aleatório, flip vertical aleatório e rotação aleatória de 0°, 90°, 180° ou 270°. Não são aplicados aumentos à validação nem ao teste.
- Embaralhamento e lote: treino é embaralhado com semente 42 e reembaralhado a cada época; lote (batch size) 8 para todas as resoluções e arquiteturas. Com 4.901 exemplos, isso corresponde a 613 lotes por época (o último lote tem menos de 8). Em 500 épocas, são aproximadamente 306.500 atualizações do otimizador por modelo.
- Pipeline de dados: decodificação paralela (AUTOTUNE), cache dos originais decodificados em uint8 (aproximadamente 1 GB para treino), redimensionamento/aumento, batch(8) e prefetch(AUTOTUNE). A validação tem 132 lotes por avaliação de época.
- Separação do teste: o teste não participa do gradiente, do cálculo do melhor checkpoint nem da escolha da arquitetura no E500. O histórico registra leituras do teste em etapas anteriores; por isso o resultado é apresentado como descritivo, não como avaliação completamente intocada.

### Arquiteturas implementadas

Todas recebem uma imagem RGB e terminam em Dense(10, activation=softmax), uma saída para cada classe. Os pesos começam do zero; não foi usado modelo pré-treinado, transferência de aprendizado ou pesos importados.

- MLP-A-128: entrada 128×128×3 → Flatten (49.152 valores) → Dense(256, use_bias=False) → BatchNormalization(momentum=0.9) → ReLU → Dropout(0.3) → camada final Dense de 10 saídas softmax. Tem 1 camada densa oculta e 12.586.506 parâmetros.
- MLP-B-128: entrada → Flatten → três blocos densos: 256, 128 e 64 unidades; em cada bloco: Dense sem bias → Batch Normalization com momentum 0,9 → ReLU → Dropout 0,3 → camada final Dense de 10 saídas softmax. Tem 3 camadas densas ocultas e 12.626.314 parâmetros.
- CNN-A-128 e CNN-A-256: entrada na resolução correspondente → três blocos Conv2D com 32, 64 e 128 filtros, kernel 3×3, padding=same e sem bias; cada bloco é seguido por Batch Normalization (momentum 0,9), ReLU e MaxPooling2D 2×2 → GlobalAveragePooling2D → Dropout(0.3) → saída softmax de 10 classes. São 3 blocos convolucionais, nenhuma Dense oculta e 95.210 parâmetros em qualquer resolução.
- CNN-B-128 e CNN-B-256: mesma sequência da CNN-A, acrescida de um quarto bloco Conv2D com 256 filtros; depois de GlobalAveragePooling2D, usa uma Dense oculta de 128 unidades com ReLU, Dropout 0,3 e saída softmax de 10 classes. São 4 blocos convolucionais, 1 Dense oculta e 424.042 parâmetros.
- Contagem das camadas: “camadas ocultas” pode significar coisas diferentes. Para os MLPs, são 1 ou 3 camadas Dense ocultas. Para CNN-A/B, a comparação principal é 3 ou 4 blocos convolucionais; além disso, CNN-B possui 1 Dense oculta e CNN-A não possui. Batch Normalization, ativações, pooling, Flatten e Dropout fazem parte da arquitetura, mas não são contados como neurônios ocultos Dense neste resumo.
- Resolução: mudar CNN de 128 para 256 pixels muda custo e informação espacial na entrada, mas não muda filtros, blocos ou número de parâmetros. Cada dimensão dobra; portanto, há quatro vezes mais posições espaciais.

### Otimização, avaliação e salvamento

- Inicialização: cada configuração foi treinada desde pesos aleatórios novos. tf.keras.utils.set_random_seed(42) define sementes de Python/NumPy/TensorFlow usadas pelo processo; a configuração não ativa kernels determinísticos, então isso não garante igualdade bit a bit entre máquinas.
- Otimizador: Adam, taxa de aprendizagem 0,001 (1e-3). Os outros parâmetros usam padrões do Keras: beta₁ 0,9, beta₂ 0,999, epsilon 1e-7; não foi configurado scheduler nem redução automática da taxa.
- Função de perda: sparse_categorical_crossentropy, apropriada porque cada exemplo tem um único rótulo inteiro entre 10 classes. Métrica compilada: acurácia.
- Métrica de seleção: ao fim de cada época, previsões na validação são convertidas em classe pelo maior score softmax e o F1 macro é recalculado com scikit-learn (average=macro, zero_division=0). A média macro dá peso igual às 10 classes.
- Épocas e paciência: limite 500 em MAX_EPOCHS; PATIENCE=60 consta no arquivo de configuração, mas o executor E500 usa --todas-epocas, que desliga a parada antecipada. Os seis modelos completaram 500 épocas; a paciência não interrompeu nenhum.
- Checkpoint: sempre que o F1 macro de validação supera o melhor valor anterior, o estado dos pesos é salvo. O checkpoint para análise é o melhor pela validação, não necessariamente a época 500. As épocas escolhidas foram 214, 253, 495, 428, 408 e 313, respectivamente para MLP-A-128, MLP-B-128, CNN-A-128, CNN-B-128, CNN-A-256 e CNN-B-256.
- Histórico e retomada: CSVLogger registra perda/acurácia por época; o callback registra F1 macro. No E500, ao fim de cada época também se salva o estado completo (pesos e estado do Adam) e JSON, permitindo retomar uma interrupção sem reiniciar o otimizador. O melhor checkpoint para inferência é salvo separadamente.
- Uso de GPU: o script configura set_memory_growth na GPU TensorFlow disponível, permitindo que a alocação cresça conforme necessário em vez de reservar a memória toda no início.
- Não houve EarlyStopping ativo, scheduler de taxa de aprendizagem, weight decay, pesos de classe, mixup, recorte aleatório, transferência de aprendizado ou aumento aplicado à validação/teste.

### Ambiente de software e hardware do estudo

- Python 3.12.16.
- tensorflow[and-cuda] 2.21.0; Keras 3.15.1.
- Bibliotecas registradas: NumPy 2.5.5; scikit-learn 1.9.1; Pillow 12.3.0.
- GPU: NVIDIA GeForce RTX 2050. CPU: Intel Core i5-12450H de 12ª geração, 12 processadores lógicos. Sistema: Linux x86_64 (Arch Linux, kernel 7.2.11 registrado no treino).
- Duração medida com time.perf_counter em volta de model.fit, somada entre segmentos se houvesse retomada; inclui cache/leitura inicial da época e inferência de validação para calcular F1; não inclui download do dataset nem criação das partições. A tabela usa as durações individuais dos JSONs.

## Tabela completa dos seis modelos

| Modelo | Camadas ocultas / blocos | Parâmetros | MB | Épocas | Melhor época | Tempo total | s/época | Val. acurácia | Val. precisão macro | Val. recall macro | Val. F1 macro | Teste acurácia | Teste precisão macro | Teste recall macro | Teste F1 macro |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP-A-128 | 1 Dense oculta, 256 neurônios | 12.586.506 | 48,04 | 500 | 214 | 47 min 08 s | 5,46 | 64,25% | 64,11% | 64,23% | 63,87% | 62,86% | 62,08% | 62,86% | 61,55% |
| MLP-B-128 | 3 Dense ocultas, 256–128–64 | 12.626.314 | 48,22 | 500 | 253 | 49 min 20 s | 5,71 | 67,40% | 67,06% | 67,38% | 66,74% | 67,52% | 66,67% | 67,52% | 66,52% |
| CNN-A-128 | 3 blocos conv. (32–64–128 filtros), sem Dense oculta | 95.210 | 0,42 | 500 | 495 | 75 min 28 s | 9,02 | 96,00% | 96,05% | 95,99% | 95,98% | 96,19% | 96,31% | 96,19% | 96,20% |
| CNN-B-128 | 4 blocos conv. (32–64–128–256) + Dense 128 | 424.042 | 1,69 | 500 | 428 | 85 min 42 s | 10,28 | 97,04% | 97,10% | 97,04% | 97,05% | 96,48% | 96,62% | 96,48% | 96,49% |
| CNN-A-256 | 3 blocos conv. (32–64–128 filtros), sem Dense oculta | 95.210 | 0,42 | 500 | 408 | 221 min 46 s | 26,61 | 94,47% | 94,50% | 94,46% | 94,44% | 94,29% | 94,40% | 94,29% | 94,26% |
| CNN-B-256 | 4 blocos conv. (32–64–128–256) + Dense 128 | 424.042 | 1,69 | 500 | 313 | 249 min 49 s | 29,98 | 98,00% | 98,04% | 97,99% | 98,00% | 97,62% | 97,65% | 97,62% | 97,63% |

**Como interpretar:** acurácia é a fração total de imagens classificadas corretamente. Precisão macro calcula a precisão por classe e tira a média simples; recall macro faz o mesmo para a sensibilidade; F1 macro tira a média simples do F1 por classe. Como há o mesmo suporte (105 exemplos por classe no teste), a média macro permite comparar classes sem uma classe mais numerosa dominar. O F1 não é a média aritmética da precisão macro e do recall macro: primeiro calcula-se F1 por classe e depois a média.

## Comparações quantitativas adicionais

- MLP-B versus MLP-A: +2,87 pontos percentuais de F1 na validação e +4,97 no teste; demorou 2 min 13 s a mais. Ambas têm aproximadamente 12,6 milhões de parâmetros e desempenho fraco para imagens, pois Flatten remove a organização espacial explícita.
- CNN-B versus CNN-A em 128 px: +1,07 p.p. de F1 na validação e +0,29 p.p. no teste; acrescenta um bloco e uma camada densa, passa de 95.210 para 424.042 parâmetros e demora 10 min 14 s a mais.
- CNN-B versus CNN-A em 256 px: +3,56 p.p. na validação e +3,37 p.p. no teste; mesmo aumento de parâmetros; demora 28 min 03 s a mais.
- Resolução 128→256 na CNN-A: F1 de validação cai 1,54 p.p., F1 teste cai 1,94 p.p.; tempo total aumenta 146 min 18 s e o tempo por época quase triplica.
- Resolução 128→256 na CNN-B: F1 de validação sobe 0,95 p.p., F1 teste sobe 1,14 p.p.; tempo total aumenta 164 min 07 s e por época quase triplica.
- Maior ganho de generalização nesta tabela: CNN-B-256, F1 macro 98,00% na validação e 97,63% no teste, 1.025 acertos em 1.050 imagens.
- Diferença de F1 teste menos validação: MLP-A −2,32 p.p.; MLP-B −0,22; CNN-A-128 +0,22; CNN-B-128 −0,56; CNN-A-256 −0,18; CNN-B-256 −0,37. Uma diferença positiva numa execução não prova que teste é “mais fácil”; pode decorrer da amostra e da variabilidade da partição.

## Slides 13–24: explicação detalhada para falar e entender

### Slide 13 · Curvas de perda · CNN-A/B 256 px

**O que aparece:** dois painéis, um para cada arquitetura. Eixo horizontal é época (1–500); eixo vertical é cross-entropy, uma medida do erro da distribuição de probabilidades do modelo. Azul é perda de treino, laranja perda de validação; vertical pontilhada vermelha marca o checkpoint selecionado por F1 de validação.

**O que dizer:** “As CNNs de 256 pixels aprendem rapidamente no começo, e a perda de treino continua baixa. Mais adiante, a validação oscila. Na CNN-A-256 aparecem picos fortes; na CNN-B-256 a perda de validação aumenta depois do checkpoint da época 313. Isso explica por que não adotamos automaticamente a época 500: selecionamos o estado com melhor F1 macro na validação.”

**Como interpretar com cuidado:** perda e F1 medem coisas relacionadas, mas diferentes. Cross-entropy penaliza probabilidades mal atribuídas; F1 avalia decisões de classe após escolher a classe prevista. Portanto uma curva de perda mais alta não se traduz exatamente na mesma variação de F1. A CNN-B-256 teve melhor F1 na época 313 e mesmo assim completou todas as 500 épocas.

**Transição:** “Com as curvas entendidas, vamos comparar os seis modelos na validação.”

### Slide 14 · Validação · seis arquiteturas

**O que aparece:** tabela com parâmetros, F1 e acurácia de validação, época do checkpoint e duração. A validação tem 1.049 imagens. O F1 macro escolhe o modelo porque pondera igualmente as dez classes.

**Números:** MLP-A 0,6387; MLP-B 0,6674; CNN-A-128 0,9598; CNN-B-128 0,9705; CNN-A-256 0,9444; CNN-B-256 0,9800. CNN-B-256 foi selecionada antes do teste, pelo maior F1 de validação. Checkpoint: época 313. Acurácia de validação: 98,00%. Tempo: 249 min 49 s.

**O que dizer:** “A diferença entre as famílias é grande: os MLPs ficam abaixo de 0,67 de F1; todas as CNNs passam de 0,94. A CNN-B-256 lidera na validação. Ela tem 424 mil parâmetros, menos que os 12,6 milhões das MLPs, embora seu custo por época seja alto por processar imagens maiores.”

**Nota:** a tabela de comparação precisa manter junto modelo e resolução. Os nomes “A” e “B” são variantes, não notas de qualidade.

**Transição:** “Agora vamos ver o que as 500 épocas mudaram em relação ao treino inicial de 12 épocas.”

### Slide 15 · Comparação 12 × 500 épocas

**O que aparece:** comparação do F1 macro de validação do protocolo inicial de 12 épocas com o E500, além do desempenho em relação ao tempo. São execuções separadas, não uma continuação controlada do mesmo treinamento.

**O que dizer:** “Aumentar o limite de épocas permitiu que as CNNs aprendessem muito além do treino inicial. O gráfico de tempo mostra o custo: mais épocas e resolução maior exigem mais computação. O MLP não melhora na mesma escala, então só acrescentar épocas não resolve a limitação de arquitetura.”

**Cuidado:** a comparação é de validação e de execuções independentes; pode haver diferenças de estado inicial e protocolo documentadas. Não diga que a mesma rede simplesmente continuou de 12 para 500, a menos que o registro daquela comparação confirme isso.

**Transição:** “Uma parte importante do custo vem da resolução de entrada.”

### Slide 16 · Impacto da resolução

256×256 tem 65.536 posições espaciais e 128×128 tem 16.384, quatro vezes menos. Os tempos médios medidos foram CNN-A: 9,02 s/época em 128 e 26,61 s em 256; CNN-B: 10,28 e 29,98 s. A resolução maior quase triplicou o tempo por época.

O efeito de qualidade não foi uniforme: CNN-A perdeu 1,54 p.p. de F1 na validação (95,98%→94,44%); CNN-B ganhou 0,95 p.p. (97,05%→98,00%). No teste, as variações foram −1,94 e +1,14 p.p., respectivamente.

**Fala:** “Mais pixels não significam automaticamente melhor resultado. A resolução maior ajudou a variante B, mas prejudicou a A nesta execução; e o custo aumentou bastante. Isso é evidência para essas configurações e sementes, não uma regra universal.”

**Transição:** “Após selecionar CNN-B-256 pela validação, medimos o desempenho no teste.”

### Slide 17 · Resultados no teste · E500

O conjunto de teste tem 1.050 imagens, 105 por classe. Ele serve para estimar desempenho final em amostras não usadas no gradiente nem para escolher checkpoints. No E500, CNN-B-256 obteve acurácia 97,62%, precisão macro 97,65%, recall macro 97,62%, F1 macro 97,63%: 1.025 acertos e 25 erros. Os valores diferem um pouco da validação (F1 98,00%).

**Fala:** “A CNN-B-256 manteve desempenho alto no teste. Os 25 erros são 2,38% das imagens. A diferença entre validação e teste é pequena nesta divisão, mas não prova desempenho em qualquer região, sensor ou distribuição.”

**Ressalva essencial:** o registro informa que esta foi a terceira leitura do conjunto de teste no projeto. Apesar de o E500 registrar hashes dos checkpoints e de a escolha do modelo principal estar baseada em validação, leituras anteriores do teste podem influenciar decisões humanas. Apresente esses resultados como avaliação exploratória/descritiva e diga isso com transparência.

**Transição:** “A média geral esconde diferenças entre categorias; vamos observar o F1 por classe.”

### Slide 18 · F1 por classe · CNN-B-256

F1 de teste por classe e suporte 105 em cada uma: aeroporto 95,24%; praia 99,05%; agrícola circular 100%; residencial densa 99,52%; deserto 94,69%; floresta 99,53%; porto 99,52%; montanha 94,44%; rio 96,19%; tanques 98,08%.

**Fala:** “Agrícola circular foi classificada sem erros. Deserto e montanha são as categorias com F1 menor, seguidas de aeroporto. Isso é compatível com semelhanças visuais de relevo, textura e padrões de construção em imagens aéreas.”

**Nota de interpretação:** F1 por classe resume precisão e recall daquela classe; não é porcentagem simples de acerto. Para taxa de acerto da classe, olhe recall: por exemplo, deserto tem recall 93,33%, isto é, 98 de 105 desertos reais foram identificados como deserto.

**Transição:** “A próxima página contabiliza os 25 erros por classe verdadeira.”

### Slide 19 · 25 erros no teste

A matriz de confusão dá erros por classe verdadeira. Contagem: aeroporto 5; praia 1; agrícola circular 0; residencial densa 1; deserto 7; floresta 0; porto 1; montanha 3; rio 4; tanques 3. Total = 25.

**Fala:** “Deserto teve sete erros, aeroporto cinco, rio quatro, montanha três e tanques três. Praia, residencial densa e porto tiveram um erro cada. Não houve erro em agrícola circular nem floresta.”

Explique que os erros são contados na linha da classe real, não pela classe prevista; isto evita confundir “quantos desertos foram errados” com “quantas imagens foram classificadas como deserto”.

**Transição:** “Vamos ver para quais classes as imagens foram confundidas.”

### Slide 20 · Matriz de confusão

Linhas são classes reais; colunas são previsões. A diagonal principal são acertos. Na versão normalizada, cada linha é dividida pelo número de exemplos reais naquela classe, que aqui é 105.

Confusões mais frequentes na matriz: **deserto→montanha: 5**, **aeroporto→rio: 3**, **aeroporto→montanha: 2**, **deserto→aeroporto: 2**, **montanha→deserto: 3**, **tanques→aeroporto: 3**. Há ainda erros isolados praia→montanha, residencial densa→montanha, porto→rio, rio→praia, rio→deserto, rio→floresta e rio→tanques.

**Fala:** “A confusão mais clara é deserto e montanha nos dois sentidos, oito casos somados. Aeroporto também se confunde com rio e montanha; tanques se confundem com aeroporto. A vista aérea pode tornar formas, texturas e infraestrutura parecidas, mas não podemos afirmar a causa visual de cada erro sem examinar a imagem individual.”

**Transição:** “A página seguinte mostra exemplos concretos e a confiança do modelo.”

### Slide 21 · Exemplos de erros · parte 1/2

O slide apresenta três casos ampliados, cada um com classe real, classe prevista e maior score softmax. São os três primeiros dentre os seis erros selecionados por confiança: deserto→montanha (100%), deserto→montanha (99,39%) e montanha→deserto (97,97%).

**Como explicar:** “Aqui estão três previsões incorretas em que a rede atribuiu score alto à classe errada. Os dois primeiros casos são desertos previstos como montanhas; o terceiro é uma montanha prevista como deserto. A proximidade visual de texturas e formas de relevo pode ser uma explicação possível, mas não foi medida como causa no experimento.”

Softmax normaliza os escores das classes, mas não calibramos a confiança. Portanto, 100% no gráfico quer dizer que a maior saída softmax daquele exemplo foi 1,00, e não que a probabilidade empírica de acerto seja 100%.

### Slide 22 · Exemplos de erros · parte 2/2

O segundo slide reúne os três erros restantes: deserto→montanha (96,77%), montanha→deserto (96,53%) e tanques→aeroporto (94,42%).

**Como explicar:** “Os dois primeiros repetem a troca deserto/montanha. O terceiro mostra uma cena de tanques classificada como aeroporto. Podemos levantar a hipótese de que alguns padrões espaciais se parecem, mas estes exemplos isolados não demonstram o mecanismo interno que levou ao erro.”

A conclusão metodológica permanece: scores softmax altos não garantem acerto; a confiança não foi calibrada. O slide anterior mostra os outros três casos.

### Slide 23 · Limitações

Explique uma por uma:
1. Uma execução por configuração: sem múltiplas sementes, não sabemos a variabilidade do F1.
2. Uma partição de teste da mesma base: não prova generalização para outra região geográfica, data ou sensor.
3. Redimensionamento não simula aquisição real em outra resolução nem seus artefatos.
4. SHA-256/dHash encontra duplicatas exatas ou próximas, mas sobreposição parcial/cenas correlacionadas ainda pode escapar.
5. O conjunto de teste já foi consultado em etapas anteriores do projeto; o registro do E500 é a terceira leitura. Isso reduz o caráter de teste intocado, pois decisões humanas podem ter sido influenciadas por consultas passadas.

**Fala:** “O desempenho é forte neste conjunto, mas a estimativa ainda é condicionada a uma execução e a esta distribuição. O próximo passo robusto seria repetir com sementes diferentes e avaliar uma coleção externa sem consultá-la durante o desenvolvimento.”

**Transição:** “Com essas ressalvas, fechamos com o que os resultados sustentam.”

### Slide 24 · Conclusões

Números de referência: CNN-B-256, F1 validação 98,00%, F1 teste 97,63%, 1.025/1.050 acertos, checkpoint época 313, 500 épocas executadas, 249 min 49 s, 424.042 parâmetros. Melhor MLP no teste: MLP-B-128, F1 66,52%. Diferença de F1 teste: 31,11 pontos percentuais.

**Fala:** “Neste recorte e protocolo, as CNNs aprenderam melhor as estruturas espaciais que os MLPs. A CNN-B-256 foi a melhor, com F1 de teste 97,63%. Essa qualidade teve custo: cerca de quatro horas e dez minutos e resolução quatro vezes maior em pixels que 128×128. Concluímos para este experimento, sem afirmar que o mesmo resultado se transfere automaticamente para novas regiões.”

**Próximos passos:** repetir todas as configurações com várias sementes; avaliar em outra região/sensor; estudar calibração de confiança; e auditar sobreposições ou correlações geográficas entre cenas.


### Slide 25 · Apêndice técnico — mecanismos do treinamento

Este slide resume os mecanismos efetivamente usados no E500 e diferencia o checkpoint de parada antecipada.

**Aumento de dados:** durante o treino, aplicamos espelhamento horizontal, espelhamento vertical e rotação aleatória de 0°, 90°, 180° ou 270°. O pipeline proíbe o aumento na validação e no teste.

**Batch Normalization:** presente após as camadas Dense dos MLPs e após cada bloco Conv2D das CNNs. O momentum configurado é 0,9; ela atualiza médias e variâncias das ativações e também possui parâmetros treináveis de escala e deslocamento.

**Dropout:** taxa 0,30. Nos MLPs, aparece após cada bloco oculto; nas CNNs, após GlobalAveragePooling2D e a camada densa oculta da variante B. Durante o treino, algumas ativações são zeradas aleatoriamente para reduzir coadaptação.

**GlobalAveragePooling2D:** usado nas CNNs para calcular a média espacial de cada mapa de características antes da cabeça classificadora. Isso evita a enorme camada Flatten e deixa o número de parâmetros da cabeça igual para entradas 128×128 e 256×256.

**Adam:** otimizador usado nas seis redes, com taxa de aprendizagem 0,001. A função de perda é sparse categorical cross-entropy, adequada aos rótulos inteiros das dez classes.

**Checkpoint do melhor modelo:** ao final de cada época, calculamos F1 macro na validação. Quando o F1 supera o melhor valor anterior daquele modelo, salvamos seus pesos. Entre os seis checkpoints, a CNN-B-256 teve o maior F1 de validação (0,9800, época 313); essa foi a escolha global antes da avaliação no teste.

**Early stopping:** não foi ativado no E500. A paciência registrada foi de 60 épocas, mas a configuração executou o limite fixo: os seis modelos completaram 500 épocas. A paciência não interrompeu o treinamento; o checkpoint serviu para selecionar os pesos usados na avaliação.

**Fala sugerida:** “Regularização e seleção são coisas diferentes aqui. Dropout e Batch Normalization fizeram parte das redes. A parada antecipada ficou desligada para garantir as 500 épocas; ainda assim, guardamos o melhor checkpoint por F1 de validação. GlobalAveragePooling2D é uma escolha estrutural das CNNs, e Adam foi o otimizador das seis arquiteturas.”

### Imagens de tanques confundidas com aeroportos

Na partição de teste, a CNN-B-256 errou 3 das 105 imagens reais da classe tanques; as três foram previstas como aeroporto. A prancha abaixo mostra os exemplos e as pontuações softmax (92,04%, 58,89% e 94,42%). Pontuação alta não é probabilidade calibrada. O experimento registra a confusão observada, mas não prova por si só que uma característica visual específica a causou.

![Três imagens de tanques classificadas como aeroporto pela CNN-B-256 no conjunto de teste](../../resultados/estudos/e500/figuras/erros_tanques_cnn_b_256.png)
