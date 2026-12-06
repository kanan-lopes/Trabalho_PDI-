# Detecção de imagens geradas por IA — ResNet18 × Qwen2.5-VL

**Trabalho de Processamento Digital de Imagens · UFOP**

Este projeto investiga a detecção de imagens geradas por inteligência artificial e a **robustez dos classificadores à compressão JPEG e ao desfoque gaussiano**. Comparamos duas abordagens:

- **ResNet18 (CNN):** rede convolucional inicializada com pesos do ImageNet e ajustada para distinguir fotografias reais (`REAL`) de imagens sintéticas (`FAKE`).
- **Qwen2.5-VL-3B-Instruct (VLM):** modelo de visão-linguagem avaliado em regime *zero-shot*, sem treinamento adicional para a tarefa, com instrução fixa para responder `REAL` ou `FAKE`.

O estudo utiliza uma amostra do **[GenImage](https://github.com/GenImage-Dataset/GenImage)**, com imagens dos subconjuntos **Stable Diffusion V1.4** e **Midjourney**. Foram realizados um experimento piloto e um **experimento ampliado concluído**. Os resultados abaixo se referem ao experimento ampliado; **não é necessário treinar modelos ou executar inferências para consultar a demonstração e as análises salvas**.

## Estado do projeto

| Etapa | Situação |
| --- | --- |
| Preparação e validação do GenImage | Concluída |
| Experimento piloto | Concluído |
| Treinamento ampliado da ResNet18 | Concluído — 5 épocas, checkpoint selecionado na época 2 |
| Avaliação ampliada da ResNet18 e do Qwen | Concluída — 1.152 inferências por modelo |
| Relatórios e comparação dos modelos | Concluídos |
| Notebook de execução e análise | Organizado em `PDI_Execucao_VLM.ipynb` |
| Demonstração de resultados registrados | Disponível em `demo_resultados.py` |

**Total do experimento ampliado: 2.304 inferências, sem erros de processamento nem respostas inválidas.** O treinamento da CNN foi feito localmente; as avaliações comparativas foram executadas no Google Colab com GPU Tesla T4.

## Resultados principais

### Imagens originais

Cada subconjunto de teste possui **128 imagens**, sendo 64 reais e 64 geradas por IA.

| Subconjunto de teste | Modelo | Acurácia | Precisão FAKE | Recall FAKE | F1 FAKE |
| --- | --- | ---: | ---: | ---: | ---: |
| Stable Diffusion V1.4 | **ResNet18** | **76,56%** | 79,31% | 71,88% | **75,41%** |
| Stable Diffusion V1.4 | Qwen2.5-VL | 60,16% | 88,24% | 23,44% | 37,04% |
| Midjourney | **ResNet18** | **66,41%** | 71,43% | 54,69% | **61,95%** |
| Midjourney | Qwen2.5-VL | 57,81% | 72,73% | 25,00% | 37,21% |

### Robustez e custo computacional

- No Stable Diffusion V1.4, com **desfoque gaussiano de 3,0 px**, a ResNet18 obteve **78,13%** de acurácia; o Qwen, **46,09%**.
- Nas imagens originais do mesmo subconjunto, o tempo médio de inferência medido foi de aproximadamente **4,40 ms** para a ResNet18 e **1.905 ms** para o Qwen, no ambiente de avaliação registrado.
- A ResNet18 apresentou maior acurácia e F1-score nos dois subconjuntos avaliados. O VLM apresentou **baixa sensibilidade à classe FAKE** neste protocolo.

**Interpretação:** esses resultados descrevem **esta amostra e esta configuração experimental**. Não demonstram superioridade geral de CNNs sobre VLMs: a ResNet18 foi ajustada com exemplos rotulados, enquanto o Qwen operou em *zero-shot*. Os tempos registrados não incluem necessariamente todo o processamento de uma aplicação ponta a ponta. Como o cálculo adicional de escores do VLM foi desativado (`vlm.scores: false`), a ROC-AUC do Qwen não foi calculada.

Os resultados completos, incluindo JPEG nas qualidades **95, 75, 50 e 30**, desfoque de **0,5, 1,5 e 3,0 px**, matrizes de confusão, divergências e intervalos de confiança, estão nos relatórios e no notebook.

## Início rápido: demonstração sem GPU

A maneira mais simples de mostrar o trabalho ao grupo ou ao professor é executar a **demonstração das predições já registradas**. Ela não baixa pesos, não treina modelos e **não classifica novas imagens**.

São necessários:

1. `demo_resultados.py`, na raiz do repositório;
2. `resultados_ampliado.zip`, também na raiz, ou a pasta de resultados extraída.

> O arquivo `resultados_ampliado.zip` contém os relatórios e as predições registrados. **Não confundir** com `ampliado_colab.zip`, usado para transportar imagens e checkpoint ao Colab. Se o ZIP de resultados não estiver no repositório, obtenha-o na pasta compartilhada do projeto.

No terminal do VS Code (PowerShell), com o Python disponível:

```powershell
python -m pip install gradio==5.49.1 pandas Pillow
python demo_resultados.py --check --data resultados_ampliado.zip
python demo_resultados.py --data resultados_ampliado.zip
```

Abra **http://127.0.0.1:7860** no navegador.

A interface permite escolher o subconjunto, a condição de avaliação e o ID de uma imagem de teste; consultar a **predição já salva de cada modelo**; visualizar métricas e examinar painéis qualitativos. As condições degradadas foram avaliadas somente no subconjunto Stable Diffusion V1.4, conforme o protocolo experimental.

## Notebook e relatórios

- **`PDI_Execucao_VLM.ipynb`** — registro do trabalho no Google Colab, com preparação do ambiente, execução do piloto e do experimento ampliado e células finais de análise. **Não use “Executar tudo”** apenas para consultar gráficos, pois algumas células acionam treinamento ou inferências. Execute somente as células de análise, apontando para os resultados já salvos.
- **`resultados_ampliado.zip`** — saída completa da execução ampliada, incluindo o banco SQLite, metadados, CSVs, figuras e exemplos.
- **`data/manifests/ampliado.csv`** — manifesto com as 576 imagens selecionadas, IDs, classes, divisões e hashes; as imagens em si não são necessárias para visualizar a análise ou a demonstração de resultados.

Principais arquivos dentro do ZIP de resultados:

| Caminho | Conteúdo |
| --- | --- |
| `run.json` | Configuração, ambiente, versões, revisões e estados de execução |
| `run.sqlite3` | Registro das predições, usado para retomada e auditoria |
| `csv/summary.csv` | Acurácia, precisão, recall, F1, ROC-AUC quando disponível e intervalos |
| `csv/predictions.csv` | Predições individuais por modelo, imagem e condição |
| `csv/comparison.csv` | Comparação pareada entre CNN e VLM |
| `csv/paired_disagreements.csv` | Casos em que os modelos discordaram |
| `csv/timings.csv` | Medidas de tempo e custo computacional |
| `figures/` | Gráficos de resultados e robustez |
| `examples/` | Exemplos qualitativos com imagens originais e degradadas |

## Protocolo experimental

### Composição da amostra ampliada

| Subconjunto | REAL | FAKE | Total |
| --- | ---: | ---: | ---: |
| Treinamento — Stable Diffusion V1.4 | 128 | 128 | 256 |
| Validação interna — Stable Diffusion V1.4 | 32 | 32 | 64 |
| Teste — Stable Diffusion V1.4 | 64 | 64 | 128 |
| Teste — Midjourney | 64 | 64 | 128 |
| **Total** | **288** | **288** | **576** |

A CNN foi treinada apenas com o subconjunto de treinamento de Stable Diffusion V1.4. O Midjourney ficou reservado para a avaliação de generalização.

- **Protocolo A:** classificar imagens originais do Stable Diffusion V1.4.
- **Protocolo B:** testar generalização em imagens originais do Midjourney.
- **Protocolo C:** repetir o teste de Stable Diffusion V1.4 com quatro níveis de JPEG e três níveis de desfoque. Cada degradação parte da imagem original.

Foram usadas **256 imagens de teste distintas**; a aplicação das degradações gerou **1.152 condições avaliadas por modelo**. A semente de seleção foi 42 e o manifesto aplica verificações de duplicação exata e perceptual. A ResNet18 recebeu cinco épocas de ajuste com seleção do melhor checkpoint pela perda de validação. O Qwen utilizou resposta textual determinística (`REAL`/`FAKE`) e não recebeu ajuste fino.

O método e suas limitações são detalhados em [docs/methodology.md](docs/methodology.md). O arquivo [docs/experiments.md](docs/experiments.md) documenta a definição original dos protocolos; para **os números efetivamente obtidos**, consulte o ZIP de resultados ampliados e o notebook.

## Estrutura do repositório

```text
Trabalho_PDI-/
├── app.py                           # Inferência ao vivo (exige modelos e dados)
├── demo_resultados.py               # Demonstração offline dos resultados gravados
├── PDI_Execucao_VLM.ipynb           # Execução e análise no Colab
├── resultados_ampliado.zip          # Relatório compactado, se disponibilizado
├── configs/
│   ├── ampliado.yaml                # Perfil do experimento ampliado
│   ├── default.yaml
│   └── pilot.yaml
├── data/
│   └── manifests/ampliado.csv       # Manifesto (se versionado explicitamente)
├── pdi/                             # Implementação dos detectores e métricas
├── scripts/                         # Download, preparo, treino, avaliação e relatórios
├── docs/                            # Metodologia, referências e documentação
├── tests/                           # Testes automatizados
└── requirements.txt
```

**Dados brutos, pesos dos modelos, caches e ambientes virtuais não são necessários para a demonstração offline** e não devem ser adicionados indiscriminadamente ao Git. No `.gitignore` original, as pastas `data/`, `results/` e `checkpoints/` são ignoradas; para versionar apenas `data/manifests/ampliado.csv`, use `git add -f data/manifests/ampliado.csv`.

## Reprodução opcional dos experimentos

O projeto inclui os scripts para reexecutar a pesquisa, mas **essa etapa já foi concluída** e não é necessária para consultar os resultados publicados. Uma reprodução exige obter a amostra local, o checkpoint da CNN e os pesos oficiais do Qwen, além de dependências compatíveis e GPU com memória suficiente para o VLM.

A configuração ampliada utiliza `data/raw/genimage_ampliado/`, `data/manifests/ampliado.csv` e `checkpoints/resnet18_ampliado.pt`. A preparação da amostra foi feita com `scripts/download_genimage_ampliado.py` e `scripts/prepare_data.py`; o arquivo `scripts/empacotar_ampliado.py` foi utilizado para transportar os dados ao Colab.

Para quem pretende reproduzir todo o fluxo, os pontos de entrada são:

```bash
python scripts/prepare_data.py --config configs/ampliado.yaml
python scripts/train_cnn.py --config configs/ampliado.yaml
python scripts/run_experiments.py --config configs/ampliado.yaml --model cnn
python scripts/run_experiments.py --config configs/ampliado.yaml --model vlm
python scripts/generate_report.py --config configs/ampliado.yaml
```

**Atenção:** os comandos acima podem modificar resultados, treinar novamente a CNN e realizar novas inferências. Não os execute para apenas abrir o notebook ou a demonstração. A execução efetiva no Colab utilizou configuração própria (`ampliado_colab.yaml`) e saída `results/ampliado_colab`.

A interface original de **inferência ao vivo** continua disponível em `app.py`, mas, diferentemente de `demo_resultados.py`, exige os pesos dos detectores e ambiente adequado:

```bash
python app.py --config configs/ampliado.yaml
```

## Limitações e uso responsável

- Amostra restrita a dois subconjuntos do GenImage e a 576 imagens; o estudo não mede desempenho em todos os geradores ou imagens da internet.
- O treinamento supervisionado da CNN e a avaliação *zero-shot* do VLM são regimes diferentes; as conclusões não devem ser generalizadas a todas as CNNs e VLMs.
- Não houve controle de categorias semânticas equivalentes entre as classes, e a filtragem perceptual não elimina todas as possíveis semelhanças ou contaminações.
- O experimento ampliado reaproveitou parte das imagens do piloto; portanto, não constitui teste inteiramente independente das análises exploratórias anteriores.
- A demonstração não determina a autenticidade de imagens externas: apenas apresenta as **predições efetivamente registradas** para os exemplos avaliados. A classe `REAL` ou `FAKE` vem do conjunto de dados.
- Não foram executados testes científicos com a variante opcional **SmolVLM**; sua presença no código não deve ser confundida com um resultado experimental.

As imagens e seus derivados estão sujeitos aos termos do [GenImage](https://github.com/GenImage-Dataset/GenImage) e das fontes originais. Verifique permissões antes de redistribuir publicamente ZIPs que incluam imagens ou painéis ilustrativos. Para o trabalho em grupo, é possível compartilhar o arquivo completo em uma pasta do Google Drive e manter no Git apenas o código, o manifesto e os resultados cujo compartilhamento esteja autorizado.

---

**Estado final:** desenvolvimento, experimento piloto, experimento ampliado, análise e demonstração offline concluídos. A redação acadêmica e a apresentação podem ser finalizadas com os resultados já produzidos, **sem novos treinamentos ou inferências**.
