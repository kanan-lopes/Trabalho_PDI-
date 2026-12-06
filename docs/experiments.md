# Protocolo e execuções registradas

| Protocolo | Imagens | Condições | Objetivo |
| --- | --- | --- | --- |
| A | Split oficial `val` do gerador de treino, balanceado | Original | Medir desempenho inicial e custo no domínio visto pela CNN |
| B | Split oficial `val` de cada gerador reservado, balanceado por gerador | Original | Medir generalização da CNN e do VLM com o mesmo conjunto |
| C | Os mesmos IDs e rótulos de A | Original, JPEG 95/75/50/30, desfoque com 0,5/1,5/3,0 px | Medir robustez e queda pareada de desempenho |

O perfil científico inicial fixa semente 42, Stable Diffusion V1.4 para ajuste CNN e Midjourney para B. Seleciona até as cotas configuradas de 256 itens por classe para treino, 64 para validação interna e 100 por classe em cada subconjunto de teste. Caso a distribuição local seja insuficiente após filtragem, a preparação interrompe e pede ajuste explícito das cotas. A definição de novas cotas deve anteceder a avaliação. O protocolo usa 1.000 reamostragens de bootstrap.

## Execução realizada na nuvem

O perfil smoke executou no Debian 13, Python 3.12, em CPU com quatro threads. Preparou 40 figuras artificiais, das quais 16 foram usadas para treino, 8 para validação e 16 para teste, metade de cada classe em cada split. Treinou a ResNet18 com inicialização ImageNet por uma época. A e C compartilharam oito exemplos e B utilizou os oito do grupo reservado. O warm-up foi excluído das medições.

| Verificação | Resultado |
| --- | --- |
| Manifesto e splits | Amostra de desenvolvimento reproduzível, balanceada e livre de duplicatas segundo os critérios configurados |
| Treino e inferência da ResNet18 | Checkpoint salvo e 72 predições válidas, sem erros de inferência |
| Retomada | Segunda execução CNN reutilizou as 72 predições registradas e gerou zero novas |
| Gradio | Envio de JPG e PNG, visualização da entrada e da saída, compressão JPEG, desfoque e classificação CNN verificados via cliente local |
| Qwen2.5-VL e SmolVLM | O proxy devolveu HTTP 403 no Hub. O código de geração e escore do Qwen foi exercitado em teste automatizado com uma configuração pequena e pesos de teste |
| GenImage | A preparação científica confirmou a ausência do subconjunto local esperado |

Os resultados do smoke verificam o software usando classes artificiais. A generalização para geradores reais, robustez forense e comparação de custo CNN/VLM serão medidas depois de disponibilizar o GenImage e os pesos do VLM.

## Onde consultar as saídas

- `results/smoke/run.json` registra a configuração efetiva, versões, dispositivo, revisão da CNN, bloqueio do VLM e o histórico do treino.
- `results/smoke/csv/predictions.csv` contém os resultados individuais, incluindo as oito condições do grupo visto e a original do grupo reservado.
- `csv/summary.csv`, `csv/by_generator.csv` e `csv/timings.csv` contêm os agregados, recortes por gerador e medidas de tempo. `csv/metrics.csv` reúne os recortes e as matrizes de confusão.
- `csv/comparison.csv` registra a cobertura pareada e a taxa de divergência quando houver classificações válidas dos dois modelos. `csv/paired_disagreements.csv` detalha quais classificações divergiram.
- `figures/` contém acurácia, F1, tempo médio, ROC, matrizes de confusão, comparação por gerador, acurácia sob degradação e queda relativa.
- `csv/examples.csv` registra exemplos observados, incluindo mudança de classe após JPEG e após desfoque. Um caso sem ocorrência no conjunto recebe estado explícito. Os painéis em `examples/` mostram imagens orientadas e condições regeneradas.

## Execução científica restante

1. Organize a amostra GenImage local e revise as cotas, as categorias e os descartes de duplicatas.
2. Forneça os pesos oficiais de um VLM ou acesso aos arquivos do Hugging Face. Fixe e registre a revisão.
3. Prepare um manifesto científico. Treine a CNN somente no gerador escolhido. Congele o checkpoint e as condições antes de abrir os resultados de teste.
4. Execute ambos os detectores e gere o relatório. Confira contagens, cobertura de rótulos e escores, comparabilidade dos dispositivos e casos de falha. Use um diretório separado para rodar SmolVLM, mudar o pré-processamento ou trocar o hardware.

## Evidências versionadas

A execução de desenvolvimento inclui o [resumo CSV](evidencias/smoke/summary.csv) e os gráficos de [compressão JPEG](evidencias/smoke/jpeg.png) e [desfoque gaussiano](evidencias/smoke/blur.png). A amostra é artificial e os resultados registram apenas a ResNet18.
