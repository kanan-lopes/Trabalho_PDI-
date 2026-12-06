# Roteiro para gravação

Reserve uma imagem JPG ou PNG autorizada e uma saída de experimento. Deixe o checkpoint da CNN e os pesos do VLM já baixados. Com dados científicos, selecione de preferência uma imagem de teste usando `csv/examples.csv`.

1. Mostre `configs/default.yaml`, os quatro scripts e `app.py`. Explique a pergunta sobre degradar a mesma imagem e medir o efeito nos dois modelos.
2. Execute `python app.py --config configs/default.yaml` e abra a interface na porta 7860. Carregue uma imagem e mostre a visualização original.
3. Selecione VLM e mantenha a condição original. Classifique e mostre classe, resposta bruta, escore quando disponível e tempo. Se a resposta for inválida, mostre como ela é registrada.
4. Selecione CNN e repita para a mesma imagem. Explique que a CNN foi ajustada para a tarefa e o VLM usa o prompt fixo zero-shot.
5. Selecione JPEG, escolha qualidade 30, compare com a original e classifique. Em seguida selecione desfoque, escolha 3 px e repita. Ambas as degradações partem da original.
6. Selecione ambos para visualizar os resultados lado a lado. Se solicitar uma justificativa, diga que o texto é uma interpretação gerada, pode conter alucinações e não comprova a autenticidade.
7. Abra `run.json`, `csv/predictions.csv`, `csv/summary.csv`, `figures/jpeg.png` e `figures/blur.png`. Mostre um caso em `examples/`, com rótulo verdadeiro e predições. Explique os três protocolos antes de mencionar qualquer métrica científica.

Para demonstrar o fluxo em CPU sem GenImage, execute os comandos smoke do README e inicie `python app.py --mode smoke`. Use as figuras geométricas de desenvolvimento e identifique a saída como validação do software. Caso os pesos do VLM estejam indisponíveis, mostre a mensagem de erro real e documente a etapa pendente.
