"""Demonstração das predições registradas — sem treinamento, GPU ou inferências novas.

Uso:
    python demo_resultados.py --data resultados_ampliado.zip
    python demo_resultados.py --check --data resultados_ampliado.zip

Requisitos da UI: pip install gradio==5.49.1 pandas Pillow
"""
from pathlib import Path
from zipfile import ZipFile
import argparse
import io
import json
import pandas as pd
from PIL import Image


def abrir_relatorio(entrada):
    entrada = Path(entrada)
    if entrada.is_file() and entrada.suffix.lower() == '.zip':
        z = ZipFile(entrada)
        candidatos = [i for i in z.namelist() if i.endswith('/run.json')]
        if not candidatos:
            raise FileNotFoundError('O ZIP não contém run.json de resultados.')
        prefix = candidatos[0][:-len('run.json')]
        return lambda nome: z.read(prefix + nome)
    if entrada.is_dir() and (entrada / 'run.json').is_file():
        return lambda nome: (entrada / nome).read_bytes()
    raise FileNotFoundError('Informe resultados_ampliado.zip ou sua pasta extraída.')


def executar(arquivo, checar=False, host='127.0.0.1', port=7860):
    ler = abrir_relatorio(arquivo)
    run = json.loads(ler('run.json'))
    preds = pd.read_csv(io.BytesIO(ler('csv/predictions.csv')))
    resumo = pd.read_csv(io.BytesIO(ler('csv/summary.csv')))
    n = preds.groupby('model').size().to_dict()
    print('Execução:', {m: run['models'][m]['state'] for m in ('cnn','vlm')})
    print('Predições:',n)
    print('Erros:',int((preds.status=='error').sum()),'| Inválidas:',int((preds.status=='invalid').sum()))
    if checar:
        assert n.get('cnn') == n.get('vlm') == 1152
        assert not preds.status.isin(['error','invalid']).any()
        print('Demonstração validada com dados gravados; nenhum modelo foi carregado.')
        return

    import gradio as gr
    # Apenas registros originais do SD e Midjourney, ou degradações do SD.
    pares = preds.drop_duplicates(['image_id','generator','label'])[['image_id','generator','label','path']]
    nomes_geradores=['Stable Diffusion V1.4','Midjourney']
    condicoes=[('Original','original',0.0),('JPEG 95','jpeg',95.0),('JPEG 75','jpeg',75.0),
        ('JPEG 50','jpeg',50.0),('JPEG 30','jpeg',30.0),('Desfoque 0,5 px','blur',0.5),
        ('Desfoque 1,5 px','blur',1.5),('Desfoque 3,0 px','blur',3.0)]
    mapa_cond={c[0]:(c[1],c[2]) for c in condicoes}
    nomes_cond=list(mapa_cond)

    def lista_imagens(gerador):
        dados=pares[pares.generator==gerador].sort_values(['label','image_id'])
        return [(f'{r.label} • {r.image_id[:12]}',r.image_id) for r in dados.itertuples(index=False)]

    def trocar_gerador(gerador):
        opcoes=lista_imagens(gerador)
        return gr.update(choices=['Original'] if gerador=='Midjourney' else nomes_cond,value='Original'),gr.update(choices=opcoes,value=opcoes[0][1])

    def comparar(gerador,condicao,image_id):
        if gerador=='Midjourney' and condicao!='Original':
            return pd.DataFrame([['—','Selecione Original para Midjourney','—','—','—','—']],
                columns=['Modelo','Classe prevista','Correto?','Inferência (ms)','Escore FAKE','Resposta bruta']), 'Condição indisponível no protocolo B.'
        kind,inten=mapa_cond[condicao]
        dados=preds[(preds.generator==gerador)&(preds.image_id==image_id)&
            (preds.degradation==kind)&(preds.intensity==inten)].sort_values('model')
        if len(dados)!=2:
            return pd.DataFrame(), 'Par não encontrado no relatório.'
        verdade=dados.iloc[0]['label']
        linhas=[]
        for r in dados.itertuples(index=False):
            linhas.append([
                'ResNet18' if r.model=='cnn' else 'Qwen2.5-VL',
                r.prediction, 'Sim' if r.prediction==verdade else 'Não',
                round(float(r.inference_s)*1000,2),
                round(float(r.fake_score),4) if pd.notna(r.fake_score) else 'Não calculado',
                r.raw_response if pd.notna(r.raw_response) else '—'
            ])
        tabela=pd.DataFrame(linhas,columns=['Modelo','Classe prevista','Correto?','Inferência (ms)','Escore FAKE','Resposta bruta'])
        ref=(dados.iloc[0]['path']).replace('\\','/')
        texto=(f'**Rótulo verdadeiro: {verdade}** · Gerador/subconjunto: {gerador} · '
               f'Condição: {condicao}  \nID: `{image_id[:16]}…` · Arquivo: `{ref}`')
        return tabela,texto

    exemplo_map={
        'Mudança com desfoque':'mudanca_blur.png',
        'Mudança com JPEG':'mudanca_jpeg.png',
        'Acerto em imagem real':'real_acerto.png',
        'Erro em imagem real':'real_erro.png',
        'Acerto em imagem sintética':'fake_acerto.png',
        'Erro em imagem sintética':'fake_erro.png',
    }
    def imagem_painel(nome):
        return Image.open(io.BytesIO(ler('examples/'+exemplo_map[nome]))).convert('RGB')

    def resumo_gerador(gerador):
        prot='B' if gerador=='Midjourney' else 'A/C'
        d=resumo[(resumo.protocol==prot)&(resumo.degradation=='original')].copy()
        d['Modelo']=d.model.map({'cnn':'ResNet18','vlm':'Qwen2.5-VL'})
        for k in ['accuracy','precision','recall','f1']:
            d[k]=(d[k]*100).round(2)
        return d[['Modelo','accuracy','precision','recall','f1']].rename(columns={
            'accuracy':'Acurácia (%)','precision':'Precisão FAKE (%)',
            'recall':'Recall FAKE (%)','f1':'F1 FAKE (%)'})

    with gr.Blocks(title='PDI — Demonstração dos resultados') as ui:
        gr.Markdown('## Forense de imagens — comparação registrada')
        gr.Markdown('**Demonstração reprodutível e offline dos resultados já salvos.** '
            'Não classifica novas imagens, não treina modelos e não utiliza GPU.')
        gerador=gr.Dropdown(nomes_geradores,value=nomes_geradores[0],label='Subconjunto do GenImage')
        cond=gr.Dropdown(nomes_cond,value='Original',label='Condição de avaliação')
        imagens=lista_imagens(nomes_geradores[0])
        id_image=gr.Dropdown(choices=imagens,value=imagens[0][1],label='Imagem de teste (rótulo e ID)')
        executar_btn=gr.Button('Consultar os dois modelos',variant='primary')
        info=gr.Markdown()
        resultado=gr.Dataframe(label='Predições gravadas',interactive=False)
        estat=gr.Dataframe(label='Métricas nas imagens originais',interactive=False,value=resumo_gerador(nomes_geradores[0]))
        gerador.change(trocar_gerador,gerador,[cond,id_image])
        gerador.change(resumo_gerador,gerador,estat)
        executar_btn.click(comparar,[gerador,cond,id_image],[resultado,info])
        gr.Markdown('### Exemplos qualitativos incluídos no relatório')
        painel_nome=gr.Dropdown(list(exemplo_map),value='Mudança com desfoque',label='Painel registrado')
        painel=gr.Image(value=imagem_painel('Mudança com desfoque'),label='Painel do experimento',interactive=False)
        painel_nome.change(imagem_painel,painel_nome,painel)
        gr.Markdown('**Limitação:** estes resultados correspondem apenas às imagens já avaliadas. '
            'Os rótulos REAL/FAKE vêm do dataset, não de verificação forense de terceiros.')
    ui.launch(server_name=host, server_port=port, share=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Replay interativo de resultados já registrados')
    parser.add_argument('--data',default='resultados_ampliado.zip',help='ZIP ou pasta de resultados')
    parser.add_argument('--check',action='store_true',help='Somente validar dados, sem iniciar interface')
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=7860)
    args=parser.parse_args()
    executar(args.data,args.check,args.host,args.port)
