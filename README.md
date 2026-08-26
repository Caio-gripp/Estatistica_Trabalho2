# Trabalho 2 de Estatística. Análise Estratificada por Gênero (dataset de Galton)

Investigação do papel do gênero na regressão da altura do filho (`childHeight`) sobre
a altura média dos pais (`midparentHeight`), no dataset de Francis Galton.

## Resultado principal

| Modelo | Reta ajustada | R² | RMSE |
|---|---|---:|---:|
| Agregado (gênero ignorado) | y = 0,637x + 22,64 | 0,103 | 3,39 pol |
| Meninos (n = 481) | y = 0,713x + 19,91 | 0,233 | 2,30 pol |
| Meninas (n = 453) | y = 0,661x + 18,33 | 0,263 | 2,02 pol |
| Aditivo `Y ~ midparent + gender` | (multivariado) | 0,633 | 2,17 pol |

O R² mais que dobra ao estratificar, mas o ganho vem da queda de 51% no denominador
(SQT), não de aumento da variância explicada (SQE sobe apenas 16%).

## Como executar

```bash
pip install -r requirements.txt
python3 analise_galton_genero.py
```

O script usa `galton.csv` se estiver no diretório. Caso contrário, baixa a base do
material da disciplina automaticamente.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `analise_galton_genero.py` | Código comentado, com a Tarefa 1 completa e a simulação da Tarefa 2.3 |
| `relatorio_galton_genero.md` | Relatório: Tarefa 1 (comparação) e Tarefa 2 (discussão teórica) |
| `galton.csv` | Base de dados (934 observações) |
| `resultados_numericos.csv` | Tabela exportada com todos os coeficientes e somas de quadrados |
| `fig1_modelo_agregado.png` | Baseline: modelo sem gênero |
| `fig2_estratificado_por_genero.png` | **Entregável da Tarefa 1.3**, dispersão colorida com as duas retas |
| `fig3_distribuicoes_e_residuos.png` | Mistura bimodal de Y e viés sistemático dos resíduos |
| `fig4_paradoxo_simpson.png` | Simulação do Paradoxo de Simpson (Tarefa 2.3) |

## Fonte dos dados

`galton.csv` é a reconstrução de Hanley (2004) dos dados de Galton (1886), obtida em
[icd-ufmg/material](https://github.com/icd-ufmg/material/tree/master/aulas/16-RegressaoLinear).
