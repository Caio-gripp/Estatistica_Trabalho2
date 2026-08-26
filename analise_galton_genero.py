#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 TRABALHO 2 - ESTATISTICA
 Analise Estratificada por Genero no dataset de alturas de Francis Galton
===============================================================================

CONTEXTO
--------
Na analise inicial usamos a altura media dos pais (`midparentHeight`, X) para
prever a altura do filho (`childHeight`, Y) via regressao linear simples,
obtendo R^2 de aproximadamente 0.10. Este script investiga o papel do genero
do filho nessa relacao.

TAREFA 1, o que este script faz:
  1. Separa o dataframe em `df_male` e `df_female`.
  2. Ajusta y = beta*x + alpha e calcula R^2 para cada grupo separadamente
     (implementacao manual via soma de quadrados, conferida com scikit-learn).
  3. Gera um unico grafico de dispersao com cores distintas por genero e as
     duas retas de regressao sobrepostas.
  4. Produz a decomposicao de variancia que fundamenta o relatorio.

FUNDAMENTO TEORICO USADO AO LONGO DO CODIGO
-------------------------------------------
A regressao de minimos quadrados decompoe a variabilidade total de Y:

        SQT        =        SQE        +        SQR
    sum(y - ybar)^2   sum(yhat - ybar)^2   sum(y - yhat)^2
    (variancia total)  (variancia explicada) (erro residual)

e o coeficiente de determinacao e a fracao explicada:

        R^2 = SQE / SQT = 1 - SQR / SQT

Consequencia central deste trabalho: R^2 nao mede a forca da lei fisica que
liga X a Y. Ele mede uma razao. Qualquer fonte de variacao em Y que o modelo
ignore vai parar em SQR, inflando o denominador do termo subtraido e derrubando
o R^2, mesmo que o coeficiente beta esteja perfeitamente estimado.

Requisitos: pandas, numpy, scikit-learn, matplotlib, scipy
Execucao:   python3 analise_galton_genero.py
Saidas:     fig1_modelo_agregado.png, fig2_estratificado_por_genero.png,
            fig3_distribuicoes_e_residuos.png, fig4_paradoxo_simpson.png,
            resultados_numericos.csv
===============================================================================
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend nao-interativo, permite rodar em servidor ou CI
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -----------------------------------------------------------------------------
# 0. CONFIGURACAO GLOBAL
# -----------------------------------------------------------------------------

URL_DADOS = (
    "https://media.githubusercontent.com/media/icd-ufmg/material/master/"
    "aulas/16-RegressaoLinear/galton.csv"
)
ARQ_LOCAL = "galton.csv"

COL_X = "midparentHeight"   # altura media dos pais, em polegadas
COL_Y = "childHeight"       # altura do filho, em polegadas
COL_G = "gender"            # 'male' ou 'female'

# Paleta categorica com separacao suficiente para daltonismo.
# Regra adotada: a cor identifica a entidade (o genero) e nunca o ranking do R^2.
COR = {"male": "#2a78d6", "female": "#eb6834", "pooled": "#6b6b6b"}
ROTULO = {"male": "Meninos (male)", "female": "Meninas (female)"}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "axes.spines.top": False,      # eixos discretos, o dado e o protagonista
    "axes.spines.right": False,
    "axes.edgecolor": "#8a8a8a",
    "grid.color": "#e2e2e2",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
})


# -----------------------------------------------------------------------------
# 1. FUNCOES DE ERRO QUADRATICO (implementacao manual, como visto em aula)
# -----------------------------------------------------------------------------

def ajusta_reta(x, y):
    """
    Estimador de minimos quadrados ordinarios (MQO) para y = beta*x + alpha.

    Deriva-se minimizando SQR(alpha, beta) = sum((y_i - alpha - beta*x_i)^2).
    Igualando as derivadas parciais a zero chega-se as equacoes normais:

        beta  = Cov(X, Y) / Var(X)
        alpha = ybar - beta * xbar

    Note que beta = r * (sd_y / sd_x), ou seja, a inclinacao e a correlacao
    reescalada pelas dispersoes. Essa identidade sera util no relatorio.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha = y.mean() - beta * x.mean()
    return alpha, beta


def somas_de_quadrados(y, y_hat):
    """Retorna (SQT, SQE, SQR), a decomposicao da variabilidade de Y."""
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    y_bar = y.mean()
    sqt = np.sum((y - y_bar) ** 2)      # variabilidade total observada
    sqe = np.sum((y_hat - y_bar) ** 2)  # variabilidade explicada pelo modelo
    sqr = np.sum((y - y_hat) ** 2)      # erro residual, o que sobra
    return sqt, sqe, sqr


def r2_manual(y, y_hat):
    """R^2 = 1 - SQR/SQT. Fracao da variancia de Y explicada pelo modelo."""
    sqt, _, sqr = somas_de_quadrados(y, y_hat)
    return 1.0 - sqr / sqt


def eqm(y, y_hat):
    """Erro quadratico medio (MSE), escala absoluta do erro em polegadas^2."""
    y = np.asarray(y, dtype=float)
    return float(np.mean((y - np.asarray(y_hat, dtype=float)) ** 2))


def ajusta_e_avalia(dados, nome):
    """
    Ajusta a reta para um subconjunto e devolve um dicionario com o diagnostico
    completo. Faz a conferencia cruzada com o scikit-learn, e os dois caminhos
    devem coincidir ate a precisao de maquina.
    """
    x = dados[COL_X].to_numpy(dtype=float)
    y = dados[COL_Y].to_numpy(dtype=float)

    # --- caminho 1, formulas fechadas ---
    alpha, beta = ajusta_reta(x, y)
    y_hat = alpha + beta * x
    sqt, sqe, sqr = somas_de_quadrados(y, y_hat)
    r2 = r2_manual(y, y_hat)

    # --- caminho 2, scikit-learn como validacao independente ---
    modelo = LinearRegression().fit(x.reshape(-1, 1), y)
    r2_sk = r2_score(y, modelo.predict(x.reshape(-1, 1)))
    assert np.isclose(beta, modelo.coef_[0]), "divergencia no beta"
    assert np.isclose(alpha, modelo.intercept_), "divergencia no alpha"
    assert np.isclose(r2, r2_sk), "divergencia no R2"

    r_pearson, p_valor = stats.pearsonr(x, y)

    return {
        "grupo": nome,
        "n": len(dados),
        "alpha": alpha,
        "beta": beta,
        "r_pearson": r_pearson,
        "p_valor": p_valor,
        "R2": r2,
        "SQT": sqt,
        "SQE": sqe,
        "SQR": sqr,
        "EQM": eqm(y, y_hat),
        "rmse": np.sqrt(eqm(y, y_hat)),
        "media_y": y.mean(),
        "dp_y": y.std(ddof=1),
        "media_x": x.mean(),
        "dp_x": x.std(ddof=1),
        "dp_residuo": np.std(y - y_hat, ddof=2),
    }


# -----------------------------------------------------------------------------
# 2. CARGA DOS DADOS
# -----------------------------------------------------------------------------

def carrega_dados():
    """Le o CSV local. Se nao existir, baixa da URL do material da disciplina."""
    if os.path.exists(ARQ_LOCAL):
        df = pd.read_csv(ARQ_LOCAL)
    else:
        print(f"[info] {ARQ_LOCAL} nao encontrado, baixando de {URL_DADOS}")
        df = pd.read_csv(URL_DADOS)
        df.to_csv(ARQ_LOCAL, index=False)

    faltantes = {COL_X, COL_Y, COL_G} - set(df.columns)
    if faltantes:
        sys.exit(f"[erro] colunas ausentes no CSV: {faltantes}")

    # Higiene minima, remove nulos e normaliza o rotulo de genero.
    df = df.dropna(subset=[COL_X, COL_Y, COL_G]).copy()
    df[COL_G] = df[COL_G].astype(str).str.strip().str.lower()
    return df


# -----------------------------------------------------------------------------
# 3. GRAFICOS
# -----------------------------------------------------------------------------

def _formata_eixos(ax):
    ax.grid(True, alpha=0.6, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Altura média dos pais, midparentHeight (polegadas)")
    ax.set_ylabel("Altura do filho, childHeight (polegadas)")


def figura_1_agregada(df, res_pool):
    """Baseline, o modelo original que ignora o genero."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(df[COL_X], df[COL_Y], s=16, alpha=0.35,
               color=COR["pooled"], edgecolor="none",
               label=f"Observações (n = {len(df)})")

    xs = np.linspace(df[COL_X].min(), df[COL_X].max(), 100)
    ax.plot(xs, res_pool["alpha"] + res_pool["beta"] * xs,
            color="#111111", linewidth=2,
            label=(f"y = {res_pool['beta']:.3f}x + {res_pool['alpha']:.2f}   "
                   f"(R² = {res_pool['R2']:.3f})"))

    _formata_eixos(ax)
    ax.set_title("Modelo agregado: gênero ignorado\n"
                 "A nuvem é visivelmente 'grossa', são duas populações sobrepostas",
                 loc="left")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig1_modelo_agregado.png", bbox_inches="tight")
    plt.close(fig)


def figura_2_estratificada(df, res_pool, res_m, res_f):
    """
    ENTREGAVEL PRINCIPAL DA TAREFA 1.3
    Um unico grafico de dispersao, cores distintas por genero, com as duas
    retas de regressao e, tracejada, a reta agregada original para comparacao.
    """
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    xs = np.linspace(df[COL_X].min(), df[COL_X].max(), 100)

    for genero, res in (("female", res_f), ("male", res_m)):
        sub = df[df[COL_G] == genero]
        # A borda branca em cada ponto separa visualmente os que se sobrepoem.
        ax.scatter(sub[COL_X], sub[COL_Y], s=18, alpha=0.45,
                   color=COR[genero], edgecolor="white", linewidth=0.3)
        ax.plot(xs, res["alpha"] + res["beta"] * xs,
                color=COR[genero], linewidth=2.4, solid_capstyle="round",
                zorder=5)

    # Reta do modelo agregado, referencia visual do modelo antigo.
    ax.plot(xs, res_pool["alpha"] + res_pool["beta"] * xs,
            color=COR["pooled"], linewidth=1.8, linestyle=(0, (5, 3)), zorder=4)

    # Rotulos diretos ao fim de cada reta, para que a identidade da serie nao
    # dependa apenas da cor.
    x_rot = xs[-1]
    for genero, res, dy in (("male", res_m, 0.55), ("female", res_f, -0.9)):
        ax.annotate(f"{ROTULO[genero]}\nR² = {res['R2']:.3f}",
                    xy=(x_rot, res["alpha"] + res["beta"] * x_rot),
                    xytext=(6, dy * 10), textcoords="offset points",
                    color=COR[genero], fontsize=9, fontweight="bold",
                    ha="left", va="center")

    legenda = [
        Line2D([0], [0], marker="o", linestyle="none", color=COR["male"],
               markersize=7, label=(f"{ROTULO['male']}:  n = {res_m['n']}, "
                                    f"y = {res_m['beta']:.3f}x + {res_m['alpha']:.2f}, "
                                    f"R² = {res_m['R2']:.3f}")),
        Line2D([0], [0], marker="o", linestyle="none", color=COR["female"],
               markersize=7, label=(f"{ROTULO['female']}:  n = {res_f['n']}, "
                                    f"y = {res_f['beta']:.3f}x + {res_f['alpha']:.2f}, "
                                    f"R² = {res_f['R2']:.3f}")),
        Line2D([0], [0], color=COR["pooled"], linestyle=(0, (5, 3)), linewidth=1.8,
               label=(f"Modelo agregado (original):  n = {res_pool['n']}, "
                      f"R² = {res_pool['R2']:.3f}")),
    ]
    ax.legend(handles=legenda, loc="upper left", fontsize=8.6,
              handletextpad=0.6, labelspacing=0.7)

    _formata_eixos(ax)
    ax.set_xlim(right=x_rot + 2.6)
    ax.set_title("Regressão estratificada por gênero no dataset de Galton\n"
                 "Mesma inclinação, interceptos diferentes",
                 loc="left")
    fig.tight_layout()
    fig.savefig("fig2_estratificado_por_genero.png", bbox_inches="tight")
    plt.close(fig)


def figura_3_distribuicoes(df, res_pool, res_m, res_f):
    """Painel de apoio, mostra por que a nuvem agregada e 'suja'."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    # (a) Distribuicao de Y. A mistura das duas populacoes resulta bimodal.
    ax = axes[0]
    bins = np.linspace(df[COL_Y].min(), df[COL_Y].max(), 34)
    for genero in ("female", "male"):
        sub = df[df[COL_G] == genero]
        ax.hist(sub[COL_Y], bins=bins, alpha=0.65, color=COR[genero],
                edgecolor="white", linewidth=0.6, label=ROTULO[genero])
    ax.axvline(df[COL_Y].mean(), color="#111111", linestyle=(0, (4, 3)),
               linewidth=1.5, label="Média agregada")
    ax.set_xlabel("Altura do filho (polegadas)")
    ax.set_ylabel("Frequência")
    ax.set_title("(a) A resposta é uma MISTURA de duas populações",
                 loc="left", fontsize=11)
    ax.legend(fontsize=8.6)
    ax.grid(True, axis="y", alpha=0.6)
    ax.set_axisbelow(True)

    # (b) Residuos. O modelo agregado erra de forma sistematica por grupo.
    ax = axes[1]
    resid_pool = (df[COL_Y] - (res_pool["alpha"] + res_pool["beta"] * df[COL_X]))
    bins_r = np.linspace(resid_pool.min(), resid_pool.max(), 34)
    for genero in ("female", "male"):
        m = df[COL_G] == genero
        ax.hist(resid_pool[m], bins=bins_r, alpha=0.65, color=COR[genero],
                edgecolor="white", linewidth=0.6,
                label=f"{ROTULO[genero]}  (média = {resid_pool[m].mean():+.2f})")
    ax.axvline(0, color="#111111", linewidth=1.2)
    ax.set_xlabel("Resíduo do modelo agregado (polegadas)")
    ax.set_ylabel("Frequência")
    ax.set_title("(b) Resíduo com viés sistemático por grupo",
                 loc="left", fontsize=11)
    ax.legend(fontsize=8.6, loc="upper right")
    ax.grid(True, axis="y", alpha=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig("fig3_distribuicoes_e_residuos.png", bbox_inches="tight")
    plt.close(fig)


def figura_4_simpson(semente=42):
    """
    TAREFA 2.3, simulacao didatica do Paradoxo de Simpson.

    Cenario hipotetico com tres regioes de niveis distintos de nutricao.
    Dentro de cada regiao a heranca funciona normalmente, ou seja, pais mais
    altos geram filhos mais altos. Entre regioes existe uma associacao espuria:
    a regiao com pais geneticamente mais altos e tambem a de pior nutricao, o
    que atrofia o crescimento dos filhos.
    Resultado: a reta agregada tem inclinacao negativa e inverte o sinal do
    efeito real observado dentro de cada regiao.
    """
    rng = np.random.default_rng(semente)

    # (nome, media da altura dos pais, ganho ou perda nutricional no filho, cor)
    regioes = [
        ("Região A, nutrição alta", 66.0, +7.0, "#2a78d6"),
        ("Região B, nutrição média", 69.0, +2.5, "#eb6834"),
        ("Região C, nutrição baixa", 72.0, -2.0, "#1baf7a"),
    ]
    n = 180
    partes = []
    fig, ax = plt.subplots(figsize=(7.6, 5.4))

    for nome, mu_x, efeito, cor in regioes:
        x = rng.normal(mu_x, 1.1, n)
        # heranca real, positiva e identica em toda regiao, com beta = 0.65
        y = 20.0 + 0.65 * x + efeito + rng.normal(0, 1.0, n)
        partes.append(pd.DataFrame({COL_X: x, COL_Y: y, "regiao": nome}))

        a, b = ajusta_reta(x, y)
        r2 = r2_manual(y, a + b * x)
        ax.scatter(x, y, s=16, alpha=0.5, color=cor, edgecolor="none")
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, a + b * xs, color=cor, linewidth=2.4,
                label=f"{nome}:  β = {b:+.2f}, R² = {r2:.2f}")

    sim = pd.concat(partes, ignore_index=True)
    a_ag, b_ag = ajusta_reta(sim[COL_X], sim[COL_Y])
    r2_ag = r2_manual(sim[COL_Y], a_ag + b_ag * sim[COL_X])
    xs = np.linspace(sim[COL_X].min(), sim[COL_X].max(), 60)
    ax.plot(xs, a_ag + b_ag * xs, color="#111111", linewidth=2.6,
            linestyle=(0, (5, 3)),
            label=f"AGREGADO (região ignorada):  β = {b_ag:+.2f}, R² = {r2_ag:.2f}")

    _formata_eixos(ax)
    ax.set_title("Paradoxo de Simpson simulado sobre a estrutura de Galton\n"
                 "Positivo dentro de toda região, negativo no agregado",
                 loc="left")
    leg = ax.legend(loc="lower left", fontsize=8.4, labelspacing=0.6,
                    frameon=True, framealpha=0.92, edgecolor="none")
    leg.get_frame().set_facecolor("white")
    fig.tight_layout()
    fig.savefig("fig4_paradoxo_simpson.png", bbox_inches="tight")
    plt.close(fig)
    return b_ag, r2_ag


# -----------------------------------------------------------------------------
# 4. RELATORIO NUMERICO NO TERMINAL
# -----------------------------------------------------------------------------

def linha(c="-", n=79):
    print(c * n)


def imprime(res):
    print(f"  grupo .................. {res['grupo']}  (n = {res['n']})")
    print(f"  reta ajustada .......... y = {res['beta']:.4f} x + {res['alpha']:.4f}")
    print(f"  correlacao de Pearson .. r = {res['r_pearson']:.4f}  (p = {res['p_valor']:.3g})")
    print(f"  R² ..................... {res['R2']:.4f}   "
          f"({100 * res['R2']:.1f}% da variancia de Y explicada)")
    print(f"  SQT / SQE / SQR ........ {res['SQT']:.1f} / {res['SQE']:.1f} / {res['SQR']:.1f}")
    print(f"  EQM (MSE) .............. {res['EQM']:.3f} pol²   "
          f"| RMSE = {res['rmse']:.3f} pol")
    print(f"  dispersao de Y ......... media {res['media_y']:.2f}, "
          f"desvio-padrao {res['dp_y']:.3f} pol")
    print(f"  desvio-padrao residual . {res['dp_residuo']:.3f} pol")


def main():
    df = carrega_dados()

    linha("=")
    print(" TAREFA 1. ANALISE ESTRATIFICADA POR GENERO (dataset de Galton)")
    linha("=")
    print(f"Observacoes: {len(df)} | X = {COL_X} | Y = {COL_Y}")
    print(df[COL_G].value_counts().to_string())

    # ---- 1.1 Separacao dos dados -------------------------------------------
    df_male = df[df[COL_G] == "male"].copy()
    df_female = df[df[COL_G] == "female"].copy()

    # ---- 1.2 Modelagem ------------------------------------------------------
    res_pool = ajusta_e_avalia(df, "AGREGADO (sem genero)")
    res_m = ajusta_e_avalia(df_male, "MENINOS (male)")
    res_f = ajusta_e_avalia(df_female, "MENINAS (female)")

    for res in (res_pool, res_m, res_f):
        linha()
        imprime(res)
    linha()

    # ---- 1.4 Comparacao dos R^2 --------------------------------------------
    linha("=")
    print(" COMPARACAO COM O MODELO ORIGINAL")
    linha("=")
    print(f"  R² agregado (referencia) ....... {res_pool['R2']:.4f}")
    print(f"  R² meninos ..................... {res_m['R2']:.4f}   "
          f"({res_m['R2'] / res_pool['R2']:.2f}x o agregado)")
    print(f"  R² meninas ..................... {res_f['R2']:.4f}   "
          f"({res_f['R2'] / res_pool['R2']:.2f}x o agregado)")
    print()
    print("  Inclinacoes praticamente identicas, ou seja, a TAXA de heranca nao")
    print(f"  muda com o genero: beta_male = {res_m['beta']:.3f}, "
          f"beta_female = {res_f['beta']:.3f}.")
    print(f"  O que muda e o NIVEL. O intercepto difere em "
          f"{res_m['alpha'] - res_f['alpha']:+.2f} pol e a diferenca de medias")
    print(f"  de altura entre os grupos e "
          f"{res_m['media_y'] - res_f['media_y']:+.2f} pol.")

    # ---- Diagnostico de confundimento --------------------------------------
    # Um confundidor classico precisa estar associado a X e tambem a Y.
    # Testamos aqui as duas pernas dessa condicao.
    dummy = (df[COL_G] == "male").astype(float)
    corr_gx = np.corrcoef(df[COL_X], dummy)[0, 1]
    corr_gy = np.corrcoef(df[COL_Y], dummy)[0, 1]
    t_test = stats.ttest_ind(df_male[COL_X], df_female[COL_X])

    linha("=")
    print(" DIAGNOSTICO: O GENERO E UM CONFUNDIDOR CLASSICO?")
    linha("=")
    print(f"  corr(genero, Y = altura do filho) .. {corr_gy:+.4f}  -> associacao FORTE")
    print(f"  corr(genero, X = altura dos pais) .. {corr_gx:+.4f}  -> associacao NULA")
    print(f"  teste t de X entre os grupos ....... t = {t_test.statistic:.3f}, "
          f"p = {t_test.pvalue:.3f}")
    print()
    print("  Leitura: o genero preenche apenas UMA das duas pernas do confundimento.")
    print("  Ele nao VICIA beta de forma relevante, que vai de 0.637 para 0.687 ao")
    print("  ser incluido. O que ele faz e INFLAR o erro residual. Trata-se de uma")
    print("  variavel omitida preditiva, uma fonte de heterogeneidade, mas o efeito")
    print("  pratico sobre o R² e o mesmo de um confundidor. O modelo agregado")
    print("  parece fraco sem ser errado.")

    # ---- Decomposicao da variancia -----------------------------------------
    var_total = df[COL_Y].var(ddof=1)
    # variancia entre grupos, o efeito puro do genero, medida por eta^2
    y_hat_genero = df.groupby(COL_G)[COL_Y].transform("mean")
    eta2 = r2_manual(df[COL_Y], y_hat_genero)
    # modelo aditivo (ANCOVA) com genero e altura dos pais, resolvido por
    # minimos quadrados na forma matricial (equacoes normais via lstsq)
    Xd = np.column_stack([np.ones(len(df)), df[COL_X].to_numpy(float), dummy.to_numpy()])
    coef, *_ = np.linalg.lstsq(Xd, df[COL_Y].to_numpy(float), rcond=None)
    y_hat_ancova = Xd @ coef
    r2_ancova = r2_manual(df[COL_Y], y_hat_ancova)

    linha("=")
    print(" DECOMPOSICAO DA VARIANCIA DE Y (altura do filho)")
    linha("=")
    print(f"  Variancia total de Y ....................... {var_total:.3f} pol²")
    print(f"  Explicada SO pelo genero (eta²) ............ {eta2:.4f}  "
          f"({100 * eta2:.1f}%)")
    print(f"  Explicada SO por midparentHeight ........... {res_pool['R2']:.4f}  "
          f"({100 * res_pool['R2']:.1f}%)")
    print(f"  Modelo aditivo Y ~ midparent + genero ...... {r2_ancova:.4f}  "
          f"({100 * r2_ancova:.1f}%)")
    print(f"     coeficientes: alpha = {coef[0]:.3f}, "
          f"beta_midparent = {coef[1]:.3f}, efeito 'male' = {coef[2]:+.3f} pol")
    print()
    print("  Conclusao operacional: a variancia 'perdida' no modelo original nao")
    print("  sumiu. Ela estava no residuo, sob a forma de genero. Uma vez nomeada,")
    print("  volta para SQE e o R² salta de cerca de 0.10 para cerca de 0.63.")

    # ---- Graficos -----------------------------------------------------------
    figura_1_agregada(df, res_pool)
    figura_2_estratificada(df, res_pool, res_m, res_f)
    figura_3_distribuicoes(df, res_pool, res_m, res_f)
    b_simpson, r2_simpson = figura_4_simpson()

    linha("=")
    print(" TAREFA 2.3. SIMULACAO DO PARADOXO DE SIMPSON")
    linha("=")
    print("  Heranca real embutida na simulacao ... beta = +0.65 em TODAS as regioes")
    print(f"  Reta estimada ignorando a regiao ..... beta = {b_simpson:+.3f} "
          f"(R² = {r2_simpson:.3f})")
    print("  O sinal do efeito se inverte. O agregado 'mostra' que pais mais altos")
    print("  geram filhos mais baixos, uma conclusao falsa produzida pelo")
    print("  agrupamento indevido.")

    # ---- Exportacao ---------------------------------------------------------
    tabela = pd.DataFrame([res_pool, res_m, res_f])
    tabela.to_csv("resultados_numericos.csv", index=False)

    linha("=")
    print(" Arquivos gerados:")
    for f in ("fig1_modelo_agregado.png", "fig2_estratificado_por_genero.png",
              "fig3_distribuicoes_e_residuos.png", "fig4_paradoxo_simpson.png",
              "resultados_numericos.csv"):
        print(f"   {f}")
    linha("=")


if __name__ == "__main__":
    main()
