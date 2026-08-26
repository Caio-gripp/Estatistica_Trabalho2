# Trabalho 2 de Estatística
## Análise Estratificada por Gênero no dataset de Francis Galton

**Base de dados:** `galton.csv`, com 934 observações (`GaltonFamilies`, reconstrução de Hanley, 2004), obtida do material da disciplina ICD-UFMG.
**Variáveis:** `X = midparentHeight` (altura média dos pais, em polegadas) e `Y = childHeight` (altura do filho, em polegadas).
**Código:** `analise_galton_genero.py`, executado com `python3 analise_galton_genero.py`.
**Figuras geradas:** `fig1` a `fig4`, em `.png`. **Tabela:** `resultados_numericos.csv`.

---

## Sumário executivo

Estratificar por gênero **mais que dobra** o R² do modelo, que sai de **0,103** no agregado para **0,233** entre os meninos e **0,263** entre as meninas. O ganho, porém, **não vem de o modelo ter aprendido mais sobre hereditariedade**, já que a soma de quadrados explicada mal se mexe. Vem de o denominador do R² ter encolhido pela metade quando a variabilidade de gênero saiu do resíduo. É a diferença entre *melhorar o modelo* e *melhorar a pergunta que o R² responde*.

---

# TAREFA 1. Análise Estratificada por Gênero

## 1.1 Separação dos dados

```python
df_male   = df[df["gender"] == "male"].copy()    # n = 481
df_female = df[df["gender"] == "female"].copy()  # n = 453
```

Os grupos são praticamente balanceados, com 51,5% e 48,5% das observações, o que descarta a hipótese de que qualquer diferença observada venha de tamanho amostral desigual.

## 1.2 Modelagem, reta de regressão e R² por grupo

O ajuste foi feito por mínimos quadrados ordinários, com as fórmulas fechadas
$\beta = \mathrm{Cov}(X,Y)/\mathrm{Var}(X)$ e $\alpha = \bar{y} - \beta\bar{x}$, implementadas manualmente no script e **conferidas contra `sklearn.linear_model.LinearRegression`**. Os dois caminhos coincidem até a precisão de máquina, e há `assert` no código verificando isso.

| Métrica | Agregado (original) | Meninos (`male`) | Meninas (`female`) |
|---|---:|---:|---:|
| n | 934 | 481 | 453 |
| Reta ajustada | y = 0,6374x + 22,636 | y = 0,7133x + 19,913 | y = 0,6608x + 18,334 |
| Correlação de Pearson (r) | 0,3209 | 0,4828 | 0,5133 |
| **R²** | **0,1030** | **0,2331** | **0,2634** |
| SQT (variabilidade total) | 11 952,7 | 3 304,7 | 2 508,2 |
| SQE (variância explicada) | 1 231,2 | 770,2 | 660,8 |
| SQR (erro residual) | 10 721,5 | 2 534,6 | 1 847,4 |
| EQM (MSE), pol² | 11,479 | 5,269 | 4,078 |
| RMSE, pol (equivalente em cm) | 3,388 (8,6 cm) | 2,296 (5,8 cm) | 2,019 (5,1 cm) |
| Média de Y, pol | 66,75 | 69,23 | 64,10 |
| Desvio-padrão de Y, pol | 3,579 | 2,624 | 2,356 |

Todas as correlações são altamente significativas, com p abaixo de 10⁻²³ no agregado e abaixo de 10⁻²⁹ em cada grupo.

**Duas leituras imediatas:**

1. **As inclinações são praticamente iguais**, com β = 0,713 nos meninos e β = 0,661 nas meninas. Um modelo com termo de interação (`Y ~ midparent * gender`) eleva o R² de 0,6332 para apenas 0,6334, ou seja, a diferença entre as inclinações é estatisticamente desprezível. **A taxa de herança não depende do gênero.**
2. **O que muda é o nível.** Os interceptos diferem, e a diferença de médias entre os grupos é de **5,13 polegadas, cerca de 13 cm**. O gênero desloca a reta verticalmente, mas não a gira.

Vale registrar que β é menor que 1 em todos os ajustes, exatamente o fenômeno que deu nome à técnica. Pais muito altos tendem a ter filhos altos, porém **mais próximos da média** do que eles próprios. É a "regressão à mediocridade" de Galton (1886).

## 1.3 Comparação gráfica

![Regressão estratificada por gênero](fig2_estratificado_por_genero.png)

*Figura 2. Dispersão única com cores por gênero, as duas retas estratificadas e, tracejada em cinza, a reta do modelo agregado original. Eixos em polegadas.*

A reta tracejada não descreve bem nenhum dos dois grupos. Ela passa **abaixo** da nuvem azul e **acima** da laranja em toda a faixa de X. É a média de duas populações, e não a descrição de nenhuma delas. Trata-se do "homem médio" estatístico que não existe na amostra.

![Modelo agregado](fig1_modelo_agregado.png)

*Figura 1. O modelo original, com o gênero ignorado. A nuvem é visivelmente "grossa", pois a dispersão vertical em cada valor de X é grande porque duas populações estão empilhadas.*

![Distribuições e resíduos](fig3_distribuicoes_e_residuos.png)

*Figura 3. Em (a), a variável resposta agregada é uma **mistura bimodal** de duas distribuições. Em (b), os resíduos do modelo agregado não são ruído aleatório em torno de zero, pois têm média de +2,53 pol para meninos e de −2,68 pol para meninas. O modelo erra de forma **sistemática e previsível**, sinal inequívoco de estrutura ignorada.*

## 1.4 Relatório, o que aconteceu com a capacidade preditiva

**O R² subiu de 2,3 a 2,6 vezes**, mas a interpretação correta exige olhar para as somas de quadrados, não para a razão final.

| | Agregado | Soma dos dois estratos |
|---|---:|---:|
| SQT (denominador) | 11 952,7 | 5 812,9 (**−51,4%**) |
| SQE (numerador) | 1 231,2 | 1 431,0 (**+16,2%**) |
| SQR (erro residual) | 10 721,5 | 4 382,0 (**−59,1%**) |
| R² resultante | 0,1030 | 0,2462 |

O R² é uma **razão**, definida como $R^2 = \mathrm{SQE}/\mathrm{SQT} = 1 - \mathrm{SQR}/\mathrm{SQT}$. Ele mais que dobrou por duas razões combinadas.

A primeira é que o **denominador desabou**. A variabilidade total de Y que o modelo precisa explicar caiu 51%, pois a diferença de altura entre meninos e meninas deixou de fazer parte do "total a explicar" e virou o próprio critério de separação.

A segunda é que o **numerador quase não mudou**. A informação que a altura dos pais carrega sobre a altura do filho continua sendo aproximadamente a mesma, indo de 1 231 para 1 431. Nenhuma física nova entrou no modelo.

Traduzido para a escala do problema, o erro de previsão típico (RMSE) caiu de **3,39 pol, ou 8,6 cm**, para cerca de **2,2 pol, ou 5,5 cm**. Isso é uma melhora **real** de capacidade preditiva, mas ela vem de o modelo agora saber o gênero da criança, e não de ele entender melhor a herança genética.

**Quanto o gênero vale sozinho?** Um modelo que usa *apenas* o gênero, prevendo 69,23 pol para todo menino e 64,10 pol para toda menina e ignorando completamente os pais, atinge R² = 0,5137. O gênero sozinho explica **51,4%** da variância da altura, enquanto a altura dos pais explica **10,3%**. Combinando os dois em um modelo aditivo:

$$\hat{y} = 16{,}514 + 0{,}687 \cdot \text{midparentHeight} + 5{,}215 \cdot \mathbb{1}[\text{male}]$$

o resultado é **R² = 0,6332**. A variância que "faltava" no modelo original nunca desapareceu. Estava inteira no resíduo, disfarçada de ruído aleatório, sob a forma de uma variável que ninguém tinha nomeado.

> **A lição metodológica:** um R² baixo não é veredito sobre a relação entre X e Y. É veredito sobre a **completude do modelo**. O coeficiente β = 0,637 do modelo original está essencialmente correto, e vira 0,687 no modelo completo. O que estava errado era interpretar o valor 0,10 como "a altura dos pais quase não importa".

---

# TAREFA 2. Variáveis de Confusão e Paradoxos

## 2.1 Por que o gênero é tratado como variável de confusão

**A resposta direta.** No modelo original, o gênero é uma variável que determina fortemente a resposta Y e que foi omitida da especificação. Toda a sua influência foi empurrada para o termo de erro. Como o R² é a razão entre variância explicada e variância total, uma variável forte deixada de fora infla SQR e derruba mecanicamente o R², e foi exatamente isso que produziu o valor 0,10. É esse efeito prático que o enunciado chama de confundimento, e a Tarefa 1 o demonstrou numericamente, já que nomear o gênero levou o R² de 0,10 a 0,63.

**A ressalva técnica, e ela importa.** Um confundidor no sentido estrito (Pearl) precisa estar associado **às duas** variáveis, tanto à explicativa X quanto à resposta Y. Testando as duas pernas dessa condição nos nossos dados:

| Condição de confundimento | Estatística | Veredito |
|---|---|---|
| Associação com Y (altura do filho) | r = **+0,717** | **Satisfeita**, e de forma fortíssima |
| Associação com X (altura dos pais) | r = **−0,034**, teste t com t = −1,048 e p = 0,295 | **Não satisfeita** |

O gênero do filho é, como esperado biologicamente, **independente da altura dos pais**. Não existe tendência de casais altos gerarem mais meninos. Portanto o gênero **não enviesa** a estimativa de β. Ao incluí-lo, o coeficiente vai de 0,637 para 0,687, uma mudança de cerca de 8%, atribuível ao pequeno desbalanceamento amostral residual e não a viés estrutural.

Tecnicamente, então, o gênero aqui é uma **variável omitida preditiva**, também chamada de *fonte de heterogeneidade* ou *variável de risco*, e não um confundidor clássico. A distinção é operacional.

| | Confundidor clássico | Variável omitida preditiva (nosso caso) |
|---|---|---|
| Associado a X? | Sim | Não |
| Associado a Y? | Sim | Sim |
| Efeito sobre β | **Enviesa**, a estimativa está errada | Não enviesa |
| Efeito sobre SQR e R² | Infla o primeiro, derruba o segundo | **Infla o primeiro, derruba o segundo** |
| Sintoma | Conclusão falsa sobre o efeito | Modelo correto que **parece** fraco |

Ou seja, o modelo original não estava *errado*, estava *incompleto*. Ele respondia corretamente à pergunta "quanto da altura do filho a altura dos pais prevê **em uma população de gênero misto**", e a resposta honesta a essa pergunta é: pouco, porque nessa população metade da variação vem de outra coisa.

Se o gênero fosse um confundidor pleno, ou seja, se hipoteticamente casais mais altos tivessem sistematicamente mais filhos homens, o β agregado estaria contaminado. A Seção 2.3 mostra até onde isso pode ir.

## 2.2 Agrupamento heterogêneo, por que juntar grupos com médias diferentes "suja" a correlação

O mecanismo é algébrico e pode ser lido diretamente na definição da inclinação:

$$\beta = r \cdot \frac{s_Y}{s_X}, \qquad R^2 = r^2$$

Quando duas subpopulações com **médias diferentes em Y** mas **mesma distribuição em X** são empilhadas, a distância entre as médias entra em $s_Y$ como variação adicional que X não pode explicar, porque, por construção, ela não está correlacionada com X. O resultado é uma correlação diluída.

Formalmente, a variância total se decompõe em variância *entre* grupos e variância *dentro* dos grupos, pela lei da variância total:

$$\underbrace{\mathrm{Var}(Y)}_{12{,}811\ \text{pol}^2} = \underbrace{\mathrm{Var}(\mathbb{E}[Y \mid G])}_{\text{entre grupos: } 6{,}58\ (51{,}4\%)} + \underbrace{\mathbb{E}[\mathrm{Var}(Y \mid G)]}_{\text{dentro dos grupos: } 6{,}23\ (48{,}6\%)}$$

A regressão simples com X só tem acesso à parcela *dentro* dos grupos, ou seja, aos 48,6%. Os outros 51,4% aparecem no denominador do R² como se fossem passíveis de explicação, mas nenhum valor de X consegue tocá-los. **O R² agregado está sendo julgado por uma prova que contém questões que o modelo não tinha como responder.**

Três consequências práticas, todas visíveis nas figuras.

1. **A distribuição da resposta deixa de ser unimodal**, como mostra a Figura 3a. O pressuposto implícito de uma população homogênea com erros gaussianos em torno de uma única reta é violado logo de saída.
2. **Os resíduos passam a ter estrutura**, como mostra a Figura 3b, com média de +2,53 pol para um grupo e de −2,68 pol para o outro. Um resíduo que se pode prever conhecendo uma variável qualquer não é erro aleatório, é informação abandonada. Esse é o teste diagnóstico mais barato de heterogeneidade ignorada.
3. **A reta agregada é atuarialmente correta e individualmente inútil**, como mostra a Figura 2. Ela minimiza o erro quadrático médio *sobre a mistura*, mas superestima sistematicamente a altura de qualquer menina e subestima a de qualquer menino.

Uma analogia da engenharia ajuda a fixar a ideia. Suponha medir a repetibilidade de um processo produtivo misturando as peças de duas máquinas com set-points diferentes. O desvio-padrão agregado explode e o processo "parece" descontrolado, quando na verdade há dois processos, cada um perfeitamente estável. O sintoma é do agrupamento, não do processo.

## 2.3 Paradoxo de Simpson

**O que é.** O Paradoxo de Simpson (Simpson, 1951, formalizado depois por Blyth, 1972) ocorre quando uma associação observada em vários subgrupos **desaparece ou inverte de sinal** ao agregar os subgrupos. O caso canônico é o das admissões de pós-graduação em Berkeley em 1973, analisado por Bickel, Hammel e O'Connell em *Science* (1975). No agregado, 44% dos 8.442 homens foram admitidos contra 35% das 4.321 mulheres, mas, departamento a departamento, as taxas femininas eram iguais ou superiores. A causa era que as mulheres se candidatavam desproporcionalmente a departamentos com taxa de admissão baixa para todo mundo. A variável oculta, o departamento, estava associada tanto ao gênero quanto à admissão, e esse é o confundidor pleno descrito na Seção 2.1.

**Como ele se manifestaria nos dados de Galton.** Suponha uma terceira variável oculta, a **região de residência**, com níveis distintos de nutrição, e suponha que ela esteja associada à altura dos pais. Um exemplo seria uma região rural onde a população tem estatura genética maior mas onde a alimentação infantil é pior, contrastada com uma região urbana de padrão oposto. Simulei esse cenário no script, na função `figura_4_simpson`, embutindo uma herança **positiva e idêntica em toda região**, com β = +0,65:

![Paradoxo de Simpson simulado](fig4_paradoxo_simpson.png)

*Figura 4. Três regiões com nutrição decrescente e altura parental crescente. Dentro de cada região, β é de aproximadamente +0,60. Ignorando a região, a reta agregada tem β = **−0,61** com R² = 0,47.*

O resultado é uma inversão completa de sinal. Um analista que ignorasse a região concluiria, **com um R² respeitável de 0,47 e alta significância estatística**, que *pais mais altos geram filhos mais baixos*. A conclusão é falsa, e nenhuma métrica de qualidade de ajuste a denuncia, pois o modelo agregado é internamente coerente. O que o denuncia é a estratificação.

**A diferença crucial em relação ao caso do gênero.** É por isso que a distinção da Seção 2.1 não é preciosismo.

| | Gênero (dados reais) | Região e nutrição (hipotético) |
|---|---|---|
| Associada a X? | Não, com r = −0,03 | **Sim, por construção** |
| Sintoma no agregado | R² deprimido, de 0,10 | **β com sinal invertido** |
| Gravidade | Modelo correto, subestimado | **Modelo errado, convincente** |
| Correção | Estratificar melhora a precisão | Estratificar **salva a conclusão** |

Quando a variável oculta é independente de X, o pior que acontece é perder poder explicativo. Quando ela é associada a X, o modelo pode apontar na direção oposta à verdade. E, no dataset real de Galton, há candidatas plausíveis a esse papel que não estão na tabela, como a geração ou coorte de nascimento (os filhos foram medidos décadas depois dos pais, sob outro padrão nutricional), a classe social e a região. O próprio Galton normalizou as alturas femininas multiplicando-as por 1,08, uma correção *ad hoc* feita precisamente para o problema tratado na Tarefa 1.

**Implicação metodológica.** O paradoxo mostra que **nenhuma estatística agregada é auto-validante**. Bondade de ajuste, significância e tamanho amostral não protegem contra ele. Com n maior, uma conclusão invertida apenas ganha intervalos de confiança mais estreitos em torno do valor errado. A única defesa é externa aos dados, e consiste em conhecimento do domínio que identifique quais estratos podem existir, seguido de verificação empírica de que os coeficientes são estáveis dentro deles.

---

## Conclusão

1. Estratificar por gênero elevou o R² de **0,103** para **0,233** entre os meninos e **0,263** entre as meninas, e reduziu o RMSE de 8,6 cm para cerca de 5,5 cm.
2. O ganho veio quase inteiramente da **redução do denominador**, com queda de 51,4% na SQT, e não do aumento da variância explicada, cuja SQE subiu apenas 16,2%. O R² mede completude do modelo, não força da relação causal.
3. As **inclinações são estatisticamente indistinguíveis** entre os grupos, com 0,713 contra 0,661. O gênero desloca o intercepto em aproximadamente 5,2 pol, mas não altera a taxa de herança. O modelo aditivo `Y ~ midparent + gender`, com R² = 0,633, é a especificação adequada, e o termo de interação é dispensável.
4. Estritamente, o gênero **não é** um confundidor clássico aqui, porque não está associado a X e não enviesa β. É uma variável omitida preditiva, cujo efeito sobre o R² imita o de um confundidor. A distinção separa "modelo correto que parece fraco" de "modelo errado que parece forte".
5. Uma variável oculta que estivesse associada **também** a X, como nutrição por região, poderia inverter o sinal do coeficiente estimado e produzir o Paradoxo de Simpson. A simulação mostra uma herança real de +0,65 sendo estimada como −0,61 no agregado.

---

## Referências

- Galton, F. (1886). *Regression Towards Mediocrity in Hereditary Stature*. Journal of the Anthropological Institute of Great Britain and Ireland, 15, 246 a 263.
- Hanley, J. A. (2004). *"Transmuting" Women into Men: Galton's Family Data on Human Stature*. The American Statistician, 58(3), 237 a 243. É a origem do dataset `GaltonFamilies` usado aqui.
- Simpson, E. H. (1951). *The Interpretation of Interaction in Contingency Tables*. Journal of the Royal Statistical Society, Series B, 13(2), 238 a 241.
- Blyth, C. R. (1972). *On Simpson's Paradox and the Sure-Thing Principle*. Journal of the American Statistical Association, 67(338), 364 a 366.
- Bickel, P. J., Hammel, E. A. e O'Connell, J. W. (1975). *Sex Bias in Graduate Admissions: Data from Berkeley*. Science, 187(4175), 398 a 404.
- Pearl, J. (2009). *Causality: Models, Reasoning and Inference*. 2ª edição, Cambridge University Press. Traz a definição formal de confundimento e o critério de porta dos fundos.

---

*Reprodutibilidade: todos os números deste relatório são impressos pelo script `analise_galton_genero.py` e exportados em `resultados_numericos.csv`. A simulação da Figura 4 usa semente fixa, igual a 42.*
