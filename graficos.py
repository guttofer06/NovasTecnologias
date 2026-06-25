"""
graficos.py
------------------------------------------------------------
Graficos do Dashboard Olist gerados por Python.

"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

TAMANHO_PADRAO = (10, 5)
TAMANHO_HORIZONTAL = (11, 6)


def _serie_vazia_para_mensagem(ax, titulo: str) -> None:
    ax.set_title(titulo, fontsize=13, fontweight="bold")
    ax.text(
        0.5,
        0.5,
        "Sem dados para os filtros selecionados",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    ax.set_axis_off()


def _formatar_reais(x, _pos=None):
    texto = f"R$ {x:,.0f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return texto


def _finalizar(ax, titulo: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(titulo, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=45)
    ax.figure.tight_layout()
    return ax.figure


def _bar_vertical(dados: pd.Series, titulo: str, xlabel: str, ylabel: str, formato_reais: bool = False):
    fig, ax = plt.subplots(figsize=TAMANHO_PADRAO)
    dados = dados.dropna()

    if dados.empty:
        _serie_vazia_para_mensagem(ax, titulo)
        return fig

    x = np.arange(len(dados))
    ax.bar(x, dados.values)
    ax.set_xticks(x)
    ax.set_xticklabels(dados.index.astype(str))
    if formato_reais:
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(_formatar_reais))
    return _finalizar(ax, titulo, xlabel, ylabel)


def _bar_horizontal(dados: pd.Series, titulo: str, xlabel: str, ylabel: str = "", formato_reais: bool = False):
    fig, ax = plt.subplots(figsize=TAMANHO_HORIZONTAL)
    dados = dados.dropna().sort_values(ascending=True)

    if dados.empty:
        _serie_vazia_para_mensagem(ax, titulo)
        return fig

    y = np.arange(len(dados))
    ax.barh(y, dados.values)
    ax.set_yticks(y)
    ax.set_yticklabels(dados.index.astype(str))
    if formato_reais:
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(_formatar_reais))
    return _finalizar(ax, titulo, xlabel, ylabel)


# =====================================================
# VISAO GERAL / FINANCEIRO
# =====================================================

def grafico_receita_estado(df: pd.DataFrame):
    dados = (
        df.groupby("customer_state", observed=True)["payment_value"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )
    return _bar_vertical(dados, "Receita por Estado", "Estado", "Receita", formato_reais=True)


def grafico_pedidos_estado(df: pd.DataFrame):
    dados = (
        df.groupby("customer_state", observed=True)["order_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(15)
    )
    return _bar_vertical(dados, "Pedidos por Estado", "Estado", "Pedidos")


def grafico_receita_mes(df: pd.DataFrame):
    dados = df.groupby("mes_compra", observed=True)["payment_value"].sum().sort_index()

    fig, ax = plt.subplots(figsize=TAMANHO_PADRAO)
    if dados.empty:
        _serie_vazia_para_mensagem(ax, "Receita por Mes")
        return fig

    ax.plot(dados.index.astype(str), dados.values, marker="o", linewidth=2)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_formatar_reais))
    return _finalizar(ax, "Receita por Mes", "Mes da compra", "Receita")


def grafico_pedidos_mes(df: pd.DataFrame):
    dados = df.groupby("mes_compra", observed=True)["order_id"].nunique().sort_index()

    fig, ax = plt.subplots(figsize=TAMANHO_PADRAO)
    if dados.empty:
        _serie_vazia_para_mensagem(ax, "Pedidos por Mes")
        return fig

    ax.plot(dados.index.astype(str), dados.values, marker="o", linewidth=2)
    return _finalizar(ax, "Pedidos por Mes", "Mes da compra", "Pedidos")


def grafico_pagamentos(df: pd.DataFrame):
    dados = df["payment_type"].astype(str).value_counts().sort_values(ascending=False)
    return _bar_vertical(dados, "Metodos de Pagamento", "Metodo", "Quantidade de pedidos")


def grafico_categorias(df: pd.DataFrame):
    dados = df["product_category_name_english"].astype(str).value_counts().head(15)
    return _bar_horizontal(dados, "Categorias Mais Vendidas", "Quantidade de pedidos")


def grafico_receita_categoria(df: pd.DataFrame):
    dados = (
        df.groupby("product_category_name_english", observed=True)["payment_value"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )
    return _bar_horizontal(dados, "Receita por Categoria", "Receita", formato_reais=True)


def grafico_ticket_estado(df: pd.DataFrame):
    coluna_ticket = "ticket_medio" if "ticket_medio" in df.columns else "valor_total"
    dados = (
        df.groupby("customer_state", observed=True)[coluna_ticket]
        .mean()
        .sort_values(ascending=False)
        .head(15)
    )
    return _bar_vertical(dados, "Ticket Medio por Estado", "Estado", "Ticket medio", formato_reais=True)


# =====================================================
# LOGISTICA / SATISFACAO
# =====================================================

def grafico_atraso_estado(df: pd.DataFrame):
    dados = (
        df.groupby("customer_state", observed=True)["atrasado"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .head(15)
    )
    fig = _bar_horizontal(dados, "Estados com Maior Percentual de Atraso", "% de pedidos atrasados")
    ax = fig.axes[0]
    if dados.size:
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    return fig


def grafico_atraso_review(df: pd.DataFrame):
    dados = df.groupby("atrasado", observed=True)["review_score"].mean().sort_index()
    rotulos = ["Atrasado" if bool(indice) else "No prazo" for indice in dados.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    if dados.empty:
        _serie_vazia_para_mensagem(ax, "Nota Media: Pedidos no Prazo x Atrasados")
        return fig

    x = np.arange(len(dados))
    ax.bar(x, dados.values)
    ax.set_xticks(x)
    ax.set_xticklabels(rotulos)
    ax.set_ylim(0, 5)
    return _finalizar(ax, "Nota Media: Pedidos no Prazo x Atrasados", "Situacao", "Nota media")


def grafico_entrega_categoria(df: pd.DataFrame):
    dados = (
        df.groupby("product_category_name_english", observed=True)["dias_entrega"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
    )
    return _bar_horizontal(dados, "Categorias com Maior Tempo Medio de Entrega", "Dias")


def grafico_matriz_confusao(matriz):
    matriz = np.asarray(matriz)
    fig, ax = plt.subplots(figsize=(5, 4))

    imagem = ax.imshow(matriz)
    ax.set_title("Matriz de Confusao", fontsize=13, fontweight="bold")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No prazo", "Atrasado"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No prazo", "Atrasado"])

    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            ax.text(j, i, str(matriz[i, j]), ha="center", va="center")

    fig.colorbar(imagem, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig



def grafico_importancia_variaveis(importancias: pd.DataFrame, top_n: int = 10):
    """Grafico das variaveis mais importantes do modelo.

    Recebe o DataFrame retornado por modelo.extrair_importancias(),
    com as colunas 'feature' e 'importancia'. O grafico e gerado em
    tempo de execucao no Streamlit usando Matplotlib.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    if importancias is None or importancias.empty:
        _serie_vazia_para_mensagem(ax, "Principais Variaveis do Modelo")
        return fig

    dados = importancias.copy()
    dados["importancia"] = pd.to_numeric(dados["importancia"], errors="coerce")
    dados = dados.dropna(subset=["feature", "importancia"])
    dados = dados.sort_values("importancia", ascending=False).head(top_n)
    dados = dados.sort_values("importancia", ascending=True)

    if dados.empty:
        _serie_vazia_para_mensagem(ax, "Principais Variaveis do Modelo")
        return fig

    y = np.arange(len(dados))
    ax.barh(y, dados["importancia"].values)
    ax.set_yticks(y)
    ax.set_yticklabels(dados["feature"].astype(str).values)
    ax.set_xlabel("Importancia")
    ax.set_ylabel("Variavel")
    ax.set_title("Principais Variaveis do Modelo", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.figure.tight_layout()
    return fig
