"""
metricas.py
----------------------------------------
KPIs do Dashboard Executivo Olist
"""

import pandas as pd
import numpy as np


# ==========================================================
# KPIs GERAIS
# ==========================================================

def total_pedidos(df):
    return df["order_id"].nunique()


def receita_total(df):
    return df["payment_value"].sum()


def ticket_medio(df):
    return df["payment_value"].mean()


def frete_medio(df):
    return df["freight_value"].mean()


def preco_medio(df):
    return df["price"].mean()


def nota_media(df):
    return df["review_score"].mean()


def dias_medios_entrega(df):
    return df["dias_entrega"].mean()


def percentual_atraso(df):
    return (
        df["atrasado"]
        .mean()
        * 100
    )


# ==========================================================
# PAGAMENTOS
# ==========================================================

def metodo_pagamento_mais_utilizado(df):

    return (
        df["payment_type"]
        .value_counts()
        .idxmax()
    )


def percentual_cartao(df):

    cartao = (
        df["payment_type"]
        == "credit_card"
    ).sum()

    return (
        cartao /
        len(df)
    ) * 100


def parcelas_medias(df):

    return (
        df["payment_installments"]
        .mean()
    )


# ==========================================================
# PRODUTOS
# ==========================================================

def categoria_mais_vendida(df):

    return (
        df[
            "product_category_name_english"
        ]
        .value_counts()
        .idxmax()
    )


def categoria_maior_receita(df):

    receita = (

        df.groupby(
            "product_category_name_english"
        )[
            "payment_value"
        ]

        .sum()

    )

    return receita.idxmax()


def categoria_melhor_avaliada(df):

    notas = (

        df.groupby(
            "product_category_name_english"
        )[
            "review_score"
        ]

        .mean()

    )

    return notas.idxmax()


# ==========================================================
# ESTADOS
# ==========================================================

def estado_maior_receita(df):

    receita = (

        df.groupby(
            "customer_state"
        )[
            "payment_value"
        ]

        .sum()

    )

    return receita.idxmax()


def estado_mais_pedidos(df):

    return (

        df[
            "customer_state"
        ]

        .value_counts()

        .idxmax()

    )


def estado_maior_atraso(df):

    atraso = (

        df.groupby(
            "customer_state"
        )[
            "atrasado"
        ]

        .mean()

    )

    return atraso.idxmax()


# ==========================================================
# LOGÍSTICA
# ==========================================================

def pedidos_atrasados(df):

    return (

        df[
            "atrasado"
        ]

        .sum()

    )


def pedidos_no_prazo(df):

    return (

        (~df["atrasado"])

        .sum()

    )


def maior_tempo_entrega(df):

    return (

        df[
            "dias_entrega"
        ]

        .max()

    )


def menor_tempo_entrega(df):

    return (

        df[
            "dias_entrega"
        ]

        .min()

    )


# ==========================================================
# SATISFAÇÃO
# ==========================================================

def nota_atrasados(df):

    return (

        df

        .loc[
            df["atrasado"],
            "review_score"
        ]

        .mean()

    )


def nota_no_prazo(df):

    return (

        df

        .loc[
            ~df["atrasado"],
            "review_score"
        ]

        .mean()

    )


def diferenca_notas(df):

    return (

        nota_no_prazo(df)

        -

        nota_atrasados(df)

    )


# ==========================================================
# FINANCEIRO
# ==========================================================

def faturamento_mensal(df):

    return (

        df

        .groupby("mes_compra")[
            "payment_value"
        ]

        .sum()

    )


def pedidos_mensais(df):

    return (

        df

        .groupby("mes_compra")[
            "order_id"
        ]

        .nunique()

    )


# ==========================================================
# INSIGHTS NUMÉRICOS
# ==========================================================

def correlacao_frete_review(df):

    return np.corrcoef(

        df["freight_value"],

        df["review_score"]

    )[0, 1]


def correlacao_preco_review(df):

    return np.corrcoef(

        df["price"],

        df["review_score"]

    )[0, 1]


def correlacao_dias_review(df):

    return np.corrcoef(

        df["dias_entrega"],

        df["review_score"]

    )[0, 1]


# ==========================================================
# RESUMO EXECUTIVO
# ==========================================================

def resumo(df):

    return {

        "Pedidos":
            total_pedidos(df),

        "Receita":
            receita_total(df),

        "Ticket Médio":
            ticket_medio(df),

        "Frete Médio":
            frete_medio(df),

        "Nota Média":
            nota_media(df),

        "Dias Entrega":
            dias_medios_entrega(df),

        "Atraso %":
            percentual_atraso(df),

        "Estado Líder":
            estado_maior_receita(df),

        "Categoria Líder":
            categoria_mais_vendida(df)

    }