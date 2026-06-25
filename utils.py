"""
utils.py
------------------------------------------------------------
Funcoes de carregamento, tratamento, filtros e agregacoes para
Dashboard Olist.

Versao otimizada para memoria:
- o Streamlit carrega uma base compacta em CSV gzip;
- somente as colunas usadas na interface sao lidas;
- colunas textuais sao convertidas para category;
- colunas numericas usam tipos menores sempre que possivel.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CAMINHO_APP = DATASET_DIR / "dataset_olist_app.csv.gz"
CAMINHO_TRATADO = DATASET_DIR / "dataset_olist_tratado.csv"
CAMINHO_LEGADO = DATASET_DIR / "dataset_final_olist.csv"

COLUNAS_USADAS = [
    "order_id",
    "customer_state",
    "qtd_itens",
    "price",
    "freight_value",
    "product_category_name_english",
    "product_weight_g",
    "payment_value",
    "payment_installments",
    "payment_type",
    "qtd_pagamentos",
    "review_score",
    "valor_total",
    "volume_produto_cm3",
    "frete_percentual",
    "dias_entrega",
    "dias_previstos_entrega",
    "dias_aprovacao",
    "mes_compra",
    "ano_compra",
    "atrasado",
]

COLUNAS_OBRIGATORIAS = [
    "order_id",
    "customer_state",
    "price",
    "freight_value",
    "payment_type",
    "payment_installments",
    "payment_value",
    "review_score",
    "product_category_name_english",
    "atrasado",
    "dias_entrega",
    "frete_percentual",
    "valor_total",
    "mes_compra",
    "ano_compra",
]

COLUNAS_CATEGORICAS = ["customer_state", "payment_type", "product_category_name_english"]
COLUNAS_FLOAT32 = [
    "qtd_itens",
    "price",
    "freight_value",
    "product_weight_g",
    "payment_value",
    "payment_installments",
    "qtd_pagamentos",
    "review_score",
    "valor_total",
    "volume_produto_cm3",
    "frete_percentual",
    "dias_entrega",
    "dias_previstos_entrega",
    "dias_aprovacao",
]
COLUNAS_INT16 = ["mes_compra", "ano_compra"]


def _escolher_caminho(caminho=None) -> Path:
    if caminho is not None:
        return Path(caminho)
    if CAMINHO_APP.exists():
        return CAMINHO_APP
    if CAMINHO_TRATADO.exists():
        return CAMINHO_TRATADO
    if CAMINHO_LEGADO.exists():
        return CAMINHO_LEGADO
    raise FileNotFoundError(
        "Dataset tratado nao encontrado. Execute: python preparar_dados.py"
    )


def carregar_dados(caminho=None) -> pd.DataFrame:
    """Carrega a base do app com baixo consumo de memoria."""
    caminho = _escolher_caminho(caminho)

    # Quando a base completa existir, lemos apenas as colunas realmente usadas.
    if caminho.name in {"dataset_olist_tratado.csv", "dataset_final_olist.csv"}:
        cabecalho = pd.read_csv(caminho, nrows=0).columns
        usecols = [c for c in COLUNAS_USADAS if c in cabecalho]
        df = pd.read_csv(caminho, usecols=usecols)
    else:
        df = pd.read_csv(caminho)

    validar_dataset(df)
    return tratar_dados(df)


def validar_dataset(df: pd.DataFrame) -> None:
    faltando = [coluna for coluna in COLUNAS_OBRIGATORIAS if coluna not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes no dataset: {faltando}")


def tratar_dados(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset=["order_id"]).copy()

    for coluna in COLUNAS_CATEGORICAS:
        if coluna in df.columns:
            df[coluna] = df[coluna].fillna("Desconhecido").astype("category")

    for coluna in COLUNAS_FLOAT32:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
            mediana = df[coluna].median()
            df[coluna] = df[coluna].fillna(0 if pd.isna(mediana) else mediana).astype("float32")

    for coluna in COLUNAS_INT16:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce").fillna(0).astype("int16")

    if "atrasado" in df.columns:
        if df["atrasado"].dtype == object:
            df["atrasado"] = df["atrasado"].astype(str).str.lower().isin(["true", "1", "sim"])
        else:
            df["atrasado"] = df["atrasado"].fillna(False).astype(bool)

    df["review_score"] = df["review_score"].clip(1, 5)
    df["frete_percentual"] = df["frete_percentual"].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    df["ticket_medio"] = df["valor_total"].astype("float32")
    df["avaliacao"] = np.where(df["review_score"] >= 4, "Boa", "Ruim")

    return df


def aplicar_filtros(df, estados=None, categorias=None, pagamento=None, atrasado=None, ano=None):
    mascara = pd.Series(True, index=df.index)
    if estados:
        mascara &= df["customer_state"].astype(str).isin(estados)
    if categorias:
        mascara &= df["product_category_name_english"].astype(str).isin(categorias)
    if pagamento:
        mascara &= df["payment_type"].astype(str).isin(pagamento)
    if atrasado is not None:
        mascara &= df["atrasado"] == atrasado
    if ano:
        mascara &= df["ano_compra"] == ano
    return df.loc[mascara]


def lista_estados(df):
    return sorted(df["customer_state"].dropna().astype(str).unique().tolist())


def lista_pagamentos(df):
    return sorted(df["payment_type"].dropna().astype(str).unique().tolist())


def lista_categorias(df):
    return sorted(df["product_category_name_english"].dropna().astype(str).unique().tolist())


def lista_anos(df):
    return sorted(df["ano_compra"].dropna().astype(int).unique().tolist())


def pedidos_por_estado(df):
    return df.groupby("customer_state", observed=True)["order_id"].nunique().sort_values(ascending=False)


def receita_por_estado(df):
    return df.groupby("customer_state", observed=True)["payment_value"].sum().sort_values(ascending=False)


def ticket_estado(df):
    return df.groupby("customer_state", observed=True)["ticket_medio"].mean().sort_values(ascending=False)


def review_estado(df):
    return df.groupby("customer_state", observed=True)["review_score"].mean().sort_values(ascending=False)


def atraso_estado(df):
    return (df.groupby("customer_state", observed=True)["atrasado"].mean() * 100).sort_values(ascending=False)


def categoria_vendas(df):
    return df.groupby("product_category_name_english", observed=True)["order_id"].nunique().sort_values(ascending=False)


def categoria_receita(df):
    return df.groupby("product_category_name_english", observed=True)["payment_value"].sum().sort_values(ascending=False)


def categoria_review(df):
    return df.groupby("product_category_name_english", observed=True)["review_score"].mean().sort_values(ascending=False)


def matriz_correlacao(df):
    colunas = ["price", "freight_value", "payment_value", "dias_entrega", "review_score"]
    return df[colunas].corr()


def exportar_csv(df, caminho):
    df.to_csv(caminho, index=False, encoding="utf-8-sig")
