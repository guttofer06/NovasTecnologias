"""
preparar_dados.py
------------------------------------------------------------
Consolida e trata os dados brutos do Brazilian E-Commerce
Public Dataset by Olist para uso no dashboard Streamlit.

A granularidade final e de 1 linha por pedido. Isso evita a
supercontagem de receita que acontece quando pagamentos, itens e
reviews sao juntados diretamente sem agregacao previa.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
ARQUIVO_SAIDA = DATASET_DIR / "dataset_olist_app.csv.gz"


def carregar_csv(nome_arquivo: str) -> pd.DataFrame:
    caminho = DATASET_DIR / nome_arquivo
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {caminho}")
    return pd.read_csv(caminho)


def moda_segura(serie: pd.Series):
    serie = serie.dropna()
    if serie.empty:
        return np.nan
    return serie.mode().iloc[0]


def preparar_dataset() -> pd.DataFrame:
    customers = carregar_csv("olist_customers_dataset.csv")
    orders = carregar_csv("olist_orders_dataset.csv")
    items = carregar_csv("olist_order_items_dataset.csv")
    payments = carregar_csv("olist_order_payments_dataset.csv")
    reviews = carregar_csv("olist_order_reviews_dataset.csv")
    products = carregar_csv("olist_products_dataset.csv")
    categories = carregar_csv("product_category_name_translation.csv")

    products = products.merge(categories, on="product_category_name", how="left")

    # Agregacao de itens: 1 linha por pedido.
    items_produtos = items.merge(
        products[
            [
                "product_id",
                "product_category_name",
                "product_category_name_english",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ]
        ],
        on="product_id",
        how="left",
    )

    itens_agg = (
        items_produtos.groupby("order_id", as_index=False)
        .agg(
            qtd_itens=("order_item_id", "count"),
            price=("price", "sum"),
            freight_value=("freight_value", "sum"),
            product_category_name_english=("product_category_name_english", moda_segura),
            product_weight_g=("product_weight_g", "mean"),
            product_length_cm=("product_length_cm", "mean"),
            product_height_cm=("product_height_cm", "mean"),
            product_width_cm=("product_width_cm", "mean"),
        )
    )

    # Agregacao de pagamentos: 1 linha por pedido.
    pagamentos_agg = (
        payments.groupby("order_id", as_index=False)
        .agg(
            payment_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "mean"),
            payment_type=("payment_type", moda_segura),
            qtd_pagamentos=("payment_sequential", "count"),
        )
    )

    # Agregacao de reviews: 1 linha por pedido.
    reviews_agg = (
        reviews.groupby("order_id", as_index=False)
        .agg(
            review_score=("review_score", "mean"),
            qtd_reviews=("review_id", "count"),
        )
    )

    df = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(itens_agg, on="order_id", how="left")
        .merge(pagamentos_agg, on="order_id", how="left")
        .merge(reviews_agg, on="order_id", how="left")
    )

    colunas_data = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for coluna in colunas_data:
        df[coluna] = pd.to_datetime(df[coluna], errors="coerce")

    # Limpeza basica e tratamento de nulos.
    df = df.drop_duplicates(subset=["order_id"]).copy()
    df["product_category_name_english"] = df["product_category_name_english"].fillna("unknown")
    df["payment_type"] = df["payment_type"].fillna("not_defined")
    df["review_score"] = df["review_score"].fillna(df["review_score"].median())
    df["qtd_reviews"] = df["qtd_reviews"].fillna(0)
    df["qtd_itens"] = df["qtd_itens"].fillna(0)
    df["qtd_pagamentos"] = df["qtd_pagamentos"].fillna(0)

    numericas = [
        "price",
        "freight_value",
        "payment_value",
        "payment_installments",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]
    for coluna in numericas:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
        df[coluna] = df[coluna].fillna(df[coluna].median())

    # Engenharia de features.
    df["valor_total"] = df["price"] + df["freight_value"]
    df["volume_produto_cm3"] = (
        df["product_length_cm"] * df["product_height_cm"] * df["product_width_cm"]
    )
    df["frete_percentual"] = np.where(df["price"] > 0, df["freight_value"] / df["price"], 0)
    df["dias_entrega"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.days
    df["dias_previstos_entrega"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    ).dt.days
    df["dias_aprovacao"] = (df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400
    df["mes_compra"] = df["order_purchase_timestamp"].dt.month
    df["ano_compra"] = df["order_purchase_timestamp"].dt.year
    df["dia_semana_compra"] = df["order_purchase_timestamp"].dt.day_name()

    # Atraso so faz sentido para pedidos entregues com data de entrega.
    df["pedido_entregue"] = df["order_delivered_customer_date"].notna()
    df["atrasado"] = (
        df["pedido_entregue"]
        & (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"])
    )

    df["avaliacao"] = np.where(df["review_score"] >= 4, "Boa", "Ruim")
    df["faixa_preco"] = pd.cut(
        df["price"],
        bins=[0, 50, 100, 200, 500, np.inf],
        labels=["Ate 50", "50-100", "100-200", "200-500", "500+"],
        include_lowest=True,
    )
    df["faixa_frete"] = pd.cut(
        df["freight_value"],
        bins=[0, 20, 50, 100, np.inf],
        labels=["Baixo", "Medio", "Alto", "Muito alto"],
        include_lowest=True,
    )

    # Nulos das features temporais sao substituidos por medianas quando possivel.
    for coluna in ["dias_entrega", "dias_previstos_entrega", "dias_aprovacao"]:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
        df[coluna] = df[coluna].fillna(df[coluna].median())

    df["frete_percentual"] = df["frete_percentual"].replace([np.inf, -np.inf], np.nan).fillna(0)

    return df


if __name__ == "__main__":
    dataset = preparar_dataset()

    # A aplicacao Streamlit usa uma versao compacta para reduzir consumo de memoria.
    colunas_app = [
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
    dataset_app = dataset[colunas_app].copy()
    ARQUIVO_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    dataset_app.to_csv(ARQUIVO_SAIDA, index=False, encoding="utf-8-sig", compression="gzip")

    print(f"Dataset compacto salvo em: {ARQUIVO_SAIDA}")
    print(f"Linhas: {dataset_app.shape[0]} | Colunas: {dataset_app.shape[1]}")
    print("Execute a interface com: streamlit run app.py")
