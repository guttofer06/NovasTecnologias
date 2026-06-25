"""
modelo.py
------------------------------------------------------------
Modelo preditivo opcional para estimar probabilidade de atraso
na entrega de um pedido Olist.

Versao otimizada: o treino usa amostra limitada por padrao para nao
estourar memoria em computadores ou ambientes web com poucos recursos.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURES_NUMERICAS = [
    "price",
    "freight_value",
    "frete_percentual",
    "payment_value",
    "payment_installments",
    "qtd_itens",
    "qtd_pagamentos",
    "dias_previstos_entrega",
    "dias_aprovacao",
    "product_weight_g",
    "volume_produto_cm3",
    "mes_compra",
]

FEATURES_CATEGORICAS = [
    "customer_state",
    "payment_type",
    "product_category_name_english",
]


def _one_hot_encoder():
    """Compatibilidade entre versoes novas e antigas do scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def preparar_base_modelo(df: pd.DataFrame, max_linhas: int = 15000) -> tuple[pd.DataFrame, pd.Series]:
    dados = df.copy()

    if len(dados) > max_linhas:
        dados = dados.sample(n=max_linhas, random_state=42)

    for coluna in FEATURES_NUMERICAS:
        if coluna not in dados.columns:
            dados[coluna] = 0
        dados[coluna] = pd.to_numeric(dados[coluna], errors="coerce").astype("float32")

    for coluna in FEATURES_CATEGORICAS:
        if coluna not in dados.columns:
            dados[coluna] = "Desconhecido"
        dados[coluna] = dados[coluna].astype(str).replace("nan", "Desconhecido").fillna("Desconhecido")

    dados = dados.dropna(subset=["atrasado"])
    y = dados["atrasado"].astype(bool)
    X = dados[FEATURES_NUMERICAS + FEATURES_CATEGORICAS]
    return X, y


def criar_pipeline() -> Pipeline:
    preprocessador = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), FEATURES_NUMERICAS),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", _one_hot_encoder()),
                    ]
                ),
                FEATURES_CATEGORICAS,
            ),
        ],
        sparse_threshold=0.3,
    )

    modelo = DecisionTreeClassifier(
        max_depth=7,
        min_samples_leaf=60,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline(steps=[("preprocessador", preprocessador), ("modelo", modelo)])


def treinar_modelo_atraso(df: pd.DataFrame, tamanho_teste: float = 0.25, max_linhas: int = 15000):
    X, y = preparar_base_modelo(df, max_linhas=max_linhas)

    if len(X) < 1000 or y.nunique() < 2:
        raise ValueError("Dados insuficientes para treinar o modelo com duas classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=tamanho_teste,
        random_state=42,
        stratify=y,
    )

    pipeline = criar_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metricas = {
        "Acuracia": accuracy_score(y_test, y_pred),
        "Acuracia balanceada": balanced_accuracy_score(y_test, y_pred),
        "Precisao atraso": precision_score(y_test, y_pred, zero_division=0),
        "Recall atraso": recall_score(y_test, y_pred, zero_division=0),
        "F1 atraso": f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, y_prob),
    }

    matriz = confusion_matrix(y_test, y_pred)
    relatorio = classification_report(
        y_test,
        y_pred,
        target_names=["No prazo", "Atrasado"],
        zero_division=0,
        output_dict=True,
    )

    importancia = extrair_importancias(pipeline)

    return {
        "metricas": metricas,
        "matriz_confusao": matriz,
        "relatorio": relatorio,
        "importancias": importancia,
        "total_treino": len(X_train),
        "total_teste": len(X_test),
        "total_amostra": len(X),
    }


def extrair_importancias(pipeline: Pipeline) -> pd.DataFrame:
    arvore = pipeline.named_steps["modelo"]
    preprocessador = pipeline.named_steps["preprocessador"]

    nomes_num = FEATURES_NUMERICAS
    nomes_cat = list(
        preprocessador
        .named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(FEATURES_CATEGORICAS)
    )
    nomes = np.array(nomes_num + nomes_cat)

    importancias = pd.DataFrame(
        {
            "feature": nomes,
            "importancia": arvore.feature_importances_,
        }
    )
    return importancias.sort_values("importancia", ascending=False).head(15)
