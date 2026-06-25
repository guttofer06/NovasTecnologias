"""
app.py
------------------------------------------------------------
Dashboard Streamlit - Analise de Dados Olist

"""
import matplotlib.pyplot as plt
import streamlit as st

import graficos
import metricas
from modelo import treinar_modelo_atraso
from utils import (
    aplicar_filtros,
    carregar_dados,
    lista_anos,
    lista_categorias,
    lista_estados,
    lista_pagamentos,
)

st.set_page_config(
    page_title="Dashboard Olist - Analise de Dados",
    page_icon="📦",
    layout="wide",
)


@st.cache_data(show_spinner=False, max_entries=1)
def carregar_base():
    return carregar_dados()


def moeda(valor):
    return f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def percentual(valor):
    return f"{valor:.2f}%".replace(".", ",")


def mostrar_figura(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)



def main():
    st.title("📦 Analise de Dados Olist")
    st.caption("Projeto de Analise de Dados e Solucao de Problemas com Python")
    st.info("Todos os graficos abaixo são gerados dinamicamente por codigo Python com Matplotlib, a partir dos filtros selecionados.")

    df = carregar_base()

    st.sidebar.header("Filtros")
    opcoes_anos = lista_anos(df)
    anos = st.sidebar.multiselect("Ano da compra", options=opcoes_anos, default=opcoes_anos)
    estados = st.sidebar.multiselect("Estado do cliente", options=lista_estados(df))
    categorias = st.sidebar.multiselect("Categoria do produto", options=lista_categorias(df))
    pagamentos = st.sidebar.multiselect("Metodo de pagamento", options=lista_pagamentos(df))
    filtro_atraso = st.sidebar.selectbox("Situacao da entrega", ["Todos", "No prazo", "Atrasado"])

    atrasado = None
    if filtro_atraso == "No prazo":
        atrasado = False
    elif filtro_atraso == "Atrasado":
        atrasado = True

    dados = df[df["ano_compra"].isin(anos)] if anos else df
    dados = aplicar_filtros(
        dados,
        estados=estados,
        categorias=categorias,
        pagamento=pagamentos,
        atrasado=atrasado,
    )

    if dados.empty:
        st.warning("Nenhum dado encontrado para os filtros selecionados.")
        return

    aba_visao, aba_financeiro, aba_logistica, aba_modelo, aba_dados = st.tabs(
        ["Visão geral", "Financeiro", "Logistica e satisfação", "Modelo ML", "Dados"]
    )

    with aba_visao:
        st.subheader("Problema de negócio")
        st.write(
            "O objetivo é entender quais estados, categorias e caracteristicas logisticas "
            "concentram receita, atrasos e impacto na satisfacao dos clientes da Olist. "
            "A analise ajuda a priorizar mercados, produtos e gargalos operacionais."
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Pedidos", f"{metricas.total_pedidos(dados):,}".replace(",", "."))
        col2.metric("Receita", moeda(metricas.receita_total(dados)))
        col3.metric("Ticket medio", moeda(metricas.ticket_medio(dados)))
        col4.metric("Nota media", f"{metricas.nota_media(dados):.2f}".replace(".", ","))

        col5, col6, col7, col8 = st.columns(4)
        col5.metric("Frete medio", moeda(metricas.frete_medio(dados)))
        col6.metric("Dias medios de entrega", f"{metricas.dias_medios_entrega(dados):.1f}".replace(".", ","))
        col7.metric("Pedidos atrasados", percentual(metricas.percentual_atraso(dados)))
        col8.metric("Categoria lider", metricas.categoria_mais_vendida(dados))

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            mostrar_figura(graficos.grafico_receita_estado(dados))
        with col_b:
            mostrar_figura(graficos.grafico_categorias(dados))

    with aba_financeiro:
        st.subheader("Analise financeira")
        col_a, col_b = st.columns(2)
        with col_a:
            mostrar_figura(graficos.grafico_receita_mes(dados))
        with col_b:
            mostrar_figura(graficos.grafico_pagamentos(dados))

        col_c, col_d = st.columns(2)
        with col_c:
            mostrar_figura(graficos.grafico_receita_categoria(dados))
        with col_d:
            mostrar_figura(graficos.grafico_ticket_estado(dados))

        st.info(
            "Insight: a receita é concentrada em poucos estados e categorias. "
            "Esse padrao permite priorizar campanhas e monitorar dependencias regionais."
        )

    with aba_logistica:
        st.subheader("Logistica e satisfacao")
        col_a, col_b = st.columns(2)
        with col_a:
            mostrar_figura(graficos.grafico_atraso_estado(dados))
        with col_b:
            mostrar_figura(graficos.grafico_atraso_review(dados))

        col_c, col_d = st.columns(2)
        with col_c:
            mostrar_figura(graficos.grafico_entrega_categoria(dados))
        with col_d:
            correlacao = dados[["price", "freight_value", "payment_value", "dias_entrega", "review_score"]].corr()
            st.dataframe(correlacao.style.format("{:.2f}"), use_container_width=True)

        st.info(
            "Insight: atrasos tendem a reduzir a nota media dos clientes. "
            "Acompanhamento por estado e categoria ajuda a localizar gargalos de entrega."
        )

    with aba_modelo:
        st.subheader("Modelo preditivo: previsao de atraso")
        st.write(
            "Foi treinada uma arvore de decisao com Scikit-learn para estimar se um pedido "
            "pode atrasar usando atributos conhecidos no momento da compra, como estado, "
            "categoria, valor, frete, prazo estimado e forma de pagamento."
        )
        st.caption(
            "Para evitar erro de memoria, o modelo nao treina automaticamente. "
            "Ao clicar no botao, ele usa no maximo 15.000 linhas dos dados filtrados."
        )

        if len(dados) < 1000 or dados["atrasado"].nunique() < 2:
            st.warning("Selecione pelo menos 1.000 pedidos contendo casos atrasados e no prazo para treinar o modelo.")
        elif st.button("Treinar modelo agora"):
            with st.spinner("Treinando modelo com amostra otimizada..."):
                resultado = treinar_modelo_atraso(dados, max_linhas=15000)

            st.success(
                f"Modelo treinado com amostra de {resultado['total_amostra']:,} pedidos.".replace(",", ".")
            )
            m = resultado["metricas"]
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Acuracia", percentual(m["Acuracia"] * 100))
            col2.metric("Acuracia balanceada", percentual(m["Acuracia balanceada"] * 100))
            col3.metric("Recall atraso", percentual(m["Recall atraso"] * 100))
            col4.metric("ROC AUC", f"{m['ROC AUC']:.3f}".replace(".", ","))

            col_a, col_b = st.columns(2)
            with col_a:
                mostrar_figura(graficos.grafico_matriz_confusao(resultado["matriz_confusao"]))
            with col_b:
                mostrar_figura(graficos.grafico_importancia_variaveis(resultado["importancias"], top_n=10))

            with st.expander("Ver tabela das variaveis mais importantes"):
                st.dataframe(resultado["importancias"], use_container_width=True, hide_index=True)

            st.caption(
                "Limitacao: a base tem desbalanceamento, pois poucos pedidos atrasam. "
                "Por isso o recall de atraso e mais relevante que a acuracia simples."
            )
        else:
            st.info("Clique no botao acima somente quando quiser executar a etapa de Machine Learning.")

    with aba_dados:
        st.subheader("Base tratada")
        st.write(f"Linhas apos filtros: {len(dados):,}".replace(",", "."))
        st.dataframe(dados.head(300), use_container_width=True)
        st.caption("Para economizar memoria, a tela mostra 300 linhas. A base completa usada pelo app esta anexada na pasta dataset.")

        amostra_csv = dados.head(5000).to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            label="Baixar amostra filtrada em CSV (ate 5.000 linhas)",
            data=amostra_csv,
            file_name="amostra_filtrada_olist.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
