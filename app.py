import os
import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document
from pyvis.network import Network
import streamlit.components.v1 as components
from neo4j import GraphDatabase
import tempfile
import fitz
import re


st.set_page_config(page_title="Knowledge Graph Generator", layout="wide")
st.title("Knowledge Graph Generator")

llm_transformer = ChatOllama(model="llama3", temperature=0)
graph_transformer = LLMGraphTransformer(llm=llm_transformer)


neo4j_uri = "bolt://localhost:7687"
neo4j_user = "neo4j"
neo4j_password = "Password"
driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))


uploaded_files = st.file_uploader(
    "Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True
)


def extract_text_from_files(files):
    all_text = ""
    for file in files:
        if file.type == "application/pdf":
            doc = fitz.open(stream=file.read(), filetype="pdf")
            for page in doc:
                all_text += page.get_text()
        elif file.type == "text/plain":
            all_text += file.read().decode("utf-8", errors="ignore")
    return all_text.strip()


def extract_graph(text):
    documents = [Document(page_content=text)]
    return graph_transformer.convert_to_graph_documents(documents)


def draw_graph_from_graphdocs(graph_docs):
    net = Network(height="900px", width="100%", bgcolor="#080606", font_color="white", directed=True)
    nodes = graph_docs[0].nodes
    relationships = graph_docs[0].relationships

    node_dict = {node.id: node for node in nodes}
    valid_edges, valid_node_ids = [], set()

    for rel in relationships:
        if rel.source.id in node_dict and rel.target.id in node_dict:
            valid_edges.append(rel)
            valid_node_ids.update([rel.source.id, rel.target.id])

    for node_id in valid_node_ids:
        node = node_dict[node_id]
        net.add_node(str(node.id), label=str(node.id), title=str(node.type), group=str(node.type), shape="dot", size=20)

    for rel in valid_edges:
        label = str(rel.type).replace("_", " ").title()
        net.add_edge(str(rel.source.id), str(rel.target.id), label=label, font={"size": 10, "align": "middle"})

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.save_graph(tmp_file.name)
    return tmp_file.name


def push_graph_to_neo4j(graph_docs):
    with driver.session() as session:
        for node in graph_docs[0].nodes:
            normalized_id = str(node.id).lower().strip()
            session.run(
                """
                MERGE (n:Entity {normalized_id: $normalized_id})
                SET n.id = $id, 
                    n.type = $type
                """,
                id=str(node.id).strip(),
                type=str(node.type).strip(),
                normalized_id=normalized_id
            )

        for rel in graph_docs[0].relationships:
            safe_type = str(rel.type).replace(" ", "_").replace("-", "_").upper()
            session.run(
                f"""
                MATCH (a:Entity {{normalized_id: $source_norm}}), 
                      (b:Entity {{normalized_id: $target_norm}})
                MERGE (a)-[:{safe_type}]->(b)
                """,
                source_norm=str(rel.source.id).lower().strip(),
                target_norm=str(rel.target.id).lower().strip()
            )


def generate_cypher_from_question(question):
    """
    Generate a Cypher query that respects your Neo4j schema:
    - All nodes are :Entity
    - Node properties: id (case-sensitive), type (Title Case)
    - Relationships: ALL CAPS
    - No RETURN *
    """
    prompt = f"""
    Convert the following natural language question into a Cypher query.

    Schema rules:
    - All nodes have label :Entity
    - Node properties:
        - id: exact identifier (case-sensitive)
        - type: category in Title Case (e.g., Person, Job, Organization)
    - Relationships are ALL CAPS (e.g., WORKED_AS, FRIENDS_WITH)
    - Always match nodes with both id and type when possible
      e.g: MATCH (a:Entity {{id: "teacher", type: "Job"}})
    - Always write MATCH clauses with variables (e.g., MATCH (p:Entity {{id: "John", type: "Person"}}))
    - Never use RETURN * — always explicitly list variables
    - Ensure there is at least one variable in RETURN
    - Do not include explanations or extra text — output only the Cypher query
    - Do not wrap output in code fences

    Question: {question}
    """

    response = llm_transformer.invoke(prompt)

    
    cypher_query = str(getattr(response, "content", response)).strip()

    
    cypher_query = re.sub(r"\[:([a-zA-Z0-9_]+)\]", lambda m: f"[:{m.group(1).upper()}]", cypher_query)

    
    match_vars = re.findall(r"\(([a-z])[:)]", cypher_query)
    if match_vars:
        var_str = ", ".join(sorted(set(match_vars)))
        cypher_query = re.sub(r"RETURN\s+.*", f"RETURN {var_str}", cypher_query) if "RETURN" in cypher_query.upper() else cypher_query + f"\nRETURN {var_str}"

    return cypher_query



def run_cypher_query_and_format(query, question):
    with driver.session() as session:
        result = session.run(query)
        data = [record.data() for record in result]

    if not data:
        return "No matching results found."

    format_prompt = f"""
    The user asked: "{str(question)}"
    Here are the results: {str(data)}
    Summarize them.
    """
    llm_response = llm_transformer.invoke(format_prompt)
    return str(getattr(llm_response, "content", llm_response)).strip()


if uploaded_files:
    text = extract_text_from_files(uploaded_files)
    if st.button("Generate Graph") and text:
        with st.spinner("Generating knowledge graph..."):
            try:
                graph_docs = extract_graph(text)
                if graph_docs and graph_docs[0].nodes:
                    html_path = draw_graph_from_graphdocs(graph_docs)
                    push_graph_to_neo4j(graph_docs)
                    st.session_state["graph_html"] = html_path
                    st.success("Graph generated and saved to Neo4j")
                else:
                    st.warning("No graph data could be extracted.")
            except Exception as e:
                st.error(f"Error: {e}")

    if "graph_html" in st.session_state:
        components.html(
            open(st.session_state["graph_html"], 'r', encoding='utf-8').read(),
            height=650, width=1200
        )

    user_question = st.text_input("Ask a question about the graph")
    if user_question:
        cypher_query = generate_cypher_from_question(user_question)
        st.code(cypher_query, language="cypher")
        if "MATCH" not in cypher_query.upper():
            st.error("Invalid query.")
        elif st.button("Run Query"):
            try:
                answer = run_cypher_query_and_format(cypher_query, user_question)
                st.markdown(f"**Answer:** {answer}")
            except Exception as e:
                st.error(f"Query failed: {e}")
