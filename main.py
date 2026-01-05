import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone

load_dotenv()

st.set_page_config(page_title="Bulut Tabanlı RAG Asistanı", layout="wide")

st.title("☁️ Cloud Computing: Groq & Pinecone RAG Sistemi")
st.markdown("""
Bu sistem **Groq** (Hızlı LLM) ve **Pinecone** (Bulut Hafıza) teknolojilerini kullanarak
yüklediğiniz PDF dokümanları üzerinden sorularınızı cevaplar.
""")

groq_api_key = os.getenv("GROQ_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")

with st.sidebar:
    st.header("🔑 API Durumu")
    if groq_api_key:
        st.success("✅ Groq API Key yüklendi")
    else:
        st.error("❌ Groq API Key bulunamadı (.env dosyasını kontrol edin)")
    
    if pinecone_api_key:
        st.success("✅ Pinecone API Key yüklendi")
    else:
        st.error("❌ Pinecone API Key bulunamadı (.env dosyasını kontrol edin)")
    
    st.divider()
    st.markdown("**Sistem Mimarisi:**")
    st.markdown("1. **LLM:** Groq (Llama 3.3 70B)")
    st.markdown("2. **Embeddings:** HuggingFace (all-MiniLM-L6-v2)")
    st.markdown("3. **Vector DB:** Pinecone (Serverless)")


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def rag_kurulumu_yap(uploaded_file):
    """
    Bu fonksiyon PDF'i işler, parçalar ve Bulut Veritabanına (Pinecone) yükler.
    """
    if not groq_api_key or not pinecone_api_key:
        st.error("Lütfen .env dosyasına API anahtarlarını ekleyin.")
        return None

    # 1. PDF Dosyasını Geçici Olarak Kaydet ve Oku
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    os.remove(tmp_path) 
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    embeddings = get_embeddings()

    index_name = "rag-demo" 
    
    vectorstore = PineconeVectorStore.from_documents(
        documents=splits,
        embedding=embeddings,
        index_name=index_name
    )
    
    st.success(f"✅ Başarılı! {len(splits)} parça Pinecone bulut veritabanına yüklendi.")
    return vectorstore

def cevap_uret(vectorstore, soru):
    """
    Kullanıcı sorusuna göre veritabanından bilgi çeker ve Groq'a yorumlatır.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    alakali_dokumanlar = retriever.invoke(soru)
    
    with st.expander("🔍 Bulunan Doküman Parçaları (Debug)"):
        for i, doc in enumerate(alakali_dokumanlar, 1):
            st.markdown(f"**Parça {i}:**")
            st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
            st.divider()
    
    context_text = "\n\n".join([doc.page_content for doc in alakali_dokumanlar])

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.4)
    
    prompt = f"""
    Sen yardımcı bir asistansın. Aşağıdaki bağlam (context) bilgisini kullanarak soruyu cevapla.
    Eğer cevap bağlamda yoksa "Bu bilgi dokümanda yer almıyor" de.
    
    Bağlam:
    {context_text}
    
    Soru: {soru}
    """
    
    
    response = llm.invoke(prompt)
    return response.content

if not groq_api_key or not pinecone_api_key:
    st.warning("⚠️ Lütfen `.env` dosyasına API anahtarlarınızı ekleyin:")
    st.code("""GROQ_API_KEY=your_groq_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here""", language="bash")
    st.stop()

uploaded_file = st.file_uploader("PDF Dosyanızı Yükleyin", type="pdf")

if uploaded_file is not None:
    if st.button("Veriyi İşle ve Pinecone'a Yükle"):
        with st.spinner("Bulut veritabanına yükleniyor..."):
            vectorstore = rag_kurulumu_yap(uploaded_file)
            st.session_state.vectorstore = vectorstore

# Sohbet Ekranı
if "vectorstore" in st.session_state:
    soru = st.chat_input("Doküman hakkında bir soru sorun...")
    
    if soru:
        # Kullanıcı Mesajı
        with st.chat_message("user"):
            st.write(soru)
            
        # Asistan Cevabı
        with st.chat_message("assistant"):
            with st.spinner("Groq düşünüyor..."):
                cevap = cevap_uret(st.session_state.vectorstore, soru)
                st.write(cevap)