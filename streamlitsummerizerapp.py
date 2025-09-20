import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration, pipeline
from txtai.pipeline import Textractor
import tempfile, os, base64
import torch


@st.cache_resource
def load_model():
    checkpoint = "LaMini-Flan-T5-248M"
    tokenizer = T5Tokenizer.from_pretrained(checkpoint)
    model = T5ForConditionalGeneration.from_pretrained(
        checkpoint, device_map="auto", torch_dtype=torch.float32
    )
    summarizer = pipeline("summarization", model=model, tokenizer=tokenizer)
    return summarizer

@st.cache_resource
def load_ocr():
    return Textractor()


def display_pdf(file_path: str):
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode("utf-8")
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)



def extract_text(file_path: str):
    try:
        loader = PyPDFLoader(file_path)
        pages = loader.load_and_split()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = splitter.split_documents(pages)
        combined = " ".join([doc.page_content for doc in texts])
        return combined.strip()
    except Exception:
        return None
    


def extract_text_with_ocr(file_path: str):
    ocr = load_ocr()
    return ocr(file_path)


def summarize_large_text(text: str, summarizer, max_length=500, min_length=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
    chunks = splitter.split_text(text)
    
    summaries = []
    for i, chunk in enumerate(chunks):
        with st.spinner(f"Summarizing chunk {i+1}/{len(chunks)}..."):
            try:
                summary = summarizer(chunk, max_length=max_length, min_length=min_length, truncation=True)[0]['summary_text']
                summaries.append(summary)
            except Exception as e:
                summaries.append(f"[Error in chunk {i+1}: {e}]")
    
    
    if len(summaries) > 1:
        combined = " ".join(summaries)
        with st.spinner("Combining summaries..."):
            final_summary = summarizer(combined, max_length=max_length, min_length=min_length, truncation=True)[0]['summary_text']
        return final_summary
    else:
        return summaries[0] if summaries else "No summary generated."


st.set_page_config(layout="wide")
st.title("📄 Document Summarization App")

uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])
col1, col2 = st.columns(2)

with col1:
    max_len = st.slider("Max Summary Length", 100, 1000, 500, step=50)

with col2:
    min_len = st.slider("Min Summary Length", 10, 300, 50, step=10)


if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    if st.button("Summarize"):
        col1, col2 = st.columns(2)
        summarizer = load_model()

        with col1:
            st.markdown("### 📄 Uploaded PDF:")
            display_pdf(tmp_path)

            st.markdown("### 📄 Extracting Text...")
            extracted_text = extract_text(tmp_path)
            if not extracted_text:
                st.warning(" Failed to extract text. Trying OCR...")
                extracted_text = extract_text_with_ocr(tmp_path)

            if extracted_text:
                st.text_area("Extracted Text", extracted_text[:3000] + "...", height=300)
            else:
                st.error(" Couldn't extract text from the document.")
        
        with col2:
            if extracted_text:
                st.markdown("### Summary:")
                try:
                    summary = summarize_large_text(extracted_text, summarizer, max_len, min_len)
                    st.success(summary)

                    # ✅ Download Button
                    st.download_button(
                        label="⬇️ Download Summary",
                        data=summary,
                        file_name="summary.txt",
                        mime="text/plain"
                    )
                except Exception as e:
                    st.error(f"Summarization failed: {e}")
        
    # Clean up
    os.remove(tmp_path)
