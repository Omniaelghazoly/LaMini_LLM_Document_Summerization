#  Document Summarization App

A simple **Streamlit web app** for summarizing PDF documents using **HuggingFace Transformers** and **LangChain**.  
This app allows you to upload a PDF, preview it in the browser, extract its text, and generate a concise summary.  

**Runs locally on your CPU** — no GPU required!  
The app uses a lightweight model (`LaMini-Flan-T5`) so you can run it smoothly on a standard laptop or PC.  
If you have a GPU available, it will use it automatically for faster processing.



## Features
- Upload and preview **PDF documents** directly in the browser.
- Summarize documents using **LaMini-Flan-T5** (lightweight T5 model).
- Control **summary length** with sliders .
- Automatic text splitting for long PDFs using **LangChain**.
- (Optional) OCR support with `txtai` for scanned/image PDFs.
- **CPU-friendly**: No special hardware needed.

## Streamlit APP
![app Screenshot](app.jpeg)


## Installation

Clone this repository:
```bash
git clone https://github.com/Omniaelghazoly/LaMini_LLM_Document_Summerization.git
cd LaMini_LLM_Document_Summerization


Run the Streamlit app:
```
streamlit run app.py
```
