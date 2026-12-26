# Chat with Your Textbook

A Streamlit app that lets users upload a PDF textbook/chapter and search it with questions. It returns relevant passages with page numbers.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload `app.py`` and `requirements.txt` to a GitHub repository.
2. Open https://share.streamlit.io/
3. Choose the repository, branch `main`, and main file `app.py`.
4. Deploy.

## No API required
This app uses local PDF text extraction and TF-IDF text matching. It does not use an AI API and does not generate free-form answers. It retrieves relevant textbook passages and shows their page numbers.

## Limitations
- Best with text-based PDFs.
- Scanned/image-only PDFs need OCR and are not supported in this starter version.
- Matching is based on word relevance, so try rephrasing a question if results are weak.
