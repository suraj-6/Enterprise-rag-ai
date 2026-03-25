# # ingestion/loader.py
# import os
# from langchain_community.document_loaders import DirectoryLoader
# from langchain_community.document_loaders import PyPDFLoader

# def load_documents():
#     """
#     Loads all PDFs from raw_docs folder.
#     PyPDFLoader auto-adds metadata: source (filepath) and page (0-indexed).
#     We normalize both so citations are clean and human-friendly.
#     """

#     loader = DirectoryLoader(
#         "data/raw_docs",
#         glob="*.pdf",
#         loader_cls=PyPDFLoader
#     )

#     documents = loader.load()

#     # Normalize metadata on every chunk for clean citations
#     for doc in documents:
#         # Strip full path → keep just filename e.g. "doc1.pdf"
#         doc.metadata["source"] = os.path.basename(doc.metadata.get("source", "unknown"))
#         # Convert 0-indexed page → 1-indexed (page 0 becomes page 1)
#         doc.metadata["page"] = doc.metadata.get("page", 0) + 1

#     return documents 
# ingestion/loader.py

# import os                  # os lets us walk the folder and inspect file extensions
# from langchain_community.document_loaders import (
#     PyPDFLoader,           # handles .pdf files — extracts text page by page
#     Docx2txtLoader,        # handles .docx files — extracts plain text from Word docs
#     TextLoader,            # handles .txt files — reads raw text files
# )


# def load_documents(data_path: str = "data/raw_docs") -> list:
#     """
#     Scans the data/raw_docs folder and loads ALL supported file types:
#       - .pdf  → PyPDFLoader   (adds metadata: source, page number)
#       - .docx → Docx2txtLoader (adds metadata: source)
#       - .txt  → TextLoader    (adds metadata: source)

#     Returns a flat list of LangChain Document objects.
#     Each Document has:
#       - page_content : the text of that chunk/page
#       - metadata     : dict with at least {"source": "filename.ext"}
#     """

#     all_documents = []   # we'll collect every loaded document into this list

#     # os.listdir returns all filenames inside the data folder
#     # e.g. ["doc1.pdf", "notes.txt", "policy.docx"]
#     for filename in os.listdir(data_path):

#         # Build the full file path by joining folder + filename
#         # e.g. "data/raw_docs" + "doc1.pdf" → "data/raw_docs/doc1.pdf"
#         filepath = os.path.join(data_path, filename)

#         # Skip anything that isn't a file (e.g. subfolders)
#         if not os.path.isfile(filepath):
#             continue

#         # Extract the file extension in lowercase so matching is case-insensitive
#         # e.g. "DOC1.PDF" → ".pdf"  so it still gets picked up
#         ext = os.path.splitext(filename)[1].lower()

#         try:
#             # ── PDF ──────────────────────────────────────────────────────────
#             if ext == ".pdf":
#                 # PyPDFLoader splits the PDF into one Document per page
#                 # metadata automatically includes: source (filepath) and page (0-indexed)
#                 loader = PyPDFLoader(filepath)

#             # ── DOCX ─────────────────────────────────────────────────────────
#             elif ext == ".docx":
#                 # Docx2txtLoader reads the entire Word document as one Document
#                 # metadata includes: source (filepath)
#                 # Note: it strips formatting and keeps plain text only
#                 loader = Docx2txtLoader(filepath)

#             # ── TXT ──────────────────────────────────────────────────────────
#             elif ext == ".txt":
#                 # TextLoader reads the entire .txt file as one Document
#                 # encoding="utf-8" handles special characters properly
#                 # metadata includes: source (filepath)
#                 loader = TextLoader(filepath, encoding="utf-8")

#             else:
#                 # Skip unsupported file types (.xlsx, .png, .csv etc.)
#                 # Print a notice so we know what was skipped
#                 print(f"  Skipping unsupported file: {filename}")
#                 continue

#             # loader.load() returns a list of Document objects
#             # For PDFs this is one Document per page
#             # For DOCX/TXT this is usually one Document for the whole file
#             docs = loader.load()

#             # ── Normalize metadata ────────────────────────────────────────────
#             # We clean up metadata on every document so citations are consistent
#             for doc in docs:
#                 # Strip the full path → keep just the filename
#                 # e.g. "data/raw_docs/doc1.pdf" → "doc1.pdf"
#                 doc.metadata["source"] = os.path.basename(
#                     doc.metadata.get("source", filename)
#                 )

#                 # Normalize page number:
#                 # PDFs come with 0-indexed page numbers → convert to 1-indexed
#                 # DOCX and TXT don't have page numbers → default to 1
#                 if "page" in doc.metadata:
#                     doc.metadata["page"] = doc.metadata["page"] + 1
#                 else:
#                     doc.metadata["page"] = 1

#             # Add this file's documents to the main list
#             all_documents.extend(docs)

#             print(f"  Loaded: {filename} ({len(docs)} chunk(s))")

#         except Exception as e:
#             # If a single file fails, log the error and continue
#             # This prevents one bad file from crashing the whole ingestion
#             print(f"  Error loading {filename}: {e}")
#             continue

#     # Summary log so we know what was loaded before the RAG chain runs
#     print(f"\n Total documents loaded: {len(all_documents)} chunks "
#           f"from {data_path}\n")

#     return all_documents  
# ingestion/loader.py

import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)


def load_documents(data_path: str = "data/raw_docs") -> list:
    """
    Scans the data/raw_docs folder and loads ALL supported file types:
      - .pdf  → PyPDFLoader
      - .docx → Docx2txtLoader
      - .txt  → TextLoader
    """

    all_documents = []

    for filename in os.listdir(data_path):

        filepath = os.path.join(data_path, filename)

        if not os.path.isfile(filepath):
            continue

        # Skip Word temporary lock files — created automatically when
        # a .docx is currently open in Microsoft Word.
        # They start with ~$ and are not valid documents.
        if filename.startswith("~$"):
            continue

        ext = os.path.splitext(filename)[1].lower()

        try:
            if ext == ".pdf":
                loader = PyPDFLoader(filepath)

            elif ext == ".docx":
                loader = Docx2txtLoader(filepath)

            elif ext == ".txt":
                loader = TextLoader(filepath, encoding="utf-8")

            else:
                print(f"  Skipping unsupported file: {filename}")
                continue

            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = os.path.basename(
                    doc.metadata.get("source", filename)
                )
                if "page" in doc.metadata:
                    doc.metadata["page"] = doc.metadata["page"] + 1
                else:
                    doc.metadata["page"] = 1

            all_documents.extend(docs)
            print(f"  Loaded: {filename} ({len(docs)} chunk(s))")

        except Exception as e:
            print(f"  Error loading {filename}: {e}")
            continue

    print(f"\n Total documents loaded: {len(all_documents)} chunks from {data_path}\n")

    return all_documents