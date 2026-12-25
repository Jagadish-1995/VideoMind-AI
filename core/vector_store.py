
import re

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


CHROMA_DIRECTORY = "vector_db"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------------------------
# COLLECTION NAME GENERATOR
# --------------------------------------------------

def create_collection_name(video_id: str) -> str:

    safe_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        video_id
    )

    return f"video_{safe_id}"


# --------------------------------------------------
# EMBEDDINGS
# --------------------------------------------------

def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu"
        }
    )


# --------------------------------------------------
# BUILD VECTOR STORE
# --------------------------------------------------

def build_vector_store(
    transcript: str,
    video_id: str
) -> Chroma:

    if not transcript or not transcript.strip():

        raise ValueError(
            "Transcript cannot be empty."
        )

    if not video_id or not video_id.strip():

        raise ValueError(
            "Video ID cannot be empty."
        )

    print("\nBuilding Vector Store...")

    collection_name = create_collection_name(
        video_id
    )

    # Improved chunking configuration.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_text(
        transcript
    )

    if not chunks:

        raise ValueError(
            "No transcript chunks were generated."
        )

    docs = []

    for index, chunk in enumerate(chunks):

        docs.append(

            Document(
                page_content=chunk,

                metadata={
                    "chunk_index": index,
                    "video_id": video_id,
                    "source": "video_transcript"
                }
            )

        )

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIRECTORY
    )

    # Remove previous documents from this video.
    existing_data = vector_store.get()

    existing_ids = existing_data.get(
        "ids",
        []
    )

    if existing_ids:

        vector_store.delete(
            ids=existing_ids
        )

        print(
            f"Removed {len(existing_ids)} old documents."
        )

    # Generate stable document IDs.
    document_ids = [

        f"{video_id}_chunk_{index}"

        for index in range(len(docs))

    ]

    # Insert new transcript documents.
    vector_store.add_documents(
        documents=docs,
        ids=document_ids
    )

    print(
        f"Vector Store created with {len(docs)} documents."
    )

    print(
        f"Collection: {collection_name}"
    )

    return vector_store


# --------------------------------------------------
# LOAD EXISTING VECTOR STORE
# --------------------------------------------------

def load_vector_store(
    video_id: str
) -> Chroma:

    if not video_id or not video_id.strip():

        raise ValueError(
            "Video ID cannot be empty."
        )

    print("\nLoading existing Vector Store...")

    collection_name = create_collection_name(
        video_id
    )

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIRECTORY
    )

    count = vector_store._collection.count()

    if count == 0:

        raise ValueError(
            f"No documents found in collection: {collection_name}"
        )

    print(
        f"Loaded collection: {collection_name} "
        f"({count} documents)"
    )

    return vector_store


# --------------------------------------------------
# RETRIEVER
# --------------------------------------------------

def get_retriever(
    vector_store: Chroma,
    k: int = 8
):

    return vector_store.as_retriever(

        search_type="mmr",

        search_kwargs={

            "k": k,

            "fetch_k": 20,

            "lambda_mult": 0.5

        }

    )
