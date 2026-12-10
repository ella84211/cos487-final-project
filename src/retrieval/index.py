"""
Creates inverted indexes for the selected preprocessing approaches. 
Writes to the directory specified by the --index_dir flag, or to data/indexes/ by default. 
Force rebuild can be enabled with the --force flag. 
Preprocessing approaches can be selected with the --approaches flag, or all six will be built by default. 
The cleaned data file must be specified with the --cleaned_data flag. The default cleaned data file is data/clean/answers.jsonl. 

by_detex, by_llm, with_context, and without_context are indexed with load(). That drops the formulas
from the cleaned file and appends the saved {id: text} translation file. The translation files default to
data/translations/by_detex.json, data/translations/by_llm.json,
data/semantic_descriptions/semantic_desc_with_context.json, and
data/semantic_descriptions/semantic_desc_no_context.json.

Example usage:
    python -m src.retrieval.index --force --approaches by_detex without_context with_latex

The following functions load and use the indexes:
    build(preprocessing)                                            # Builds one inverted index.
    load(preprocessing) -> dict                                     # Loads one inverted index. A different option drops the previous one first.
    release()                                                       # Drops the loaded index and returns its memory.
    get_term_frequency(index: dict, term: str) -> dict              # Returns the term frequency for the specified term across all documents.
    get_document_length(index: dict, docid: str) -> int | None      # Returns the length of the specified document, or None if the document is not found.
    get_num_documents(index: dict) -> int                           # Returns the total number of documents in the index.
    get_average_document_length(index: dict) -> float               # Returns the average document length in the index.
"""


import ctypes
import gc
import json
import os
import argparse
import time
import nltk

from pathlib import Path
from tqdm import tqdm
from nltk.corpus import stopwords

from src.preprocessing.baseline import with_latex, without_latex
from src import utils
from src.utils import CLEANED_ANSWERS, TRANSLATION_DIR, INDEX_DIR, INDEX_MAP

TRANSLATION_MAP = {
    "by_detex": TRANSLATION_DIR / "by_detex.json",
    "by_llm": TRANSLATION_DIR / "by_llm.json",
    "without_context": TRANSLATION_DIR / "semantic_desc_no_context.json",
    "with_context": TRANSLATION_DIR / "semantic_desc_with_context.json",
    "with_latex": with_latex,
    "without_latex": without_latex,
}

nltk_data_dir = Path.home() / ".cache" / "cos487-nltk"
nltk_data_dir.mkdir(parents=True, exist_ok=True)
nltk_data_dir.chmod(0o700)

nltk.data.path.insert(0, str(nltk_data_dir))

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    success = nltk.download(
        "stopwords",
        download_dir=str(nltk_data_dir),
        quiet=True,
        raise_on_error=True,
    )
    if not success:
        raise RuntimeError("Could not download NLTK stopwords")

stop_words = set(stopwords.words("english"))
punctuation = ".,!?;:()[]{}\"'"


def split_words(text: str) -> list[str]:
    """Split a string into words, removing punctuation and whitespace."""

    return [
        word.strip(punctuation)
        for word in text.lower().split()
        if word.strip(punctuation)
        and word.strip(punctuation) not in stop_words
    ]


def build(preprocessing: str, force_rebuild: bool=False):
    """Build an inverted index for one preprocessing option."""
    if preprocessing not in INDEX_MAP:
        raise ValueError(f"Invalid preprocessing option: {preprocessing}. Must be one of {list(TRANSLATION_MAP.keys())}")
    index_path = INDEX_MAP[preprocessing]
    if os.path.exists(index_path) and not force_rebuild:
        print(f"Index file {index_path} already exists. Skipping index build.")
        return
    
    start = time.time()
    document_lengths = {}
    terms = {}
    index = {
        "doc_lens": document_lengths,
        "terms": terms,
    }
    if preprocessing in ("with_latex", "without_latex"):
        if not CLEANED_ANSWERS.exists():
            raise FileNotFoundError(f"Cleaned data not found. Run `src/preprocessing/clean.py` prior to indexing.")
        data = TRANSLATION_MAP[preprocessing](CLEANED_ANSWERS)

    else:
        data = utils.load(translations=TRANSLATION_MAP[preprocessing])

    for docid, text in tqdm(data.items(), desc=f"Building {preprocessing} index"):
        words = split_words(text)
        document_lengths[docid] = len(words)
        for word in words:
            if word not in terms:
                terms[word] = {}
            if docid not in terms[word]:
                terms[word][docid] = 0
            terms[word][docid] += 1

    num_docs = len(document_lengths)
    avg_doc_len = sum(document_lengths.values()) / num_docs if num_docs > 0 else 0.0
    index["num_docs"] = num_docs
    index["avg_doc_len"] = avg_doc_len

    with open(index_path, "w", encoding="utf-8") as file:
        json.dump(index, file, indent=4)
    print(f"Built {preprocessing} index, saved to {index_path}")
    print(f"Time taken: {(time.time() - start) / 60:.2f} minutes\n")


# One index at a time. BM25 and TF-IDF share it, and the previous one is
# released before a different representation is read.
_loaded_name: str | None = None
_loaded_index: dict | None = None


def release() -> None:
    """Drop the loaded index and return its memory to the OS."""
    global _loaded_name, _loaded_index
    _loaded_name = None
    _loaded_index = None
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def load(preprocessing: str) -> dict:
    """Load the inverted index for one preprocessing option.

    The most recently loaded index stays in memory so repeated queries reuse it.
    Asking for a different option drops that index before the next file is read.
    """
    global _loaded_name, _loaded_index
    if preprocessing == _loaded_name and _loaded_index is not None:
        return _loaded_index
    if preprocessing not in INDEX_MAP:
        raise ValueError(f"Invalid preprocessing option: {preprocessing}. Must be one of {list(TRANSLATION_MAP.keys())}")
    index_path = INDEX_MAP[preprocessing]
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index file {index_path} does not exist. Please build the index first.")

    release()
    print(f"Loading index for preprocessing option '{preprocessing}'...")
    with open(index_path, "r", encoding="utf-8") as file:
        loaded = json.load(file)
    _loaded_name = preprocessing
    _loaded_index = loaded
    return loaded


def get_term_frequency(index: dict, term: str) -> dict:
    """Gets the term frequency for a given term from the inverted index"""
    if term not in index["terms"]:
        return {}
    return index["terms"][term]


def get_document_length(index: dict, docid: str) -> int | None:
    """Gets the length of a document in the inverted index, or None if the document is not found."""
    return index["doc_lens"].get(docid, None)


def get_num_documents(index: dict) -> int:
    """Gets the number of documents in the given inverted index"""
    return index["num_docs"]


def get_average_document_length(index: dict) -> float:
    """Gets the average document length in the given inverted index"""
    return index["avg_doc_len"]


def main():
    """Main function to build the indexes for both paragraph and paper levels, with and without stemming."""
    approaches = list(TRANSLATION_MAP.keys())
    parser = argparse.ArgumentParser(description="Build inverted indexes for the corpus.")
    parser.add_argument("--force", action="store_true", help="Force rebuild of indexes even if they already exist.")

    parser.add_argument(
        "--approaches",
        nargs="+",
        choices=approaches,
        default=approaches,
        help=(
            "Models to run. Choose one or more: "
            f"{', '.join(approaches)}. "
            "Default: all six."
        ),
    )

    args = parser.parse_args()
    
    os.makedirs(INDEX_DIR, exist_ok=True)
    for preprocessing in args.approaches:
        build(preprocessing, force_rebuild=args.force)


if __name__ == "__main__":
    main()
