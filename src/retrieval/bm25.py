"""
BM25 retrieval system
Contains the retrieve() function, which retrieves documents for a given query using the BM25 algorithm.
"""

import math

from src.retrieval import index


def retrieve(query: str, preprocessing: str, k: int, k_1: float = 1.2, b: float = 0.75) -> dict:
    """
    Retrieves documents that match the given query from the given index
    Returns a dictionary with the top-k retrieval results, sorted descending by score

    Args:
        query (str): The query to search for; assumes the preprocessing has already been applied to the query
        preprocessing (str): The preprocessing option used to create the index
        k (int): The number of results to return
        k_1 (float): The k_1 parameter for BM25
        b (float): The b parameter for BM25
    
    Returns:
        dict: A dictionary containing document IDs as keys with their scores as values
    """

    loaded = index.load(preprocessing)

    docs = {}
    average_doc_length = index.get_average_document_length(loaded)
    terms = index.split_words(query)
    for term in terms:
        tf_map = index.get_term_frequency(loaded, term)
        docs_with_term = len(tf_map)
        idf = math.log((index.get_num_documents(loaded) - docs_with_term + 0.5) / (docs_with_term + 0.5) + 1)
        for doc_id, count in tf_map.items():
            term_score = idf * (count * (k_1 + 1)) / (count + k_1 * (1 - b + b * index.get_document_length(loaded, doc_id) / average_doc_length))
            if doc_id not in docs:
                docs[doc_id] = 0
            docs[doc_id] += term_score

    return dict(sorted(docs.items(), key=lambda item: item[1], reverse=True)[:k])
