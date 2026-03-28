from src.Retriever.sparseRetriever import BM25Retriever

import argparse, os
API_KEY = os.getenv("OPENAI_API_KEY")

TYPE = {"gpt", "st"}
RETRIEVER_TYPES = {"dense", "sparse", "bm25", "hybrid"}

def main(args):
    retriever_type = args.retriever_type.lower()
    model = None
    DenseRetriever = None
    HybridRetriever = None

    # Dense and hybrid retrieval require an embedder model; sparse BM25 does not.
    if retriever_type in {"dense", "hybrid"}:
        from src.Retriever.denseRetriever import DenseRetriever
        from src.Retriever.hybridRetriever import HybridRetriever

        model_name = args.emb_type
        if model_name == "gpt":
            from src.Embedder.GPTEmbedder import GPTEmbedder
            model = GPTEmbedder(api_key=API_KEY)
        elif model_name == "st":
            if not args.emb_name:
                raise ValueError("Please specify the name of the sentence-transformers model to use.")

            try:
                from src.Embedder.STEmbedder import STEmbedder
                model = STEmbedder(model_name=args.emb_name)
            except ModuleNotFoundError as e:
                if getattr(e, "name", None) == "torch":
                    raise ModuleNotFoundError(
                        "torch is required for --emb_type st. Install it in your active environment, "
                        "or switch to --emb_type gpt."
                    ) from e
                raise
            except Exception as e:
                print("Error loading sentence-transformers model: ", e)
                raise
    
    query_path = args.query_path
    embedding_dir = args.embedding_dir
    chunks_dir = args.chunks_dir
    output_dir = args.output_dir
    num_chunks = args.num_chunks

    os.makedirs(output_dir, exist_ok=True)

    if retriever_type in {"dense", "hybrid"}:
        if embedding_dir is None:
            raise ValueError("--embedding_dir is required for dense and hybrid retrieval.")
        if not os.path.exists(embedding_dir):
            raise ValueError(f"Invalid directory path for destination embeddings: {embedding_dir}")
    
    if chunks_dir is not None:
        if not os.path.exists(chunks_dir):
            raise ValueError(f"Invalid directory path for destination chunks: {chunks_dir}")
    
    if retriever_type == "dense":
        retriever = DenseRetriever(model=model, query_path=query_path, chunks_dir=chunks_dir, embedding_dir=embedding_dir, output_dir=output_dir, num_chunks=num_chunks)
        retriever.run_retrieval()
    elif retriever_type == "hybrid":
        retriever = HybridRetriever(
            model=model,
            query_path=query_path,
            chunks_dir=chunks_dir,
            embedding_dir=embedding_dir,
            output_dir=output_dir,
            num_chunks=num_chunks,
            alpha=args.alpha,
        )
        retriever.run_retrieval()
    elif retriever_type in {"bm25", "sparse"}:
        retriever = BM25Retriever(query_path=query_path, chunks_dir=chunks_dir, output_dir=output_dir, num_chunks=num_chunks)
        retriever.run_retrieval()
    else:
        raise ValueError("Invalid retriever type. Available options: {}".format(", ".join(sorted(RETRIEVER_TYPES))))
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute the dense retrieval process using specified parameters.")
    
    parser.add_argument(
        "--query_path", "--q",
        dest="query_path",
        required=True,
        default="output/processed_query_elaborate.pkl",
        help="Path to the input file containing queries. The file should be in either text or pickle format."
    )
    
    parser.add_argument(
        "--chunks_dir", 
        required=True,
        help="Directory containing destination chunks. Each file should be named appropriately to reflect its contents."
    )
    
    parser.add_argument(
        "--embedding_dir", 
        help="Directory containing precomputed embeddings for the destinations. Required if using dense retrieval."
    )
    
    parser.add_argument(
        "--retriever_type", 
        type=str,
        choices=sorted(RETRIEVER_TYPES),
        default="dense", 
        help="Type of retrieval to perform. Options include 'dense', 'sparse', 'bm25' (alias for sparse), and 'hybrid'."
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Hybrid fusion weight in [0,1]. Score = alpha*dense + (1-alpha)*sparse. Used only for --retriever_type hybrid."
    )
    
    parser.add_argument(
        "--emb_type", 
        type=str, 
        choices=TYPE, 
        default="gpt", 
        help="Specify the type of the embedder. Available types are: {}.".format(", ".join(sorted(TYPE)))
    )

    parser.add_argument(
        "--emb_name", 
        type=str, 
        help="Name of the sentence-transformers model to use. Required if using sentence-transformers embedder."
    )
    
    parser.add_argument(
        "--output_dir", 
        help="Directory to store retrieval results. If not specified, defaults to the current working directory."
    )
    
    parser.add_argument(
        "--num_chunks", 
        type=int, 
        default=10, 
        help="Number of chunks to process per query. This limits the number of data chunks handled at a time."
    )

    args = parser.parse_args()
    main(args=args)


