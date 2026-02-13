from flask import Flask, request, jsonify
from rag import RAG
from service.embedding.embedding import OpenAIEmbeddingModel
import config

app = Flask(__name__)

# Initialize RAG system
embedding_model = OpenAIEmbeddingModel()
rag_system = RAG(
    embedding_model,
    str(config.INDEX_PATH),
    metadata_path=str(config.RAG_METADATA_PATH),
)


@app.route("/query", methods=["POST"])
def handle_query():
    # Validate request has JSON content
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.json

    # Validate required fields
    if not data:
        return jsonify({"error": "Request body is empty"}), 400

    query_text = data.get("query")

    # Validate query field exists and is not empty
    if not query_text:
        return jsonify({"error": "Query field is required"}), 400

    # Validate query is a string
    if not isinstance(query_text, str):
        return jsonify({"error": "Query must be a string"}), 400

    # Validate query length
    if len(query_text.strip()) == 0:
        return jsonify({"error": "Query cannot be empty"}), 400

    if len(query_text) > config.MAX_QUERY_LENGTH:
        return jsonify({"error": f"Query too long (max {config.MAX_QUERY_LENGTH} characters)"}), 400

    try:
        # Get optional k parameter for number of results
        k = data.get("k", config.DEFAULT_TOP_K)
        if not isinstance(k, int) or k < 1 or k > config.MAX_TOP_K:
            return jsonify({"error": f"k must be an integer between 1 and {config.MAX_TOP_K}"}), 400

        response = rag_system.query(query_text, k=k)
        return jsonify({"response": response}), 200
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


if __name__ == "__main__":
    # Validate configuration before starting
    config.validate_config()

    # Note: Debug mode is disabled by default for production safety
    # To enable debug mode, set FLASK_DEBUG=true in your .env file
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG)
