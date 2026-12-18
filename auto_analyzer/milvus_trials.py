"""Milvus retrieval experiments supported by the exported starter kit."""

_LAYOUT_FIELDS = {"chunking_method", "chunk_size", "chunk_overlap", "collection_name"}


def _layout(bundle, candidate):
    pattern = candidate.pattern
    binding = pattern.settings.get("store_binding", {})
    if not isinstance(binding, dict) or binding.get("provider_type") != "milvus":
        return None
    indexing = bundle.resolve(candidate.pattern_ref).get("indexing")
    spec = indexing.get("pipeline_spec") if isinstance(indexing, dict) else None
    if not isinstance(spec, dict) or spec.get("pipeline_name") != "documents-indexing-pipeline":
        return None
    params = spec.get("parameters")
    chunking = pattern.settings.get("chunking", {})
    embedding = pattern.settings.get("embedding", {})
    if not isinstance(params, dict) or not all(params.get(k) for k in (
            "db_secret_name", "input_data_secret_name", "input_data_bucket_name", "input_data_keys",
            "preset", "ocr_lang", "embedding_model_id", "embedding_params", "collection_name")):
        return None
    if (not isinstance(params["collection_name"], str) or params["collection_name"] != binding.get("collection_name")
            or params["embedding_model_id"] != embedding.get("model_id")
            or not isinstance(params["embedding_params"], dict)
            or params["embedding_params"] != embedding.get("embedding_params")
            or not params["embedding_params"].get("embedding_dimension")
            or not chunking.get("method") or type(chunking.get("chunk_size")) is not int
            or type(chunking.get("chunk_overlap")) is not int
            or not 0 <= chunking["chunk_overlap"] < chunking["chunk_size"]
            or params.get("chunking_method") != chunking["method"]
            or any(params.get(k) != chunking[k] for k in ("chunk_size", "chunk_overlap"))):
        return None
    # The candidates come from one optimization task and its shared extraction.
    # Compare all indexing inputs other than the layout under test.
    inputs = {k: v for k, v in params.items() if k not in _LAYOUT_FIELDS}
    return inputs, embedding, chunking, params["collection_name"]


def compatible_layouts(bundle, winner):
    parent = _layout(bundle, winner)
    if parent is None:
        return {}
    inputs, embedding, chunking, collection = parent
    layouts = {}
    for candidate in bundle.candidates:
        layout = _layout(bundle, candidate)
        if layout is None:
            continue
        other_inputs, other_embedding, other_chunks, name = layout
        if (other_inputs == inputs and other_embedding == embedding and name != collection
                and other_chunks != chunking):
            layouts.setdefault(name, {"pattern": candidate.pattern.name, "chunking": other_chunks})
    return layouts


def offered_actions(config, layouts):
    if config.get("vector_store", {}).get("provider_type") != "milvus":
        return {}
    retrieval = config["retrieval"]
    actions = {}
    if layouts:
        actions["reuse-chunk-layout"] = {"field": "vector_store.collection_name", "values": list(layouts)}
    if retrieval.get("search_mode") == "hybrid":
        if retrieval.get("ranker_strategy") == "weighted":
            field, action, choices = "ranker_alpha", "hybrid-weight", (0.25, 0.5, 0.75)
            current = retrieval.get(field)
            effective = 0.5 if current in (None, 1) else current
        elif retrieval.get("ranker_strategy") == "rrf":
            field, action, choices = "ranker_k", "rrf-k", (20, 60, 100)
            effective = retrieval.get(field) or 60
        else:
            return actions
        actions[action] = {"field": f"retrieval.{field}", "values": [v for v in choices if v != effective]}
    return actions
